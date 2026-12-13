//! Low-latency streaming PCM16 audio playback (16 kHz v1 / 24 kHz v2 / 48 kHz XSR v5-v6) with:
//! - Monotonic generation IDs (`gen_id`) eliminating stop/push races on interruption
//! - Smooth click-free gain ramping for Stage-1 Soft Ducking (15% gain) and fade-out
//! - Far-end reference RMS envelope (`RefEnergyRing`) & 16 kHz DAC-clock AEC tap
//! - Exact per-turn played sample counter (`turn_samples_played`) for `spoken_prefix` tracking.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[cfg(target_os = "macos")]
use xsr_audio::{OutputConditioner, PolyphaseSincResampler};

use crate::aec::RefPcmRing;
use crate::barge_in::RefEnergyRing;
use crate::render::{RenderKey, RenderLedger, RenderSnapshot, RenderSource};
use crate::SAMPLE_RATE as AEC_SAMPLE_RATE;

pub const WAVEFORM_BINS: usize = 64;

#[derive(Debug, Clone)]
pub struct AudioTelemetry {
    pub rms_dbfs: f32,
    pub peak_dbfs: f32,
    pub playing: bool,
    pub played_s: f64,
    pub turn_played_samples: u64,
    pub gain: f32,
    pub backend: String,
    pub waveform: Vec<f32>,
}

struct SharedAudioState {
    ledger: RenderLedger,
    in_rate: u32,
    rms_bits: AtomicU32,
    peak_bits: AtomicU32,
    playing: AtomicBool,
    gen_id: AtomicU64,
    /// Generation last rendered without any chime content. Zero disarms voice decisions.
    speech_generation: AtomicU64,
    samples_played: AtomicU64,
    turn_samples_played: AtomicU64,
    /// Target gain (0.0..=1.0) applied smoothly per sample.
    target_gain_bits: AtomicU32,
    current_gain_bits: AtomicU32,
    ref_ring: Arc<RefEnergyRing>,
    ref_pcm: Arc<RefPcmRing>,
    waveform: Mutex<VecDeque<f32>>,
}

impl SharedAudioState {
    fn new(in_rate: u32, ref_ring: Arc<RefEnergyRing>, ref_pcm: Arc<RefPcmRing>) -> Self {
        let mut wf = VecDeque::with_capacity(WAVEFORM_BINS);
        for _ in 0..WAVEFORM_BINS {
            wf.push_back(0.0);
        }
        Self {
            ledger: RenderLedger::default(),
            in_rate: in_rate.max(8_000),
            rms_bits: AtomicU32::new((-80.0f32).to_bits()),
            peak_bits: AtomicU32::new((-80.0f32).to_bits()),
            playing: AtomicBool::new(false),
            gen_id: AtomicU64::new(1),
            speech_generation: AtomicU64::new(0),
            samples_played: AtomicU64::new(0),
            turn_samples_played: AtomicU64::new(0),
            target_gain_bits: AtomicU32::new(1.0f32.to_bits()),
            current_gain_bits: AtomicU32::new(1.0f32.to_bits()),
            ref_ring,
            ref_pcm,
            waveform: Mutex::new(wf),
        }
    }

    #[inline]
    fn chunk_20ms(&self) -> usize {
        (self.in_rate as usize / 50).max(1)
    }

    #[inline]
    fn current_gen(&self) -> u64 {
        self.gen_id.load(Ordering::Acquire)
    }

    #[inline]
    fn is_stale(&self, gen: u64) -> bool {
        self.gen_id.load(Ordering::Acquire) != gen
    }

    #[inline]
    fn target_gain(&self) -> f32 {
        f32::from_bits(self.target_gain_bits.load(Ordering::Acquire)).clamp(0.0, 1.0)
    }

    fn clear_render_activity(&self) {
        self.speech_generation.store(0, Ordering::Release);
        self.playing.store(false, Ordering::Release);
    }

    fn record_block(&self, key: RenderKey, pcm: &[i16], gain_applied: f32, simulated: bool) {
        if pcm.is_empty() {
            return;
        }
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        for &s in pcm {
            let v = (f32::from(s) / 32768.0) * gain_applied;
            let av = v.abs();
            if av > peak {
                peak = av;
            }
            sum_sq += f64::from(v) * f64::from(v);
        }
        let rms = (sum_sq / pcm.len() as f64).sqrt() as f32;
        self.ledger.fallback(
            key,
            pcm.len(),
            simulated,
            f32::from_bits(self.current_gain_bits.load(Ordering::Acquire)),
        );
        if !simulated {
            self.ref_ring.push_rms(rms);
            if self.in_rate == AEC_SAMPLE_RATE {
                self.ref_pcm.push_scaled(pcm, gain_applied);
            } else {
                // Decimate/resample to 16 kHz for headless/Linux NLMS AEC reference clock.
                let out_len = ((pcm.len() as u64 * u64::from(AEC_SAMPLE_RATE))
                    / u64::from(self.in_rate))
                .max(1) as usize;
                let mut decimated = Vec::with_capacity(out_len);
                for i in 0..out_len {
                    let src_idx = ((i as u64 * u64::from(self.in_rate))
                        / u64::from(AEC_SAMPLE_RATE))
                    .min((pcm.len() - 1) as u64) as usize;
                    decimated.push(pcm[src_idx]);
                }
                self.ref_pcm.push_scaled(&decimated, gain_applied);
            }
        }

        let rms_db = 20.0 * rms.max(1e-4).log10();
        let peak_db = 20.0 * peak.max(1e-4).log10();
        self.rms_bits.store(rms_db.to_bits(), Ordering::Relaxed);
        let prev_peak = f32::from_bits(self.peak_bits.load(Ordering::Relaxed));
        self.peak_bits
            .store((prev_peak - 0.8).max(peak_db).to_bits(), Ordering::Relaxed);

        let n = pcm.len() as u64;
        self.samples_played.fetch_add(n, Ordering::Relaxed);
        if !self.is_stale(key.generation) && self.ledger.active(key.generation).id == key.id {
            self.turn_samples_played.fetch_add(n, Ordering::Relaxed);
        }

        if let Ok(mut wf) = self.waveform.lock() {
            for chunk in pcm.chunks(self.chunk_20ms()) {
                let mut mx = 0.0f32;
                for &s in chunk {
                    mx = mx.max(((f32::from(s) / 32768.0) * gain_applied).abs());
                }
                if wf.len() >= WAVEFORM_BINS {
                    wf.pop_front();
                }
                wf.push_back(mx.clamp(0.0, 1.0));
            }
        }
    }

    fn decay_idle(&self) {
        let rms = f32::from_bits(self.rms_bits.load(Ordering::Relaxed));
        let peak = f32::from_bits(self.peak_bits.load(Ordering::Relaxed));
        self.rms_bits
            .store((rms - 4.0).max(-80.0).to_bits(), Ordering::Relaxed);
        self.peak_bits
            .store((peak - 2.0).max(-80.0).to_bits(), Ordering::Relaxed);
    }
}

enum AudioCmd {
    Push { key: RenderKey, pcm: Vec<i16> },
    Clear,
    Shutdown,
}

/// Stateful 4-tap Catmull-Rom cubic resampler (16 kHz -> native CoreAudio rate, 0 boundary clicks).
#[derive(Debug, Clone)]
pub struct CubicResampler {
    in_rate: u64,
    out_rate: u64,
    phase_num: u64,
    hist: [f32; 3],
    primed: bool,
}

impl CubicResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            in_rate: u64::from(in_rate.max(1)),
            out_rate: u64::from(out_rate.max(1)),
            phase_num: 0,
            hist: [0.0; 3],
            primed: false,
        }
    }

    pub fn reset(&mut self) {
        self.phase_num = 0;
        self.hist = [0.0; 3];
        self.primed = false;
    }

    pub fn resample_chunk(&mut self, pcm: &[i16], out: &mut Vec<f32>) {
        out.clear();
        if pcm.is_empty() {
            return;
        }
        let n = pcm.len();
        let inv_scale = 1.0 / 32768.0f32;
        if !self.primed {
            let s0 = f32::from(pcm[0]) * inv_scale;
            self.hist = [s0, s0, s0];
            self.primed = true;
        }
        let sample_at = |idx: isize| -> f32 {
            if idx < 0 {
                let hi = (idx + 3).clamp(0, 2) as usize;
                self.hist[hi]
            } else {
                let ui = (idx as usize).min(n - 1);
                f32::from(pcm[ui]) * inv_scale
            }
        };
        let limit = (n as u64) * self.out_rate;
        let inv_out = 1.0 / (self.out_rate as f32);
        while self.phase_num < limit {
            let i = (self.phase_num / self.out_rate) as isize;
            let t = (self.phase_num % self.out_rate) as f32 * inv_out;
            let p0 = sample_at(i - 3);
            let p1 = sample_at(i - 2);
            let p2 = sample_at(i - 1);
            let p3 = sample_at(i);
            let t2 = t * t;
            let t3 = t2 * t;
            let v = 0.5
                * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            out.push(v.clamp(-1.0, 1.0));
            self.phase_num += self.in_rate;
        }
        self.phase_num -= limit;
        if n >= 3 {
            self.hist[0] = f32::from(pcm[n - 3]) * inv_scale;
            self.hist[1] = f32::from(pcm[n - 2]) * inv_scale;
            self.hist[2] = f32::from(pcm[n - 1]) * inv_scale;
        } else {
            for &s in pcm {
                self.hist[0] = self.hist[1];
                self.hist[1] = self.hist[2];
                self.hist[2] = f32::from(s) * inv_scale;
            }
        }
    }
}

pub struct AudioSink {
    backend_name: String,
    state: Arc<SharedAudioState>,
    tx: std::sync::mpsc::Sender<AudioCmd>,
}

impl AudioSink {
    pub fn open(no_audio: bool, ref_ring: Arc<RefEnergyRing>, ref_pcm: Arc<RefPcmRing>) -> Self {
        Self::open_with_rate(no_audio, AEC_SAMPLE_RATE, ref_ring, ref_pcm)
    }

    pub fn open_with_rate(
        no_audio: bool,
        in_rate: u32,
        ref_ring: Arc<RefEnergyRing>,
        ref_pcm: Arc<RefPcmRing>,
    ) -> Self {
        let state = Arc::new(SharedAudioState::new(in_rate, ref_ring, ref_pcm));
        let (tx, rx) = std::sync::mpsc::channel::<AudioCmd>();

        if no_audio {
            let st = Arc::clone(&state);
            std::thread::spawn(move || paced_silent_loop(rx, st));
            return Self {
                backend_name: "Visual (silent)".into(),
                state,
                tx,
            };
        }

        #[cfg(target_os = "macos")]
        {
            if let Some(name) = spawn_macos_cpal(rx, Arc::clone(&state)) {
                return Self {
                    backend_name: name,
                    state,
                    tx,
                };
            }
            let (tx2, rx2) = std::sync::mpsc::channel::<AudioCmd>();
            let st = Arc::clone(&state);
            std::thread::spawn(move || paced_silent_loop(rx2, st));
            Self {
                backend_name: "Visual (no CoreAudio device)".into(),
                state,
                tx: tx2,
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            let backend = detect_linux_player(state.in_rate);
            let bname = backend
                .as_ref()
                .map(|(n, _)| format!("Linux ({n})"))
                .unwrap_or_else(|| "Visual (headless)".into());
            let st = Arc::clone(&state);
            std::thread::spawn(move || linux_pipe_loop(rx, st, backend));
            Self {
                backend_name: bname,
                state,
                tx,
            }
        }
    }

    /// Open a single duplex voice unit on the default macOS input and output.
    /// Keep the returned capture alive for the lifetime of playback. A failed
    /// setup must never silently substitute an unprocessed microphone.
    pub fn open_voice_processed(
        in_rate: u32,
        ref_ring: Arc<RefEnergyRing>,
        ref_pcm: Arc<RefPcmRing>,
    ) -> Result<(crate::AudioCapture, Self), String> {
        #[cfg(target_os = "macos")]
        {
            let state = Arc::new(SharedAudioState::new(in_rate, ref_ring, ref_pcm));
            let (tx, rx) = std::sync::mpsc::channel();
            let (prod, render) = macos_renderer(&state, 48_000, 1);
            let tag = Arc::clone(&state);
            let capture = crate::AudioCapture::voice_processed(render, move || {
                tag.speech_generation.load(Ordering::Acquire)
            })?;
            spawn_macos_feeder(rx, Arc::clone(&state), 48_000, prod, None)
                .map_err(|e| format!("VoiceProcessingIO playback thread: {e}"))?;
            Ok((
                capture,
                Self {
                    backend_name: "CoreAudio VoiceProcessingIO (48000 Hz, AGC)".into(),
                    state,
                    tx,
                },
            ))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (in_rate, ref_ring, ref_pcm);
            Err("VoiceProcessingIO requires macOS".into())
        }
    }

    /// Require speech at both capture and decision time, in the same generation.
    /// A device callback is the only producer of nonzero generation tags.
    pub fn voice_render_active(&self, captured: Option<u64>) -> bool {
        captured.is_some_and(|generation| {
            generation != 0
                && self.is_playing()
                && self.state.speech_generation.load(Ordering::Acquire) == generation
                && self.current_gen() == generation
        })
    }

    pub fn input_sample_rate(&self) -> u32 {
        self.state.in_rate
    }

    pub fn current_gen(&self) -> u64 {
        self.state.current_gen()
    }

    /// Allocate a generation per render. A late chunk from any preceding
    /// utterance cannot join a new one, even without an explicit stop.
    pub fn begin_turn(&self) -> u64 {
        self.begin_render(RenderSource::Model, None)
    }

    pub fn begin_render(&self, source: RenderSource, parent_turn: Option<&str>) -> u64 {
        let previous = self.state.gen_id.fetch_add(1, Ordering::AcqRel);
        if self.is_playing() {
            self.state.ledger.cancel(previous);
        }
        self.state.turn_samples_played.store(0, Ordering::Release);
        self.state.clear_render_activity();
        self.set_gain(1.0);
        self.state
            .ledger
            .register(previous + 1, source, parent_turn);
        previous + 1
    }

    pub fn render_snapshot(&self) -> RenderSnapshot {
        self.state.ledger.latest()
    }
    pub fn render_history(&self) -> Vec<RenderSnapshot> {
        self.state.ledger.history()
    }

    pub fn push_chime(&self, pcm: Vec<i16>) {
        let key = self.state.ledger.chime(self.current_gen());
        self.enqueue(key, pcm)
    }

    pub fn push_pcm(&self, gen: u64, pcm: Vec<i16>) {
        let key = self.state.ledger.active(gen);
        self.enqueue(key, pcm)
    }

    fn enqueue(&self, key: RenderKey, pcm: Vec<i16>) {
        if pcm.is_empty() || self.state.is_stale(key.generation) {
            return;
        }
        self.state.ledger.submitted(key, pcm.len());
        if self.tx.send(AudioCmd::Push { key, pcm }).is_err() {
            self.state.ledger.reference_drop();
        }
    }

    /// Smoothly adjust playback gain (e.g., `0.15` for Stage-1 Soft Ducking, `1.0` on un-duck).
    pub fn set_gain(&self, gain: f32) {
        self.state
            .target_gain_bits
            .store(gain.clamp(0.0, 1.0).to_bits(), Ordering::Release);
    }

    /// Hard interrupt: atomically invalidates in-flight audio, clears ring buffer, and returns new gen.
    pub fn stop(&self) -> u64 {
        let new_gen = self.state.gen_id.fetch_add(1, Ordering::AcqRel) + 1;
        self.state.clear_render_activity();
        self.state.ledger.cancel(new_gen - 1);
        let _ = self.tx.send(AudioCmd::Clear);
        new_gen
    }

    pub fn is_playing(&self) -> bool {
        self.state.playing.load(Ordering::Acquire)
    }

    pub fn turn_samples_played(&self) -> u64 {
        self.state.turn_samples_played.load(Ordering::Acquire)
    }

    pub fn turn_played_ms(&self) -> u64 {
        (self.turn_samples_played() * 1000) / u64::from(self.state.in_rate)
    }

    pub fn current_gain(&self) -> f32 {
        f32::from_bits(self.state.current_gain_bits.load(Ordering::Relaxed))
    }

    pub fn telemetry(&self) -> AudioTelemetry {
        if !self.state.playing.load(Ordering::Relaxed) {
            self.state.decay_idle();
        }
        let wf = self
            .state
            .waveform
            .lock()
            .map(|g| g.iter().copied().collect())
            .unwrap_or_else(|_| vec![0.0; WAVEFORM_BINS]);
        AudioTelemetry {
            rms_dbfs: f32::from_bits(self.state.rms_bits.load(Ordering::Relaxed)),
            peak_dbfs: f32::from_bits(self.state.peak_bits.load(Ordering::Relaxed)),
            playing: self.state.playing.load(Ordering::Relaxed),
            played_s: self.state.samples_played.load(Ordering::Relaxed) as f64
                / f64::from(self.state.in_rate),
            turn_played_samples: self.state.turn_samples_played.load(Ordering::Relaxed),
            gain: f32::from_bits(self.state.current_gain_bits.load(Ordering::Relaxed)),
            backend: self.backend_name.clone(),
            waveform: wf,
        }
    }
}

impl Drop for AudioSink {
    fn drop(&mut self) {
        self.state.gen_id.fetch_add(1, Ordering::AcqRel);
        let _ = self.tx.send(AudioCmd::Shutdown);
    }
}

fn step_gain(cur: &mut f32, target: f32, rate_hz: f32) -> f32 {
    // ~15 ms linear ramp at sample rate.
    let step = 1.0 / (rate_hz * 0.015).max(1.0);
    if *cur < target {
        *cur = (*cur + step).min(target);
    } else if *cur > target {
        *cur = (*cur - step).max(target);
    }
    *cur
}

#[cfg(any(not(target_os = "macos"), test))]
fn apply_gain_block(
    pcm: &[i16],
    cur_gain: &mut f32,
    target: f32,
    rate_hz: f32,
    out_bytes: &mut Vec<u8>,
) {
    out_bytes.clear();
    out_bytes.reserve(pcm.len() * 2);
    for &s in pcm {
        let g = step_gain(cur_gain, target, rate_hz);
        let scaled = (f32::from(s) * g).round().clamp(-32768.0, 32767.0) as i16;
        out_bytes.extend_from_slice(&scaled.to_le_bytes());
    }
}

fn paced_silent_loop(rx: std::sync::mpsc::Receiver<AudioCmd>, state: Arc<SharedAudioState>) {
    let mut cur_gain = 1.0f32;
    let rate_hz = state.in_rate as f32;
    let chunk_20ms = state.chunk_20ms();
    while let Ok(cmd) = rx.recv() {
        match cmd {
            AudioCmd::Shutdown => break,
            AudioCmd::Clear => {
                state.playing.store(false, Ordering::Relaxed);
                state.ref_ring.clear();
                state.ref_pcm.clear();
            }
            AudioCmd::Push { key, pcm } => {
                let gen = key.generation;
                if state.is_stale(gen) {
                    continue;
                }
                state.playing.store(true, Ordering::Relaxed);
                for chunk in pcm.chunks(chunk_20ms) {
                    if state.is_stale(gen) {
                        break;
                    }
                    let target = state.target_gain();
                    for _ in 0..chunk.len() {
                        step_gain(&mut cur_gain, target, rate_hz);
                    }
                    state
                        .current_gain_bits
                        .store(cur_gain.to_bits(), Ordering::Relaxed);
                    state.record_block(key, chunk, cur_gain, true);
                    std::thread::sleep(Duration::from_secs_f64(
                        chunk.len() as f64 / f64::from(state.in_rate),
                    ));
                }
                state.playing.store(false, Ordering::Release);
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn detect_linux_player(in_rate: u32) -> Option<(&'static str, Vec<String>)> {
    use std::process::{Command, Stdio};
    let rate_s = in_rate.to_string();
    let paplay_rate = format!("--rate={in_rate}");
    let candidates: [(&str, Vec<String>); 3] = [
        (
            "pw-cat",
            vec![
                "--playback".into(),
                "--raw".into(),
                "--rate".into(),
                rate_s.clone(),
                "--channels".into(),
                "1".into(),
                "--format".into(),
                "s16".into(),
                "-".into(),
            ],
        ),
        (
            "paplay",
            vec![
                "--raw".into(),
                paplay_rate,
                "--channels=1".into(),
                "--format=s16le".into(),
            ],
        ),
        (
            "aplay",
            vec![
                "-q".into(),
                "-t".into(),
                "raw".into(),
                "-f".into(),
                "S16_LE".into(),
                "-r".into(),
                rate_s,
                "-c".into(),
                "1".into(),
            ],
        ),
    ];
    for (bin, args) in candidates {
        if Command::new("which")
            .arg(bin)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return Some((bin, args));
        }
    }
    None
}

#[cfg(not(target_os = "macos"))]
fn linux_pipe_loop(
    rx: std::sync::mpsc::Receiver<AudioCmd>,
    state: Arc<SharedAudioState>,
    backend: Option<(&'static str, Vec<String>)>,
) {
    use std::io::Write;
    use std::process::{Child, Command, Stdio};

    let Some((bin, args)) = backend else {
        paced_silent_loop(rx, state);
        return;
    };

    let mut child: Option<Child> = None;
    let mut cur_gain = 1.0f32;
    let rate_hz = state.in_rate as f32;
    let chunk_20ms = state.chunk_20ms();
    let mut bytes = Vec::with_capacity(chunk_20ms * 2);
    let mut mixed = Vec::with_capacity(chunk_20ms);
    let kill_child = |c: &mut Option<Child>| {
        if let Some(mut ch) = c.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    };

    while let Ok(cmd) = rx.recv() {
        match cmd {
            AudioCmd::Shutdown => {
                kill_child(&mut child);
                break;
            }
            AudioCmd::Clear => {
                kill_child(&mut child);
                state.playing.store(false, Ordering::Relaxed);
                state.ref_ring.clear();
            }
            AudioCmd::Push { key, pcm } => {
                let gen = key.generation;
                if state.is_stale(gen) {
                    continue;
                }
                if child.is_none() {
                    child = Command::new(bin)
                        .args(&args)
                        .stdin(Stdio::piped())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn()
                        .ok();
                }
                state.playing.store(true, Ordering::Relaxed);
                for chunk in pcm.chunks(chunk_20ms) {
                    if state.is_stale(gen) {
                        kill_child(&mut child);
                        break;
                    }
                    let target = state.target_gain();
                    apply_gain_block(chunk, &mut cur_gain, target, rate_hz, &mut bytes);
                    state
                        .current_gain_bits
                        .store(cur_gain.to_bits(), Ordering::Relaxed);
                    let written = child
                        .as_mut()
                        .and_then(|ch| ch.stdin.as_mut())
                        .is_some_and(|stdin| stdin.write_all(&bytes).is_ok());
                    if !written {
                        state.ledger.reference_drop();
                        kill_child(&mut child);
                        break;
                    }
                    // Pipe writes confirm submission, never hardware rendering.
                    // Tap precisely the post-ramp bytes accepted by the player.
                    mixed.clear();
                    mixed.extend(
                        bytes
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|v| i16::from_le_bytes([v[0], v[1]])),
                    );
                    state.record_block(key, &mixed, 1., false);
                    std::thread::sleep(Duration::from_secs_f64(
                        chunk.len() as f64 / f64::from(state.in_rate),
                    ));
                }
                state.playing.store(false, Ordering::Release);
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn spawn_macos_cpal(
    rx: std::sync::mpsc::Receiver<AudioCmd>,
    state: Arc<SharedAudioState>,
) -> Option<String> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let dev_name = device
        .description()
        .map(|d| d.name().to_owned())
        .unwrap_or_else(|_| "CoreAudio".into());
    let cfg = device.default_output_config().ok()?;
    let out_rate = cfg.sample_rate();
    let channels = cfg.channels() as usize;
    let sample_fmt = cfg.sample_format();

    let (prod, write_samples) = macos_renderer(&state, out_rate, channels);
    let st_error = Arc::clone(&state);
    let err_fn = move |_err| {
        st_error.ledger.reference_drop();
        st_error.clear_render_activity();
    };

    let stream = match sample_fmt {
        cpal::SampleFormat::F32 => {
            let mut f = write_samples;
            device
                .build_output_stream(cfg.into(), move |data: &mut [f32], _| f(data), err_fn, None)
                .ok()?
        }
        cpal::SampleFormat::I16 => {
            let mut f = write_samples;
            // Zero-allocation real-time callback using pre-allocated scratch buffer.
            let chunk_cap = 256 * channels.max(1);
            let mut scratch = vec![0.0f32; chunk_cap];
            device
                .build_output_stream(
                    cfg.into(),
                    move |data: &mut [i16], _| {
                        let step = scratch.len().max(channels.max(1));
                        for out_chunk in data.chunks_mut(step) {
                            let n = out_chunk.len();
                            f(&mut scratch[..n]);
                            for (dst, &src) in out_chunk.iter_mut().zip(&scratch[..n]) {
                                *dst = (src.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                            }
                        }
                    },
                    err_fn,
                    None,
                )
                .ok()?
        }
        _ => return None,
    };
    stream.play().ok()?;

    spawn_macos_feeder(rx, state, out_rate, prod, Some(stream)).ok()?;
    Some(format!("CoreAudio ({dev_name} @ {out_rate}Hz FIR)"))
}

#[cfg(target_os = "macos")]
type RenderProducer = rtrb::Producer<(RenderKey, f32)>;

/// The exact same speaker mix, gain ramp, reference tap and device clock
/// feed both CPAL and VoiceProcessingIO.
#[cfg(target_os = "macos")]
fn macos_renderer(
    state: &Arc<SharedAudioState>,
    out_rate: u32,
    channels: usize,
) -> (RenderProducer, impl FnMut(&mut [f32]) + Send + 'static) {
    let in_rate = state.in_rate;
    let ring_cap = (out_rate as usize).max(48_000) * 6;
    let (prod, mut cons) = rtrb::RingBuffer::<(RenderKey, f32)>::new(ring_cap);
    // Lock-free 16 kHz DAC-clock reference tap so NLMS AEC receives exact playback-timed far-end PCM.
    let (mut ref_tap_prod, ref_tap_cons) =
        rtrb::RingBuffer::<i16>::new((AEC_SAMPLE_RATE as usize) * 2);
    state.ref_pcm.attach_realtime_tap(ref_tap_cons);

    let st_cb = Arc::clone(state);
    let mut last_out_sample = 0.0f32;
    let mut cur_gain = 1.0f32;
    let mut ref_phase_acc: u64 = 0;
    let mut ref_decim_sum: f32 = 0.0;
    let mut ref_decim_cnt: u32 = 0;
    let mut ref_rms_sq: f64 = 0.0;
    let mut ref_rms_cnt: usize = 0;
    let out_rate_u64 = u64::from(out_rate.max(1));
    // Sample-rate-invariant 5 ms exponential decay on stop/underrun (no click, no rate bias).
    let decay_per_sample = (-4.6f32 / (0.005 * out_rate.max(8000) as f32)).exp();
    let write_samples = move |data: &mut [f32]| {
        let mut any = false;
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        let mut span: Option<(RenderKey, u64, u64)> = None;
        let speech_key = st_cb.ledger.active(st_cb.current_gen());
        let mut speech_frames = 0;
        let mut content_frames = 0;
        let target_gain = st_cb.target_gain();
        let frames = data.len() / channels.max(1);
        let first = st_cb.ledger.advance(frames);
        for f in 0..frames {
            let g = step_gain(&mut cur_gain, target_gain, out_rate as f32);
            let s = loop {
                match cons.pop() {
                    Ok((key, v)) if !st_cb.is_stale(key.generation) => {
                        any = true;
                        content_frames += 1;
                        if key.id == speech_key.id && key.generation == speech_key.generation {
                            speech_frames += 1;
                        }
                        let frame = first + f as u64;
                        match &mut span {
                            Some((old, start, count))
                                if old.id == key.id && *start + *count == frame =>
                            {
                                *count += 1
                            }
                            current => {
                                if let Some((previous, start, count)) =
                                    current.replace((key, frame, 1))
                                {
                                    st_cb.ledger.rendered(previous, start, count, g, out_rate);
                                }
                            }
                        }
                        break v * g;
                    }
                    Ok(_) => continue,
                    Err(_) => {
                        last_out_sample *= decay_per_sample;
                        if last_out_sample.abs() < 1e-5 {
                            last_out_sample = 0.0;
                        }
                        break last_out_sample;
                    }
                }
            };
            last_out_sample = s;
            let av = s.abs();
            if av > peak {
                peak = av;
            }
            sum_sq += f64::from(s) * f64::from(s);
            for ch in 0..channels {
                data[f * channels + ch] = s;
            }

            // Boxcar-decimate exact DAC-written audio to 16 kHz for playback-clock AEC & RefEnergyRing.
            ref_decim_sum += s;
            ref_decim_cnt += 1;
            ref_phase_acc += u64::from(AEC_SAMPLE_RATE);
            if ref_phase_acc >= out_rate_u64 {
                ref_phase_acc -= out_rate_u64;
                let avg = ref_decim_sum / (ref_decim_cnt.max(1) as f32);
                ref_decim_sum = 0.0;
                ref_decim_cnt = 0;
                if any || av > 0.0 {
                    let s16 = (avg.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    if ref_tap_prod.push(s16).is_err() {
                        st_cb.ledger.reference_drop();
                    }
                }
                ref_rms_sq += f64::from(avg) * f64::from(avg);
                ref_rms_cnt += 1;
                if ref_rms_cnt >= 320 {
                    let rms_20ms = (ref_rms_sq / ref_rms_cnt as f64).sqrt() as f32;
                    st_cb.ref_ring.try_push_rms(rms_20ms);
                    ref_rms_sq = 0.0;
                    ref_rms_cnt = 0;
                }
            }
        }
        if let Some((key, start, count)) = span {
            st_cb.ledger.rendered(key, start, count, cur_gain, out_rate);
        }
        st_cb
            .current_gain_bits
            .store(cur_gain.to_bits(), Ordering::Relaxed);
        // A chime can share a generation with TTS. Mixed callbacks, chimes
        // alone, and underrun decay must never arm the voice detector.
        let speech_generation =
            if speech_frames > 0 && speech_frames == content_frames && speech_key.id != 0 {
                speech_key.generation
            } else {
                0
            };
        st_cb
            .speech_generation
            .store(speech_generation, Ordering::Release);
        st_cb.playing.store(any, Ordering::Release);
        if any && frames > 0 {
            let rms = (sum_sq / frames as f64).sqrt() as f32;
            let rms_db = 20.0 * rms.max(1e-4).log10();
            let peak_db = 20.0 * peak.max(1e-4).log10();
            st_cb.rms_bits.store(rms_db.to_bits(), Ordering::Relaxed);
            let prev = f32::from_bits(st_cb.peak_bits.load(Ordering::Relaxed));
            st_cb
                .peak_bits
                .store((prev - 0.5).max(peak_db).to_bits(), Ordering::Relaxed);
            let approx_in = (content_frames as u64 * u64::from(in_rate)) / out_rate_u64;
            st_cb.samples_played.fetch_add(approx_in, Ordering::Relaxed);
            if !st_cb.is_stale(speech_key.generation) {
                st_cb.turn_samples_played.fetch_add(
                    (speech_frames as u64 * u64::from(in_rate)) / out_rate_u64,
                    Ordering::Relaxed,
                );
            }
        }
    };

    (prod, write_samples)
}

/// CPAL owns an output-only stream here. The duplex unit lives with AudioCapture.
#[cfg(target_os = "macos")]
fn spawn_macos_feeder(
    rx: std::sync::mpsc::Receiver<AudioCmd>,
    st_feed: Arc<SharedAudioState>,
    out_rate: u32,
    mut prod: RenderProducer,
    stream: Option<cpal::Stream>,
) -> std::io::Result<()> {
    let in_rate = st_feed.in_rate;
    std::thread::Builder::new()
        .name("isr-playback".into())
        .spawn(move || {
            let _keep_alive = stream;
            let mut resampler = PolyphaseSincResampler::new(in_rate, out_rate);
            let mut conditioner = OutputConditioner::new(out_rate);
            let mut scratch_f32 = Vec::with_capacity(16 * 4 * 256 + 256);
            let mut resampled = Vec::with_capacity(out_rate as usize / 2);
            let chunk_20ms = st_feed.chunk_20ms();
            let mut active_gen = 0u64;
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    AudioCmd::Shutdown => break,
                    AudioCmd::Clear => {
                        resampler.reset();
                        conditioner.reset();
                    }
                    AudioCmd::Push { key, pcm } => {
                        let gen = key.generation;
                        if st_feed.is_stale(gen) {
                            continue;
                        }
                        if gen != active_gen {
                            resampler.reset();
                            conditioner.reset();
                            active_gen = gen;
                        }
                        // Update waveform visualization ring from incoming TTS PCM
                        // (far-end reference PCM is tapped lock-free at DAC playback clock in `write_samples`).
                        if let Ok(mut wf) = st_feed.waveform.lock() {
                            for chunk in pcm.chunks(chunk_20ms) {
                                let mut mx = 0.0f32;
                                for &s in chunk {
                                    mx = mx.max((f32::from(s) / 32768.0).abs());
                                }
                                if wf.len() >= WAVEFORM_BINS {
                                    wf.pop_front();
                                }
                                wf.push_back(mx.clamp(0.0, 1.0));
                            }
                        }
                        resampler.resample_i16(&pcm, &mut scratch_f32, &mut resampled);
                        conditioner.process_inplace(&mut resampled);
                        for &sample in &resampled {
                            while prod.push((key, sample)).is_err() {
                                if prod.is_abandoned() {
                                    st_feed.clear_render_activity();
                                    st_feed.ledger.reference_drop();
                                    return;
                                }
                                if st_feed.is_stale(gen) {
                                    break;
                                }
                                std::thread::sleep(Duration::from_millis(2));
                            }
                            if st_feed.is_stale(gen) {
                                break;
                            }
                        }
                    }
                }
            }
        })
        .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn only_matching_speech_at_both_capture_and_decision_can_interrupt() {
        let state = Arc::new(SharedAudioState::new(
            48_000,
            Arc::new(RefEnergyRing::new()),
            Arc::new(RefPcmRing::new()),
        ));
        let (mut prod, mut render) = macos_renderer(&state, 48_000, 1);
        let (tx, _rx) = std::sync::mpsc::channel();
        let sink = AudioSink {
            backend_name: "test".into(),
            state,
            tx,
        };
        let first = sink.begin_turn();
        let speech = sink.state.ledger.active(first);
        let chime = sink.state.ledger.chime(first);
        let mut play = |keys: &[RenderKey]| {
            for &key in keys {
                assert!(prod.push((key, 0.25)).is_ok());
            }
            render(&mut [0.0; 2]);
        };

        assert!(!sink.voice_render_active(Some(first)));
        play(&[speech, speech]);
        assert!(sink.voice_render_active(Some(first)));
        assert!(!sink.voice_render_active(None));
        assert!(!sink.voice_render_active(Some(0)));
        play(&[speech, chime]);
        assert!(sink.is_playing());
        assert!(!sink.voice_render_active(Some(first)));
        play(&[chime, chime]);
        assert!(sink.is_playing());
        assert!(!sink.voice_render_active(Some(first)));
        assert_eq!(sink.turn_samples_played(), 3);

        play(&[speech, speech]);
        assert!(sink.voice_render_active(Some(first)));
        play(&[]); // Only the decay ramp remains.
        assert!(!sink.voice_render_active(Some(first)));
        let second = sink.begin_turn();
        let next = sink.state.ledger.active(second);
        play(&[speech, next, next]); // The previous turn's late sample is discarded.
        assert!(sink.voice_render_active(Some(second)));
        assert!(!sink.voice_render_active(Some(first)));
        assert_eq!(sink.turn_samples_played(), 2);
        sink.stop();
        assert!(!sink.voice_render_active(Some(second)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn shared_renderer_counts_stereo_frames_and_taps_the_actual_mix() {
        let state = Arc::new(SharedAudioState::new(
            24_000,
            Arc::new(RefEnergyRing::new()),
            Arc::new(RefPcmRing::new()),
        ));
        let (mut prod, mut render) = macos_renderer(&state, 48_000, 2);
        let key = state
            .ledger
            .register(state.current_gen(), RenderSource::Direct, None);
        for _ in 0..960 {
            assert!(prod.push((key, 0.25)).is_ok());
        }
        let mut stereo = [0.0; 1920];
        render(&mut stereo);
        assert!(stereo.iter().all(|&sample| sample == 0.25));
        assert_eq!(state.turn_samples_played.load(Ordering::Acquire), 480);
        assert_eq!(state.ledger.latest().rendered_frames, 960);
        assert_eq!(state.ref_ring.current_echo_rms(), 0.25);
        let mut reference = Vec::new();
        state.ref_pcm.pop_aligned(320, &mut reference);
        assert_eq!(reference, [8192; 320]);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn voice_processing_never_substitutes_a_different_capture_backend() {
        let ring = Arc::new(RefEnergyRing::new());
        let pcm_ring = Arc::new(RefPcmRing::new());
        assert!(AudioSink::open_voice_processed(48_000, ring, pcm_ring).is_err());
    }

    #[test]
    fn gain_ramp_converges_smoothly() {
        let mut g = 1.0f32;
        let mut bytes = Vec::new();
        let pcm = vec![16_000i16; 320]; // 20 ms > 15 ms ramp
        apply_gain_block(&pcm, &mut g, 0.15, AEC_SAMPLE_RATE as f32, &mut bytes);
        assert!((g - 0.15).abs() < 1e-4, "expected ramp to 0.15, got {g}");
        assert_eq!(bytes.len(), 640);
    }

    #[test]
    fn chimes_preserve_parent_generation_and_never_count_as_spoken_words() {
        let pcm = Arc::new(RefPcmRing::new());
        let sink = AudioSink::open(true, Arc::new(RefEnergyRing::new()), Arc::clone(&pcm));
        let stale = sink.begin_render(RenderSource::Direct, None);
        let active = sink.begin_render(RenderSource::Audition, Some("draft"));
        assert_ne!(active, stale);
        sink.push_pcm(stale, vec![1; 320]);
        sink.push_pcm(active, vec![2; 320]);
        sink.push_chime(vec![3; 160]);
        sink.push_pcm(active, vec![4; 320]);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while sink.turn_samples_played() != 640 {
            assert!(
                std::time::Instant::now() < deadline,
                "lost queued speech block"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let history = sink.render_history();
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].submitted_samples, 0);
        assert_eq!(history[1].parent_turn.as_deref(), Some("draft"));
        assert_eq!(history[1].simulated_samples, 640);
        assert_eq!(history[2].source, RenderSource::Chime);
        assert_eq!(history[2].generation, active);
        assert_eq!(history[2].simulated_samples, 160);
        assert!(history
            .iter()
            .all(|r| r.rendered_frames == 0 && r.first_frame.is_none()));
        assert_eq!(
            pcm.pop_aligned_with_stats(320, &mut Vec::new()).zero_padded,
            320
        );
        sink.stop();
        sink.push_pcm(active, vec![5; 320]);
        assert!(sink.render_snapshot().cancelled);
        assert_eq!(sink.render_history()[1].submitted_samples, 640);
    }

    #[test]
    fn audio_sink_stop_bumps_generation() {
        let ring = Arc::new(RefEnergyRing::new());
        let pcm_ring = Arc::new(RefPcmRing::new());
        let sink = AudioSink::open(true, ring, pcm_ring);
        let g1 = sink.begin_turn();
        let g2 = sink.stop();
        assert!(g2 > g1);
    }

    #[test]
    fn audio_sink_24khz_tracks_played_ms_and_16k_aec_ref() {
        let ring = Arc::new(RefEnergyRing::new());
        let pcm_ring = Arc::new(RefPcmRing::new());
        let sink = AudioSink::open_with_rate(true, 24_000, ring, pcm_ring);
        assert_eq!(sink.input_sample_rate(), 24_000);
        let gen = sink.begin_turn();
        // 480 samples @ 24 kHz = 20 ms
        sink.push_pcm(gen, vec![1000i16; 480]);
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(sink.turn_samples_played(), 480);
        assert!(!sink.voice_render_active(Some(gen)));
        assert_eq!(sink.turn_played_ms(), 20);
        let tel = sink.telemetry();
        assert!((tel.played_s - 0.020).abs() < 1e-4);
    }
}
