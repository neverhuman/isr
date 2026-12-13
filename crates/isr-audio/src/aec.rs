//! Pure-Rust 16 kHz Normalized Least Mean Squares (NLMS) Adaptive Acoustic Echo Canceller
//! with automatic coarse delay alignment and Double-Talk Detection (DTD).
//!
//! Subtracts predicted speaker echo `y[n] = w^T x[n - delay]` from live mic PCM `d[n]` before
//! feeding `earshot` VAD and JSR ASR, enabling clean open-speaker barge-in without headphones.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::SAMPLE_RATE;

const TAPS: usize = 512; // 32 ms FIR room impulse-response span @ 16 kHz
const MAX_DELAY_SAMPLES: usize = 3_840; // 240 ms max CoreAudio + acoustic round-trip delay
const HIST_CAP: usize = MAX_DELAY_SAMPLES + TAPS + 640;
const NLMS_MU: f32 = 0.30;
const NLMS_EPS: f32 = 1e-2;
const REF_PCM_RING_CAP: usize = 6_400; // 400 ms far-end PCM buffer

/// Shared 16 kHz mono far-end playback PCM ring updated by [`crate::AudioSink`] and consumed
/// by [`NlmsAec`] on the capture tick.
pub struct RefPcmRing {
    buf: Mutex<VecDeque<i16>>,
    overflow: AtomicUsize,
    /// Optional lock-free playback-clock tap populated by the CoreAudio output callback.
    tap: Mutex<Option<rtrb::Consumer<i16>>>,
}

impl std::fmt::Debug for RefPcmRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RefPcmRing").finish_non_exhaustive()
    }
}

impl Default for RefPcmRing {
    fn default() -> Self {
        Self::new()
    }
}

/// Diagnostics from popping a far-end reference PCM block for AEC alignment.
#[derive(Debug, Clone, Copy, Default)]
pub struct RefPopStats {
    pub queued_before_pop: usize,
    pub dropped_overflow: usize,
    pub zero_padded: usize,
}

impl RefPcmRing {
    pub fn new() -> Self {
        Self {
            buf: Mutex::new(VecDeque::with_capacity(REF_PCM_RING_CAP)),
            overflow: AtomicUsize::new(0),
            tap: Mutex::new(None),
        }
    }

    /// Attach a lock-free real-time consumer fed directly by the hardware playback callback.
    pub fn attach_realtime_tap(&self, cons: rtrb::Consumer<i16>) {
        if let Ok(mut slot) = self.tap.lock() {
            *slot = Some(cons);
        }
    }

    pub fn push_scaled(&self, pcm: &[i16], gain: f32) {
        let Ok(mut q) = self.buf.lock() else {
            return;
        };
        let g = gain.clamp(0.0, 1.0);
        for &s in pcm {
            if q.len() >= REF_PCM_RING_CAP {
                self.overflow.fetch_add(1, Ordering::Relaxed);
                q.pop_front();
            }
            let scaled = (f32::from(s) * g).round().clamp(-32768.0, 32767.0) as i16;
            q.push_back(scaled);
        }
    }

    fn drain_tap_into(&self, q: &mut VecDeque<i16>) {
        if let Ok(mut slot) = self.tap.lock() {
            if let Some(cons) = slot.as_mut() {
                while let Ok(s) = cons.pop() {
                    if q.len() >= REF_PCM_RING_CAP {
                        self.overflow.fetch_add(1, Ordering::Relaxed);
                        q.pop_front();
                    }
                    q.push_back(s);
                }
            }
        }
    }

    /// Pop up to `n` far-end samples, zero-padding the tail if playback is idle/underrun,
    /// and return queue-depth / overflow / underrun diagnostics for AEC telemetry.
    pub fn pop_aligned_with_stats(&self, n: usize, out: &mut Vec<i16>) -> RefPopStats {
        out.clear();
        out.reserve(n);
        let mut stats = RefPopStats::default();
        if let Ok(mut q) = self.buf.lock() {
            self.drain_tap_into(&mut q);
            stats.dropped_overflow = self.overflow.swap(0, Ordering::Relaxed);
            stats.queued_before_pop = q.len();
            // Keep latency tight: if far-end queue grew far ahead, drop stale oldest excess.
            while q.len() > n * 8 {
                q.pop_front();
                stats.dropped_overflow += 1;
            }
            for _ in 0..n {
                if let Some(s) = q.pop_front() {
                    out.push(s);
                } else {
                    out.push(0);
                    stats.zero_padded += 1;
                }
            }
        } else {
            out.resize(n, 0);
            stats.zero_padded = n;
        }
        stats
    }

    /// Pop up to `n` far-end samples, zero-padding the tail if playback is idle/underrun.
    pub fn pop_aligned(&self, n: usize, out: &mut Vec<i16>) {
        let _ = self.pop_aligned_with_stats(n, out);
    }

    pub fn clear(&self) {
        if let Ok(mut slot) = self.tap.lock() {
            if let Some(cons) = slot.as_mut() {
                while cons.pop().is_ok() {}
            }
        }
        if let Ok(mut q) = self.buf.lock() {
            q.clear();
            self.overflow.store(0, Ordering::Relaxed);
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AecStats {
    pub active: bool,
    pub erle_db: f32,
    pub inst_erle_db: f32,
    pub delay_ms: f32,
    pub delay_locked: bool,
    pub best_ncc: f32,
    pub adapted_frames: u32,
    pub double_talk: bool,
    pub dtd_trigger: bool,
    pub mic_rms: f32,
    pub far_rms: f32,
    pub pred_echo_rms: f32,
    pub clean_rms: f32,
    /// Online estimated acoustic speaker->mic coupling ratio (`mic_rms / far_rms`).
    pub echo_gain_est: f32,
}

pub struct NlmsAec {
    weights: [f32; TAPS],
    /// Rolling history of far-end reference samples (newest at back).
    far_hist: Vec<f32>,
    delay_samples: usize,
    delay_locked: bool,
    last_best_ncc: f32,
    frames_since_delay_check: u32,
    adapted_frames: u32,
    dtd_hangover: u32,
    erle_ema_db: f32,
    echo_gain_ema: f32,
}

impl Default for NlmsAec {
    fn default() -> Self {
        Self::new()
    }
}

impl NlmsAec {
    pub fn new() -> Self {
        Self {
            weights: [0.0; TAPS],
            far_hist: vec![0.0; HIST_CAP],
            delay_samples: 0,
            delay_locked: false,
            last_best_ncc: 0.0,
            frames_since_delay_check: 0,
            adapted_frames: 0,
            dtd_hangover: 0,
            erle_ema_db: 0.0,
            echo_gain_ema: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.weights.fill(0.0);
        self.far_hist.fill(0.0);
        self.delay_samples = 0;
        self.delay_locked = false;
        self.last_best_ncc = 0.0;
        self.frames_since_delay_check = 0;
        self.adapted_frames = 0;
        self.dtd_hangover = 0;
        self.erle_ema_db = 0.0;
        self.echo_gain_ema = 0.0;
    }

    /// Process one mic PCM16 packet alongside the corresponding far-end reference PCM16 packet.
    /// When `enabled == false` (e.g. Headphones mode) or far-end is silent, returns `mic` unchanged.
    pub fn process_block(
        &mut self,
        mic: &[i16],
        far_end: &[i16],
        enabled: bool,
    ) -> (Vec<i16>, AecStats) {
        let n = mic.len();
        if n == 0 {
            return (Vec::new(), AecStats::default());
        }

        // Always keep far-end history updated so delay alignment is warm immediately.
        let mut far_f32 = Vec::with_capacity(n);
        let mut far_sq = 0.0f64;
        for i in 0..n {
            let s = far_end.get(i).copied().unwrap_or(0);
            let v = f32::from(s) / 32768.0;
            far_sq += f64::from(v) * f64::from(v);
            far_f32.push(v);
        }
        let far_rms = (far_sq / n as f64).sqrt() as f32;

        // Shift far_hist left by n and append new far-end block.
        if n >= HIST_CAP {
            self.far_hist.copy_from_slice(&far_f32[n - HIST_CAP..]);
        } else {
            self.far_hist.copy_within(n..HIST_CAP, 0);
            self.far_hist[HIST_CAP - n..].copy_from_slice(&far_f32);
        }

        // Check if there is any recent far-end energy inside the delay+filter window.
        let win_energy: f32 = self.far_hist[HIST_CAP - (MAX_DELAY_SAMPLES + TAPS)..]
            .iter()
            .map(|&x| x * x)
            .sum();
        let ref_active = far_rms > 0.002 || win_energy > 1e-3;

        let mut d_f32 = Vec::with_capacity(n);
        let mut d_sq = 0.0f64;
        for &s in mic {
            let v = f32::from(s) / 32768.0;
            d_sq += f64::from(v) * f64::from(v);
            d_f32.push(v);
        }
        let d_rms = (d_sq / n as f64).sqrt() as f32;

        if !enabled || !ref_active {
            self.dtd_hangover = 0;
            return (
                mic.to_vec(),
                AecStats {
                    active: false,
                    erle_db: 0.0,
                    inst_erle_db: 0.0,
                    delay_ms: self.delay_samples as f32 * 1000.0 / SAMPLE_RATE as f32,
                    delay_locked: self.delay_locked,
                    best_ncc: self.last_best_ncc,
                    adapted_frames: self.adapted_frames,
                    double_talk: false,
                    dtd_trigger: false,
                    mic_rms: d_rms,
                    far_rms,
                    pred_echo_rms: 0.0,
                    clean_rms: d_rms,
                    echo_gain_est: self.echo_gain_ema,
                },
            );
        }

        // Coarse bulk-delay estimation via normalized cross-correlation (runs until locked
        // or re-checked every 25 frames when not in double-talk).
        self.frames_since_delay_check += 1;
        if (!self.delay_locked || self.frames_since_delay_check >= 25)
            && self.dtd_hangover == 0
            && d_rms > 0.004
        {
            let (maybe_lag, best_ncc) = self.estimate_bulk_delay(&d_f32);
            self.last_best_ncc = best_ncc;
            if let Some(best_lag) = maybe_lag {
                let target_delay = best_lag.saturating_sub(24);
                if !self.delay_locked || target_delay.abs_diff(self.delay_samples) > 48 {
                    self.delay_samples = target_delay.min(MAX_DELAY_SAMPLES);
                    self.weights.fill(0.0);
                    self.adapted_frames = 0;
                    self.delay_locked = true;
                }
                self.frames_since_delay_check = 0;
            }
        }

        // Pass 1: Predict echo over the frame with frozen weights to detect double-talk cleanly.
        let mut y_buf = vec![0.0f32; n];
        let mut e_buf = vec![0.0f32; n];
        let mut y_sq = 0.0f64;
        let mut e_sq = 0.0f64;

        let base_start = HIST_CAP - n;
        for i in 0..n {
            let cur_pos = base_start + i;
            let ref_end = cur_pos.saturating_sub(self.delay_samples);
            let mut y = 0.0f32;
            if ref_end + 1 >= TAPS {
                let start = ref_end + 1 - TAPS;
                let x_slice = &self.far_hist[start..=ref_end];
                // Dot product (newest sample at index TAPS - 1 corresponds to tap 0).
                for k in 0..TAPS {
                    y += self.weights[k] * x_slice[TAPS - 1 - k];
                }
            }
            let e = d_f32[i] - y;
            y_buf[i] = y;
            e_buf[i] = e;
            y_sq += f64::from(y) * f64::from(y);
            e_sq += f64::from(e) * f64::from(e);
        }

        let y_rms = (y_sq / n as f64).sqrt() as f32;
        let e_rms = (e_sq / n as f64).sqrt() as f32;

        // Divergence / overshoot detection: if predicted echo vastly exceeds the mic signal or
        // subtraction severely amplified energy (`e_rms > 1.55 * d_rms`, e.g. clock jitter or
        // abrupt speaker gain drop), weights are genuinely misaligned — decay & re-lock instead
        // of freezing as double-talk. Keep margin above ~1.3x so legitimate double-talk (where
        // echo + user can briefly interfere destructively in `d`) still triggers DTD cleanly.
        let aec_overshoot = d_rms > 0.005 && (e_rms > d_rms * 1.55 || y_rms > d_rms * 1.80);
        if aec_overshoot {
            self.dtd_hangover = 0;
            for w in &mut self.weights {
                *w *= 0.5;
            }
            self.erle_ema_db *= 0.5;
            self.frames_since_delay_check = 25;
        }

        // Double-Talk Detector: ONLY activate once delay is locked, NLMS has genuinely converged
        // (erle >= 4 dB), and filter is NOT overshooting.
        let dtd_trigger = !aec_overshoot
            && self.delay_locked
            && self.adapted_frames >= 8
            && self.erle_ema_db >= 4.0
            && d_rms > 0.020
            && e_rms > 0.72 * d_rms
            && d_rms > 1.30 * y_rms.max(0.012);
        if dtd_trigger {
            self.dtd_hangover = 5; // 100 ms freeze hangover
        } else if self.dtd_hangover > 0 {
            self.dtd_hangover -= 1;
        }
        let double_talk = self.dtd_hangover > 0;

        // Track online acoustic coupling ratio (mic / aligned far-end) during single-talk
        // so barge-in adapts automatically to whatever Mac speaker volume the user sets.
        if !double_talk && d_rms > 0.005 {
            let aligned_end = (HIST_CAP - n).saturating_sub(self.delay_samples) + n;
            let aligned_start = aligned_end.saturating_sub(n);
            let aligned_slice = &self.far_hist[aligned_start..aligned_end.min(HIST_CAP)];
            if !aligned_slice.is_empty() {
                let a_sq: f64 = aligned_slice
                    .iter()
                    .map(|&x| f64::from(x) * f64::from(x))
                    .sum();
                let aligned_far_rms = (a_sq / aligned_slice.len() as f64).sqrt() as f32;
                if aligned_far_rms > 0.015 {
                    let inst_gain = (d_rms / aligned_far_rms).clamp(0.10, 3.0);
                    self.echo_gain_ema = if self.echo_gain_ema <= 0.0 {
                        inst_gain
                    } else {
                        self.echo_gain_ema * 0.90 + inst_gain * 0.10
                    };
                }
            }
        }

        let mut inst_erle =
            (10.0 * ((d_sq + 1e-9) / (e_sq + 1e-9)).log10() as f32).clamp(-6.0, 40.0);
        // Pass 2: If single-talk (pure echo), run per-sample NLMS adaptation & compute updated residual.
        if !double_talk {
            e_sq = 0.0;
            for i in 0..n {
                let cur_pos = base_start + i;
                let ref_end = cur_pos.saturating_sub(self.delay_samples);
                if ref_end + 1 >= TAPS {
                    let start = ref_end + 1 - TAPS;
                    let x_slice = &self.far_hist[start..=ref_end];
                    let mut y = 0.0f32;
                    let mut x_norm = NLMS_EPS;
                    for k in 0..TAPS {
                        let xk = x_slice[TAPS - 1 - k];
                        y += self.weights[k] * xk;
                        x_norm += xk * xk;
                    }
                    let e = d_f32[i] - y;
                    let step = (NLMS_MU * e) / x_norm;
                    for k in 0..TAPS {
                        let xk = x_slice[TAPS - 1 - k];
                        self.weights[k] = (self.weights[k] + step * xk).clamp(-2.0, 2.0);
                    }
                    e_buf[i] = e;
                    e_sq += f64::from(e) * f64::from(e);
                } else {
                    e_sq += f64::from(e_buf[i]) * f64::from(e_buf[i]);
                }
            }
            self.adapted_frames = self.adapted_frames.saturating_add(1);
            inst_erle = (10.0 * ((d_sq + 1e-9) / (e_sq + 1e-9)).log10() as f32).clamp(-6.0, 40.0);
            self.erle_ema_db = if self.adapted_frames <= 1 {
                inst_erle
            } else {
                self.erle_ema_db * 0.80 + inst_erle * 0.20
            };
        }

        let mut final_e_rms = (e_sq / n as f64).sqrt() as f32;
        // Hard Non-Amplification Invariant: AEC must NEVER output a wildly louder phantom signal
        // than the raw mic (prevents 3x-40x echo blow-ups on phase jumps / gain steps).
        let max_allowed_rms = if double_talk {
            d_rms * 1.35
        } else {
            d_rms * 1.05
        };
        let out_pcm = if final_e_rms > max_allowed_rms {
            final_e_rms = d_rms;
            inst_erle = 0.0;
            self.erle_ema_db *= 0.6;
            mic.to_vec()
        } else {
            let mut out = Vec::with_capacity(n);
            for &e in &e_buf {
                let s = (e.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                out.push(s);
            }
            out
        };

        (
            out_pcm,
            AecStats {
                active: true,
                erle_db: self.erle_ema_db.max(0.0),
                inst_erle_db: inst_erle,
                delay_ms: self.delay_samples as f32 * 1000.0 / SAMPLE_RATE as f32,
                delay_locked: self.delay_locked,
                best_ncc: self.last_best_ncc,
                adapted_frames: self.adapted_frames,
                double_talk,
                dtd_trigger,
                mic_rms: d_rms,
                far_rms,
                pred_echo_rms: y_rms,
                clean_rms: final_e_rms,
                echo_gain_est: self.echo_gain_ema,
            },
        )
    }

    fn estimate_bulk_delay(&self, mic: &[f32]) -> (Option<usize>, f32) {
        let n = mic.len();
        let mut mic_e_sub = 0.0f32;
        let mut idx = 0;
        while idx < n {
            mic_e_sub += mic[idx] * mic[idx];
            idx += 2;
        }
        if mic_e_sub < 5e-6 {
            return (None, 0.0);
        }
        let base_start = HIST_CAP - n;
        let mut best_lag = 0usize;
        let mut best_ncc = 0.0f32;

        // Coarse search in 16-sample (1 ms) hops up to MAX_DELAY_SAMPLES (240 ms).
        let mut lag = 0usize;
        while lag <= MAX_DELAY_SAMPLES {
            if base_start < lag {
                break;
            }
            let start = base_start - lag;
            let ref_slice = &self.far_hist[start..start + n];
            let mut dot = 0.0f32;
            let mut ref_e = 0.0f32;
            // Subsample by 2 for exact Cauchy-Schwarz NCC in [0, 1] (< 0.12 ms per frame).
            let mut i = 0;
            while i < n {
                dot += mic[i] * ref_slice[i];
                ref_e += ref_slice[i] * ref_slice[i];
                i += 2;
            }
            if ref_e > 5e-6 {
                let ncc = (dot.abs() / (mic_e_sub * ref_e).sqrt().max(1e-6)).clamp(0.0, 1.0);
                if ncc > best_ncc {
                    best_ncc = ncc;
                    best_lag = lag;
                }
            }
            lag += 16;
        }

        if best_ncc >= 0.30 {
            (Some(best_lag), best_ncc)
        } else {
            (None, best_ncc)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_speech_signal(len: usize, seed: u64) -> Vec<i16> {
        // Broadband pseudo-noise modulated by speech-like envelope so NLMS excites all frequencies.
        let mut s = seed;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = ((s >> 33) as i32 as f32 / (i32::MAX as f32)) - 0.5;
            let env = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.5 * (i as f32 / 16000.0)).sin();
            out.push((r * env * 22000.0).clamp(-32767.0, 32767.0) as i16);
        }
        out
    }

    fn simulate_room_echo(far: &[i16], delay: usize) -> Vec<i16> {
        let mut echo = vec![0i16; far.len()];
        // 3-tap room impulse response at `delay`, `delay+12`, `delay+37`
        for i in 0..far.len() {
            let mut acc = 0.0f32;
            if i >= delay {
                acc += 0.42 * f32::from(far[i - delay]);
            }
            if i >= delay + 12 {
                acc -= 0.14 * f32::from(far[i - delay - 12]);
            }
            if i >= delay + 37 {
                acc += 0.06 * f32::from(far[i - delay - 37]);
            }
            echo[i] = acc.round().clamp(-32768.0, 32767.0) as i16;
        }
        echo
    }

    #[test]
    fn reference_overflow_is_reported_even_if_consumer_takes_the_whole_ring() {
        let reference = RefPcmRing::new();
        reference.push_scaled(&vec![1; REF_PCM_RING_CAP + 17], 1.);
        let mut pcm = Vec::new();
        let stats = reference.pop_aligned_with_stats(REF_PCM_RING_CAP, &mut pcm);
        assert_eq!(stats.dropped_overflow, 17);
        assert_eq!(stats.zero_padded, 0);
        assert_eq!(
            reference
                .pop_aligned_with_stats(320, &mut pcm)
                .dropped_overflow,
            0
        );
    }

    #[test]
    fn nlms_achieves_strong_erle_on_delayed_room_echo() {
        let far = pseudo_speech_signal(16_000, 42); // 1.0 s
        let echo = simulate_room_echo(&far, 512); // 32 ms delay
        let mut aec = NlmsAec::new();
        let mut last_stats = AecStats::default();
        let mut tail_mic_sq = 0.0f64;
        let mut tail_err_sq = 0.0f64;

        for (idx, (m, f)) in echo.chunks(320).zip(far.chunks(320)).enumerate() {
            let (clean, stats) = aec.process_block(m, f, true);
            last_stats = stats;
            if idx >= 15 {
                // Measure steady-state after 300 ms convergence
                for (&ms, &cs) in m.iter().zip(&clean) {
                    tail_mic_sq += f64::from(ms) * f64::from(ms);
                    tail_err_sq += f64::from(cs) * f64::from(cs);
                }
            }
        }
        let steady_erle = 10.0 * ((tail_mic_sq + 1.0) / (tail_err_sq + 1.0)).log10();
        assert!(
            steady_erle >= 12.0,
            "expected steady ERLE >= 12 dB, got {steady_erle:.2} dB (ema={:.2} dB, delay={:.1} ms)",
            last_stats.erle_db,
            last_stats.delay_ms
        );
    }

    #[test]
    fn double_talk_preserves_user_speech_over_echo() {
        let far = pseudo_speech_signal(16_000, 99);
        let echo = simulate_room_echo(&far, 320); // 20 ms delay
        let mut aec = NlmsAec::new();

        // Converge for 500 ms (25 packets)
        for (m, f) in echo[..8000].chunks(320).zip(far[..8000].chunks(320)) {
            let _ = aec.process_block(m, f, true);
        }

        // Now inject strong 440 Hz user speech over echo for 200 ms (10 packets)
        let mut saw_dtd = false;
        let mut dot = 0.0f64;
        let mut u_sq = 0.0f64;
        let mut c_sq = 0.0f64;
        for blk in 0..10 {
            let off = 8000 + blk * 320;
            let mut mixed = Vec::with_capacity(320);
            let mut user = Vec::with_capacity(320);
            for i in 0..320 {
                let t = (off + i) as f32 / 16000.0;
                let u = ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 14000.0) as i16;
                user.push(u);
                let sum = (i32::from(echo[off + i]) + i32::from(u)).clamp(-32768, 32767) as i16;
                mixed.push(sum);
            }
            let (clean, stats) = aec.process_block(&mixed, &far[off..off + 320], true);
            if stats.double_talk {
                saw_dtd = true;
            }
            for (&u, &c) in user.iter().zip(&clean) {
                dot += f64::from(u) * f64::from(c);
                u_sq += f64::from(u) * f64::from(u);
                c_sq += f64::from(c) * f64::from(c);
            }
        }
        let corr = dot / (u_sq.sqrt() * c_sq.sqrt()).max(1.0);
        assert!(saw_dtd, "expected Double-Talk Detector to activate");
        assert!(
            corr > 0.90,
            "expected preserved user speech correlation > 0.90, got {corr:.3}"
        );
    }

    #[test]
    fn bypasses_bit_identically_when_disabled_or_silent() {
        let mut aec = NlmsAec::new();
        let mic = vec![1234i16; 320];
        let far = vec![5000i16; 320];
        let (out_disabled, st1) = aec.process_block(&mic, &far, false);
        assert_eq!(out_disabled, mic);
        assert!(!st1.active);

        let silent = vec![0i16; 320];
        let mut aec2 = NlmsAec::new();
        let (out_silent, st2) = aec2.process_block(&mic, &silent, true);
        assert_eq!(out_silent, mic);
        assert!(!st2.active);
    }

    #[test]
    fn locks_long_macos_coreaudio_delay_without_dtd_deadlock() {
        // 160 ms round-trip delay (2560 samples @ 16 kHz) with loud 0.85x speaker coupling.
        let far = pseudo_speech_signal(24_000, 777); // 1.5 s
        let mut echo = vec![0i16; far.len()];
        let delay = 2_560usize;
        for i in delay..far.len() {
            echo[i] = (0.85 * f32::from(far[i - delay]))
                .round()
                .clamp(-32768.0, 32767.0) as i16;
        }
        let mut aec = NlmsAec::new();
        let mut last = AecStats::default();
        for (m, f) in echo.chunks(320).zip(far.chunks(320)) {
            let (_, st) = aec.process_block(m, f, true);
            last = st;
        }
        assert!(
            last.delay_locked,
            "expected AEC to lock 160 ms CoreAudio delay"
        );
        assert!(
            last.erle_db >= 12.0,
            "expected converged ERLE >= 12 dB at 160 ms delay, got {:.2} dB",
            last.erle_db
        );
        assert!(
            last.echo_gain_est > 0.5 && last.echo_gain_est < 1.2,
            "expected echo_gain_est near 0.85, got {:.2}",
            last.echo_gain_est
        );
    }

    #[test]
    fn realtime_tap_drains_synchronously_without_overflow() {
        let ring = RefPcmRing::new();
        let (mut prod, cons) = rtrb::RingBuffer::<i16>::new(4096);
        ring.attach_realtime_tap(cons);

        let mut out = Vec::new();
        for step in 0..10 {
            for i in 0..320 {
                prod.push(((step * 320 + i) % 1000) as i16).expect("push");
            }
            let stats = ring.pop_aligned_with_stats(320, &mut out);
            assert_eq!(out.len(), 320);
            assert_eq!(stats.dropped_overflow, 0);
            assert_eq!(stats.zero_padded, 0);
        }
    }

    #[test]
    fn never_amplifies_output_above_raw_mic_on_sudden_phase_jump() {
        let far = pseudo_speech_signal(16_000, 1234);
        let echo = simulate_room_echo(&far, 512);
        let mut aec = NlmsAec::new();
        // Converge for 500 ms
        for (m, f) in echo[..8000].chunks(320).zip(far[..8000].chunks(320)) {
            let _ = aec.process_block(m, f, true);
        }
        // Now suddenly invert phase & drop mic to quiet room noise while far-end is still loud!
        let quiet_mic = vec![300i16; 320]; // ~0.009 RMS
        for f in far[8000..11200].chunks(320) {
            let (clean, st) = aec.process_block(&quiet_mic, f, true);
            let clean_rms = crate::measure_pcm_levels(&clean).0;
            let raw_rms = crate::measure_pcm_levels(&quiet_mic).0;
            assert!(
                clean_rms <= raw_rms * 1.05 + 1e-4,
                "AEC amplified quiet mic {raw_rms:.4} -> {clean_rms:.4} (pred={:.4})",
                st.pred_echo_rms
            );
        }
    }
}
