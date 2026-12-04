//! Pure-Rust 16 kHz Normalized Least Mean Squares (NLMS) Adaptive Acoustic Echo Canceller
//! with automatic coarse delay alignment and Double-Talk Detection (DTD).
//!
//! Subtracts predicted speaker echo `y[n] = w^T x[n - delay]` from live mic PCM `d[n]` before
//! feeding `earshot` VAD and JSR ASR, enabling clean open-speaker barge-in without headphones.

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::SAMPLE_RATE;

const TAPS: usize = 256; // 16 ms FIR impulse-response span @ 16 kHz
const MAX_DELAY_SAMPLES: usize = 1_920; // 120 ms max acoustic path delay
const HIST_CAP: usize = MAX_DELAY_SAMPLES + TAPS + 640;
const NLMS_MU: f32 = 0.45;
const NLMS_EPS: f32 = 1e-3;
const REF_PCM_RING_CAP: usize = 4_800; // 300 ms far-end PCM buffer

/// Shared 16 kHz mono far-end playback PCM ring updated by [`crate::AudioSink`] and consumed
/// by [`NlmsAec`] on the capture tick.
#[derive(Debug)]
pub struct RefPcmRing {
    buf: Mutex<VecDeque<i16>>,
}

impl Default for RefPcmRing {
    fn default() -> Self {
        Self::new()
    }
}

impl RefPcmRing {
    pub fn new() -> Self {
        Self {
            buf: Mutex::new(VecDeque::with_capacity(REF_PCM_RING_CAP)),
        }
    }

    pub fn push_scaled(&self, pcm: &[i16], gain: f32) {
        let Ok(mut q) = self.buf.lock() else {
            return;
        };
        let g = gain.clamp(0.0, 1.0);
        for &s in pcm {
            if q.len() >= REF_PCM_RING_CAP {
                q.pop_front();
            }
            let scaled = (f32::from(s) * g).round().clamp(-32768.0, 32767.0) as i16;
            q.push_back(scaled);
        }
    }

    /// Pop up to `n` far-end samples, zero-padding the tail if playback is idle/underrun.
    pub fn pop_aligned(&self, n: usize, out: &mut Vec<i16>) {
        out.clear();
        out.reserve(n);
        if let Ok(mut q) = self.buf.lock() {
            // Keep latency tight: if far-end queue grew far ahead, drop stale oldest excess.
            while q.len() > n * 8 {
                q.pop_front();
            }
            for _ in 0..n {
                out.push(q.pop_front().unwrap_or(0));
            }
        } else {
            out.resize(n, 0);
        }
    }

    pub fn clear(&self) {
        if let Ok(mut q) = self.buf.lock() {
            q.clear();
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AecStats {
    pub active: bool,
    pub erle_db: f32,
    pub delay_ms: f32,
    pub double_talk: bool,
}

pub struct NlmsAec {
    weights: [f32; TAPS],
    /// Rolling history of far-end reference samples (newest at back).
    far_hist: Vec<f32>,
    delay_samples: usize,
    delay_locked: bool,
    frames_since_delay_check: u32,
    adapted_frames: u32,
    dtd_hangover: u32,
    erle_ema_db: f32,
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
            frames_since_delay_check: 0,
            adapted_frames: 0,
            dtd_hangover: 0,
            erle_ema_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.weights.fill(0.0);
        self.far_hist.fill(0.0);
        self.delay_samples = 0;
        self.delay_locked = false;
        self.frames_since_delay_check = 0;
        self.adapted_frames = 0;
        self.dtd_hangover = 0;
        self.erle_ema_db = 0.0;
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

        if !enabled || !ref_active {
            self.dtd_hangover = 0;
            return (
                mic.to_vec(),
                AecStats {
                    active: false,
                    erle_db: 0.0,
                    delay_ms: self.delay_samples as f32 * 1000.0 / SAMPLE_RATE as f32,
                    double_talk: false,
                },
            );
        }

        let mut d_f32 = Vec::with_capacity(n);
        let mut d_sq = 0.0f64;
        for &s in mic {
            let v = f32::from(s) / 32768.0;
            d_sq += f64::from(v) * f64::from(v);
            d_f32.push(v);
        }
        let d_rms = (d_sq / n as f64).sqrt() as f32;

        // Coarse bulk-delay estimation via normalized cross-correlation (runs until locked
        // or re-checked every 25 frames when not in double-talk).
        self.frames_since_delay_check += 1;
        if (!self.delay_locked || self.frames_since_delay_check >= 25)
            && self.dtd_hangover == 0
            && d_rms > 0.004
        {
            if let Some(best_lag) = self.estimate_bulk_delay(&d_f32) {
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

        // Double-Talk Detector: once converged (>= 4 frames), if residual suddenly exceeds
        // both predicted echo and 75% of mic energy, user is speaking -> freeze weights!
        let dtd_trigger = self.adapted_frames >= 4
            && d_rms > 0.020
            && e_rms > 0.72 * d_rms
            && d_rms > 1.30 * y_rms.max(0.012);
        if dtd_trigger {
            self.dtd_hangover = 5; // 100 ms freeze hangover
        } else if self.dtd_hangover > 0 {
            self.dtd_hangover -= 1;
        }
        let double_talk = self.dtd_hangover > 0;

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
            let inst_erle =
                (10.0 * ((d_sq + 1e-9) / (e_sq + 1e-9)).log10() as f32).clamp(-6.0, 40.0);
            self.erle_ema_db = if self.adapted_frames <= 1 {
                inst_erle
            } else {
                self.erle_ema_db * 0.80 + inst_erle * 0.20
            };
        }

        let mut out_pcm = Vec::with_capacity(n);
        for &e in &e_buf {
            let s = (e.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out_pcm.push(s);
        }

        (
            out_pcm,
            AecStats {
                active: true,
                erle_db: self.erle_ema_db.max(0.0),
                delay_ms: self.delay_samples as f32 * 1000.0 / SAMPLE_RATE as f32,
                double_talk,
            },
        )
    }

    fn estimate_bulk_delay(&self, mic: &[f32]) -> Option<usize> {
        let n = mic.len();
        let mic_energy: f32 = mic.iter().map(|&v| v * v).sum();
        if mic_energy < 1e-5 {
            return None;
        }
        let base_start = HIST_CAP - n;
        let mut best_lag = 0usize;
        let mut best_ncc = 0.0f32;

        // Coarse search in 16-sample (1 ms) hops up to MAX_DELAY_SAMPLES.
        let mut lag = 0usize;
        while lag <= MAX_DELAY_SAMPLES {
            if base_start < lag {
                break;
            }
            let start = base_start - lag;
            let ref_slice = &self.far_hist[start..start + n];
            let mut dot = 0.0f32;
            let mut ref_e = 0.0f32;
            // Subsample by 2 for ultra-fast correlation (< 0.08 ms per frame).
            let mut i = 0;
            while i < n {
                dot += mic[i] * ref_slice[i];
                ref_e += ref_slice[i] * ref_slice[i];
                i += 2;
            }
            if ref_e > 1e-5 {
                let ncc = dot.abs() / (mic_energy * 0.5 * ref_e).sqrt().max(1e-6);
                if ncc > best_ncc {
                    best_ncc = ncc;
                    best_lag = lag;
                }
            }
            lag += 16;
        }

        if best_ncc >= 0.35 {
            Some(best_lag)
        } else {
            None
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
}
