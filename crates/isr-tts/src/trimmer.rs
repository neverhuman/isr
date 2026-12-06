//! Click-free streaming leading-silence trimmer for XSR mono PCM16 output (16 kHz v1 / 24 kHz v2).
//!
//! `LeadingSilenceTrimmer` drops excess leading silence while retaining a 20 ms pre-pad
//! (preserving unvoiced onset consonants like `/f/`, `/s/`, `/t/`) with a smooth 5 ms
//! raised-cosine fade-in, then switches permanently to zero-overhead pass-through for the
//! remainder of the utterance.

use std::collections::VecDeque;

use xsr_audio::SAMPLE_RATE;

/// Default audible threshold (-40 dBFS RMS over a 10 ms frame).
pub const DEFAULT_TRIM_THRESHOLD_DBFS: f32 = -40.0;

#[derive(Debug, Clone)]
pub struct LeadingSilenceTrimmer {
    enabled: bool,
    triggered: bool,
    sample_rate: u32,
    frame_samples: usize,
    prepad_samples: usize,
    fade_in_samples: usize,
    max_trim_samples: usize,
    threshold_dbfs: f32,
    prepad: VecDeque<i16>,
    pending: Vec<i16>,
    trimmed_samples: usize,
}

impl LeadingSilenceTrimmer {
    pub fn new(enabled: bool) -> Self {
        Self::with_threshold_and_rate(enabled, DEFAULT_TRIM_THRESHOLD_DBFS, SAMPLE_RATE)
    }

    pub fn new_with_rate(enabled: bool, sample_rate: u32) -> Self {
        Self::with_threshold_and_rate(enabled, DEFAULT_TRIM_THRESHOLD_DBFS, sample_rate)
    }

    pub fn with_threshold(enabled: bool, threshold_dbfs: f32) -> Self {
        Self::with_threshold_and_rate(enabled, threshold_dbfs, SAMPLE_RATE)
    }

    pub fn with_threshold_and_rate(enabled: bool, threshold_dbfs: f32, sample_rate: u32) -> Self {
        let sr = sample_rate.max(8_000);
        let frame_samples = ((sr as usize) / 100).max(1); // 10 ms
        let prepad_samples = ((sr as usize) * 20 / 1000).max(1); // 20 ms
        let fade_in_samples = ((sr as usize) * 5 / 1000).max(1); // 5 ms
        let max_trim_samples = ((sr as usize) * 450 / 1000).max(1); // 450 ms safety cap
        Self {
            enabled,
            triggered: !enabled,
            sample_rate: sr,
            frame_samples,
            prepad_samples,
            fade_in_samples,
            max_trim_samples,
            threshold_dbfs,
            prepad: VecDeque::with_capacity(prepad_samples + frame_samples),
            pending: Vec::with_capacity(frame_samples),
            trimmed_samples: 0,
        }
    }

    #[inline]
    pub fn is_triggered(&self) -> bool {
        self.triggered
    }

    #[inline]
    pub fn trimmed_samples(&self) -> usize {
        self.trimmed_samples
    }

    #[inline]
    pub fn trimmed_ms(&self) -> f64 {
        self.trimmed_samples as f64 / (f64::from(self.sample_rate) / 1000.0)
    }

    /// Process a mono PCM16 chunk into `out`.
    ///
    /// While leading silence is being trimmed, `out` may remain empty until the first audible
    /// frame (or 450 ms safety cap) is reached. Once triggered, all subsequent chunks pass
    /// through unchanged.
    pub fn process(&mut self, pcm: &[i16], out: &mut Vec<i16>) {
        out.clear();
        if pcm.is_empty() {
            return;
        }
        if !self.enabled || self.triggered {
            out.extend_from_slice(pcm);
            return;
        }

        // Append into pending buffer so frame analysis works cleanly across arbitrary chunk sizes.
        self.pending.extend_from_slice(pcm);
        let mut offset = 0usize;
        while offset + self.frame_samples <= self.pending.len() {
            let frame = &self.pending[offset..offset + self.frame_samples];
            let audible = frame_rms_dbfs(frame) > self.threshold_dbfs;
            let hit_cap = self.trimmed_samples + offset >= self.max_trim_samples;

            if audible || hit_cap {
                self.triggered = true;
                // Emit rolling 20 ms pre-pad + rest of pending buffer starting at `offset`.
                let rest = &self.pending[offset..];
                out.reserve(self.prepad.len() + rest.len());
                out.extend(self.prepad.drain(..));
                out.extend_from_slice(rest);
                apply_cosine_fade_in(out, self.fade_in_samples);
                self.pending.clear();
                return;
            }

            // Still leading silence: push frame into rolling pre-pad and count evicted samples.
            for &s in frame {
                if self.prepad.len() >= self.prepad_samples {
                    self.prepad.pop_front();
                    self.trimmed_samples += 1;
                }
                self.prepad.push_back(s);
            }
            offset += self.frame_samples;
        }

        if offset > 0 {
            self.pending.drain(..offset);
        }
    }

    /// Flush any retained pre-pad/pending samples at end-of-utterance (if speech never crossed
    /// threshold, release buffered tail so ultra-short whispers are never swallowed).
    pub fn flush(&mut self, out: &mut Vec<i16>) {
        out.clear();
        if !self.enabled || self.triggered {
            return;
        }
        self.triggered = true;
        if self.prepad.is_empty() && self.pending.is_empty() {
            return;
        }
        out.reserve(self.prepad.len() + self.pending.len());
        out.extend(self.prepad.drain(..));
        out.append(&mut self.pending);
        apply_cosine_fade_in(out, self.fade_in_samples);
    }
}

fn apply_cosine_fade_in(pcm: &mut [i16], fade_samples: usize) {
    let n = pcm.len().min(fade_samples);
    if n == 0 {
        return;
    }
    for (i, sample) in pcm.iter_mut().take(n).enumerate() {
        let phase = (i as f32 + 0.5) / n as f32;
        let gain = 0.5 * (1.0 - (std::f32::consts::PI * phase).cos());
        *sample = (f32::from(*sample) * gain).round() as i16;
    }
}

fn frame_rms_dbfs(frame: &[i16]) -> f32 {
    if frame.is_empty() {
        return -120.0;
    }
    let sum_sq: f64 = frame
        .iter()
        .map(|&s| {
            let v = f64::from(s) / 32768.0;
            v * v
        })
        .sum();
    let rms = (sum_sq / frame.len() as f64).sqrt() as f32;
    20.0 * rms.max(1e-6).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_leading_silence_preserving_20ms_prepad_and_passes_through() {
        let mut trimmer = LeadingSilenceTrimmer::new(true);
        let mut out = Vec::new();

        // 250 ms silence (4000 samples) + 200 ms loud tone (3200 samples)
        let mut pcm = vec![0i16; 4000];
        for i in 0..3200 {
            pcm.push(((i as f32 * 0.2).sin() * 14_000.0) as i16);
        }

        // Feed in 160 ms chunks (2560 samples, matching XSR's 4-frame chunk)
        let mut collected = Vec::new();
        for chunk in pcm.chunks(2560) {
            trimmer.process(chunk, &mut out);
            collected.extend_from_slice(&out);
        }
        assert!(trimmer.is_triggered());
        // 250 ms silence - 20 ms pre-pad = 230 ms trimmed (3680 samples)
        assert_eq!(trimmer.trimmed_samples(), 3680);
        assert!((trimmer.trimmed_ms() - 230.0).abs() < 1e-3);
        assert_eq!(collected.len(), 320 + 3200);

        // Subsequent chunk passes through bit-identically
        let tail = vec![1234i16; 640];
        trimmer.process(&tail, &mut out);
        assert_eq!(out, tail);
    }

    #[test]
    fn disabled_trimmer_is_bit_identical_pass_through() {
        let mut trimmer = LeadingSilenceTrimmer::new(false);
        let mut out = Vec::new();
        let pcm = vec![0i16; 4000];
        trimmer.process(&pcm, &mut out);
        assert_eq!(out, pcm);
        assert_eq!(trimmer.trimmed_samples(), 0);
    }

    #[test]
    fn safety_cap_releases_quiet_audio_after_450ms() {
        let mut trimmer = LeadingSilenceTrimmer::new(true);
        let mut out = Vec::new();
        let quiet = vec![5i16; 9600]; // 600 ms whisper-quiet
        trimmer.process(&quiet, &mut out);
        assert!(trimmer.is_triggered());
        assert!(!out.is_empty());
        assert!(trimmer.trimmed_ms() <= 455.0);
    }

    #[test]
    fn trims_24khz_leading_silence_preserving_20ms_prepad() {
        let mut trimmer = LeadingSilenceTrimmer::new_with_rate(true, 24_000);
        let mut out = Vec::new();
        // 250 ms silence (6000 samples @ 24 kHz) + 200 ms tone (4800 samples)
        let mut pcm = vec![0i16; 6000];
        for i in 0..4800 {
            pcm.push(((i as f32 * 0.15).sin() * 14_000.0) as i16);
        }
        let mut collected = Vec::new();
        for chunk in pcm.chunks(4096) {
            trimmer.process(chunk, &mut out);
            collected.extend_from_slice(&out);
        }
        assert!(trimmer.is_triggered());
        // 250 ms - 20 ms pre-pad = 230 ms trimmed (5520 samples @ 24 kHz)
        assert_eq!(trimmer.trimmed_samples(), 5520);
        assert!((trimmer.trimmed_ms() - 230.0).abs() < 1e-3);
        assert_eq!(collected.len(), 480 + 4800);
    }
}
