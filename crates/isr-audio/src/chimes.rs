//! Zero-asset mathematical PCM16 tactile chime synthesizer for subtle JARVIS audio cues.

use crate::SAMPLE_RATE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChimeKind {
    /// Soft ascending harmonic pulse (C5 -> G5, 36 ms) when waking from Dormant sleep.
    Wake,
    /// Ultra-crisp muted low-mid tap (22 ms) confirming manual or voice barge-in.
    Interrupt,
    /// Gentle two-tone shimmer (48 ms) when escalating to the deep reasoning model.
    Escalate,
}

/// Synthesize a gentle, click-free Hann-windowed 16 kHz mono PCM16 chime (~ -26 dBFS).
pub fn synthesize_chime(kind: ChimeKind) -> Vec<i16> {
    synthesize_chime_at_rate(kind, SAMPLE_RATE)
}

/// Synthesize a gentle, click-free Hann-windowed mono PCM16 chime (~ -26 dBFS) at `sample_rate` Hz.
pub fn synthesize_chime_at_rate(kind: ChimeKind, sample_rate: u32) -> Vec<i16> {
    let sr = sample_rate.max(8_000) as f32;
    let amp = 1650.0f32; // ~ -26 dBFS: subtle, pleasant, never startling
    match kind {
        ChimeKind::Wake => {
            let n = (sr * 0.036) as usize;
            (0..n)
                .map(|i| {
                    let u = i as f32 / n as f32;
                    let env = 0.5 * (1.0 - (std::f32::consts::TAU * u).cos());
                    let freq = 523.25 + (783.99 - 523.25) * u;
                    let phase = std::f32::consts::TAU * freq * (i as f32 / sr);
                    (phase.sin() * env * amp).round() as i16
                })
                .collect()
        }
        ChimeKind::Interrupt => {
            let n = (sr * 0.022) as usize;
            (0..n)
                .map(|i| {
                    let u = i as f32 / n as f32;
                    let env =
                        (1.0 - u) * (1.0 - u) * 0.5 * (1.0 - (std::f32::consts::TAU * u).cos());
                    let freq = 392.0 - 90.0 * u;
                    let phase = std::f32::consts::TAU * freq * (i as f32 / sr);
                    (phase.sin() * env * amp * 1.1).round() as i16
                })
                .collect()
        }
        ChimeKind::Escalate => {
            let n = (sr * 0.048) as usize;
            (0..n)
                .map(|i| {
                    let u = i as f32 / n as f32;
                    let env = 0.5 * (1.0 - (std::f32::consts::TAU * u).cos());
                    let t = i as f32 / sr;
                    let tone = 0.65 * (std::f32::consts::TAU * 659.25 * t).sin()
                        + 0.35 * (std::f32::consts::TAU * 987.77 * t).sin();
                    (tone * env * amp).round() as i16
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chimes_are_non_empty_and_non_clipping() {
        for kind in [ChimeKind::Wake, ChimeKind::Interrupt, ChimeKind::Escalate] {
            let pcm = synthesize_chime(kind);
            assert!(pcm.len() >= 300);
            let peak = pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
            assert!(peak > 100 && peak < 4000, "unexpected chime peak {peak}");

            let pcm24 = synthesize_chime_at_rate(kind, 24_000);
            assert!(
                pcm24.len() > pcm.len(),
                "24 kHz chime should have 1.5x samples"
            );
            let peak24 = pcm24.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
            assert!(
                peak24 > 100 && peak24 < 4000,
                "unexpected 24 kHz chime peak {peak24}"
            );
        }
    }
}
