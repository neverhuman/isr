//! Full-duplex low-latency 16 kHz audio capture, playback with smooth ducking & far-end
//! reference energy tracking, and 2-stage barge-in interruption detection.

pub mod aec;
pub mod barge_in;
pub mod capture;
pub mod chimes;
pub mod playback;
mod render;
pub use render::{RenderSnapshot, RenderSource};
pub mod second_speaker;
pub mod sleep_gate;
#[cfg(target_os = "macos")]
mod voice_processing;

pub use aec::{AecStats, NlmsAec, RefPcmRing, RefPopStats};
pub use barge_in::{BargeInDetector, BargeInSignal, BargeInTelemetry, RefEnergyRing};
pub use capture::{AudioCapture, AudioPacket, CaptureFormat, DeviceInfo, PACKET_SAMPLES};
pub use chimes::{synthesize_chime, synthesize_chime_at_rate, ChimeKind};
pub use playback::{AudioSink, AudioTelemetry, CubicResampler, WAVEFORM_BINS};
pub use sleep_gate::{SleepEvent, SleepGate, SleepState};

pub const SAMPLE_RATE: u32 = 16_000;

/// Compute normalized linear RMS (0.0..=1.0) and peak for a 16-bit PCM block.
pub fn measure_pcm_levels(pcm: &[i16]) -> (f32, f32) {
    if pcm.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in pcm {
        let v = f32::from(s) / 32768.0;
        let av = v.abs();
        if av > peak {
            peak = av;
        }
        sum_sq += f64::from(v) * f64::from(v);
    }
    let rms = (sum_sq / pcm.len() as f64).sqrt() as f32;
    (rms, peak)
}
