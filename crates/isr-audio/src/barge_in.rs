//! Echo-aware 2-stage natural interruption (barge-in) detector.
//!
//! During `Speaking`:
//! 1. **Soft Duck (~60 ms)**: 3 consecutive 20 ms speech frames exceeding the echo-adjusted
//!    threshold smoothly duck TTS playback to 15% and preserve a 300 ms pre-roll PCM buffer.
//! 2. **Hard Interrupt (~140 ms or confirmed non-echo ASR token)**: Cancels LLM + XSR playback
//!    and hands the preserved pre-roll PCM directly to JSR so zero interrupting words are lost.
//! 3. **False-Alarm Recovery (~120 ms silence)**: If the sound stops quickly (cough, desk tap,
//!    short backchannel), smoothly un-ducks TTS playback back to 100%.

use std::collections::VecDeque;
use std::sync::Mutex;

use isr_core::BargeInMode;

use crate::measure_pcm_levels;

const EARSHOT_FRAME: usize = 256;
const PREROLL_MAX_SAMPLES: usize = 16_000 * 350 / 1000; // 350 ms @ 16 kHz
const REF_RING_FRAMES: usize = 16; // 16 * 20 ms = 320 ms acoustic delay window
const PACKET_MS: u32 = 20;

/// Shared far-end playback RMS envelope updated by [`crate::AudioSink`] and read by
/// [`BargeInDetector`] to distinguish speaker echo from genuine user speech.
#[derive(Debug)]
pub struct RefEnergyRing {
    frames: Mutex<VecDeque<f32>>,
}

impl Default for RefEnergyRing {
    fn default() -> Self {
        Self::new()
    }
}

impl RefEnergyRing {
    pub fn new() -> Self {
        let mut q = VecDeque::with_capacity(REF_RING_FRAMES);
        for _ in 0..REF_RING_FRAMES {
            q.push_back(0.0);
        }
        Self {
            frames: Mutex::new(q),
        }
    }

    pub fn push_rms(&self, rms: f32) {
        if let Ok(mut q) = self.frames.lock() {
            if q.len() >= REF_RING_FRAMES {
                q.pop_front();
            }
            q.push_back(rms.clamp(0.0, 1.0));
        }
    }

    pub fn clear(&self) {
        if let Ok(mut q) = self.frames.lock() {
            for slot in q.iter_mut() {
                *slot = 0.0;
            }
        }
    }

    /// Peak playback RMS within the recent acoustic echo window (last ~180 ms).
    pub fn recent_echo_rms(&self) -> f32 {
        let Ok(q) = self.frames.lock() else {
            return 0.0;
        };
        q.iter().rev().take(9).copied().fold(0.0f32, f32::max)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BargeInSignal {
    None,
    /// Stage 1 (~60 ms): Probable user speech detected; duck playback to 15% smoothly.
    SoftDuck,
    /// Stage 2 (~140 ms or ASR word confirmation): Hard cancel playback & LLM; preserve pre-roll.
    HardInterrupt {
        preroll_pcm: Vec<i16>,
    },
    /// Brief transient ended without sustained speech; ramp playback back to 100%.
    FalseAlarmResume,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BargeInTelemetry {
    pub mic_rms: f32,
    pub ref_rms: f32,
    pub vad_prob: f32,
    pub speech_active: bool,
    pub soft_ducking: bool,
}

/// Pluggable VAD trait so unit tests can inject deterministic probabilities alongside `earshot`.
pub trait VadClassifier: Send {
    fn predict(&mut self, frame: &[i16; EARSHOT_FRAME]) -> f32;
}

struct EarshotVad(Box<earshot::Detector>);

impl VadClassifier for EarshotVad {
    fn predict(&mut self, frame: &[i16; EARSHOT_FRAME]) -> f32 {
        let p = self.0.predict_i16(frame);
        if p.is_finite() && (0.0..=1.0).contains(&p) {
            p
        } else {
            0.0
        }
    }
}

pub struct BargeInDetector {
    mode: BargeInMode,
    vad: Box<dyn VadClassifier>,
    vad_buf: [i16; EARSHOT_FRAME],
    vad_len: usize,
    last_vad_prob: f32,
    soft_duck_frames: u32,
    hard_interrupt_frames: u32,
    false_alarm_silence_frames: u32,
    consec_speech_frames: u32,
    consec_silence_frames: u32,
    soft_ducking: bool,
    preroll: VecDeque<i16>,
}

impl BargeInDetector {
    pub fn new(mode: BargeInMode, soft_duck_ms: u32, hard_interrupt_ms: u32) -> Self {
        Self::with_vad(
            mode,
            soft_duck_ms,
            hard_interrupt_ms,
            Box::new(EarshotVad(earshot::Detector::default_boxed())),
        )
    }

    pub fn with_vad(
        mode: BargeInMode,
        soft_duck_ms: u32,
        hard_interrupt_ms: u32,
        vad: Box<dyn VadClassifier>,
    ) -> Self {
        let soft_duck_frames = soft_duck_ms.div_ceil(PACKET_MS).max(2);
        let hard_interrupt_frames = hard_interrupt_ms
            .div_ceil(PACKET_MS)
            .max(soft_duck_frames + 2);
        Self {
            mode,
            vad,
            vad_buf: [0; EARSHOT_FRAME],
            vad_len: 0,
            last_vad_prob: 0.0,
            soft_duck_frames,
            hard_interrupt_frames,
            false_alarm_silence_frames: 8, // 160 ms silence recovers from false alarm without breaking on stop consonants
            consec_speech_frames: 0,
            consec_silence_frames: 0,
            soft_ducking: false,
            preroll: VecDeque::with_capacity(PREROLL_MAX_SAMPLES + 512),
        }
    }

    pub fn set_mode(&mut self, mode: BargeInMode) {
        self.mode = mode;
        self.reset_turn();
    }

    pub fn mode(&self) -> BargeInMode {
        self.mode
    }

    pub fn is_soft_ducking(&self) -> bool {
        self.soft_ducking
    }

    pub fn reset_turn(&mut self) {
        self.consec_speech_frames = 0;
        self.consec_silence_frames = 0;
        self.soft_ducking = false;
        self.preroll.clear();
    }

    /// Force an immediate hard interrupt (e.g. from confirmed non-echo ASR token during SoftDuck
    /// or user pressing `Space`), returning any buffered pre-roll PCM.
    pub fn trigger_hard_interrupt(&mut self) -> Vec<i16> {
        let pcm: Vec<i16> = self.preroll.drain(..).collect();
        self.consec_speech_frames = 0;
        self.consec_silence_frames = 0;
        self.soft_ducking = false;
        pcm
    }

    fn run_vad(&mut self, pcm: &[i16]) -> f32 {
        let mut max_p = self.last_vad_prob * 0.5;
        for &s in pcm {
            self.vad_buf[self.vad_len] = s;
            self.vad_len += 1;
            if self.vad_len == EARSHOT_FRAME {
                let p = self.vad.predict(&self.vad_buf);
                if p > max_p {
                    max_p = p;
                }
                self.vad_len = 0;
            }
        }
        self.last_vad_prob = max_p;
        max_p
    }

    fn push_preroll(&mut self, pcm: &[i16]) {
        for &s in pcm {
            if self.preroll.len() >= PREROLL_MAX_SAMPLES {
                self.preroll.pop_front();
            }
            self.preroll.push_back(s);
        }
    }

    /// Feed a 20 ms 16 kHz mic packet.
    /// When `assistant_speaking` is false, updates VAD/telemetry and maintains pre-roll without
    /// emitting barge-in signals.
    pub fn process_packet(
        &mut self,
        pcm: &[i16],
        ref_rms: f32,
        assistant_speaking: bool,
    ) -> (BargeInSignal, BargeInTelemetry) {
        self.push_preroll(pcm);
        let (mic_rms, _peak) = measure_pcm_levels(pcm);
        let vad_prob = self.run_vad(pcm);

        let (echo_ratio, noise_floor, vad_thresh) = match self.mode {
            BargeInMode::Headphones => (0.0f32, 0.012f32, 0.45f32),
            BargeInMode::Auto => (0.85f32, 0.018f32, 0.55f32),
            BargeInMode::Strict => (1.35f32, 0.025f32, 0.68f32),
            BargeInMode::PushToTalk => (f32::INFINITY, f32::INFINITY, 1.1f32),
        };

        let required_rms = if assistant_speaking {
            // Once already ducked, far-end playback is attenuated (~15%) so keep threshold snappy.
            let eff_ref = if self.soft_ducking {
                ref_rms * 0.35
            } else {
                ref_rms
            };
            (eff_ref * echo_ratio + noise_floor).min(0.65)
        } else {
            noise_floor
        };

        let speech_active = vad_prob >= vad_thresh && mic_rms >= required_rms;

        if !assistant_speaking || self.mode == BargeInMode::PushToTalk {
            self.consec_speech_frames = 0;
            self.consec_silence_frames = 0;
            self.soft_ducking = false;
            return (
                BargeInSignal::None,
                BargeInTelemetry {
                    mic_rms,
                    ref_rms,
                    vad_prob,
                    speech_active: vad_prob >= 0.45 && mic_rms >= 0.012,
                    soft_ducking: false,
                },
            );
        }

        let signal = if speech_active {
            self.consec_speech_frames += 1;
            self.consec_silence_frames = 0;

            if !self.soft_ducking && self.consec_speech_frames >= self.soft_duck_frames {
                self.soft_ducking = true;
                BargeInSignal::SoftDuck
            } else if self.soft_ducking && self.consec_speech_frames >= self.hard_interrupt_frames {
                let preroll_pcm = self.trigger_hard_interrupt();
                BargeInSignal::HardInterrupt { preroll_pcm }
            } else {
                BargeInSignal::None
            }
        } else {
            self.consec_silence_frames += 1;
            if self.soft_ducking {
                if self.consec_silence_frames >= self.false_alarm_silence_frames {
                    self.soft_ducking = false;
                    self.consec_speech_frames = 0;
                    BargeInSignal::FalseAlarmResume
                } else {
                    BargeInSignal::None
                }
            } else {
                self.consec_speech_frames = 0;
                BargeInSignal::None
            }
        };

        (
            signal,
            BargeInTelemetry {
                mic_rms,
                ref_rms,
                vad_prob,
                speech_active,
                soft_ducking: self.soft_ducking,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FixedVad(f32);
    impl VadClassifier for FixedVad {
        fn predict(&mut self, _frame: &[i16; EARSHOT_FRAME]) -> f32 {
            self.0
        }
    }

    fn const_pcm(amp: i16) -> Vec<i16> {
        vec![amp; 320]
    }

    #[test]
    fn echo_below_threshold_never_interrupts() {
        let mut det =
            BargeInDetector::with_vad(BargeInMode::Auto, 60, 140, Box::new(FixedVad(0.9)));
        // Playback reference is loud (0.20 RMS); mic hears attenuated echo (0.10 RMS < 0.20*0.85+0.018).
        let echo_pkt = const_pcm(3277); // ~0.10 RMS
        for _ in 0..20 {
            let (sig, _) = det.process_packet(&echo_pkt, 0.20, true);
            assert_eq!(sig, BargeInSignal::None);
        }
        assert!(!det.is_soft_ducking());
    }

    #[test]
    fn real_speech_triggers_soft_duck_then_hard_interrupt_with_preroll() {
        let mut det =
            BargeInDetector::with_vad(BargeInMode::Auto, 60, 140, Box::new(FixedVad(0.95)));
        // User speaks loudly (0.30 RMS) over moderate playback (0.12 RMS).
        let speech_pkt = const_pcm(9830); // ~0.30 RMS
        let mut saw_duck = false;
        let mut hard_preroll = None;
        for _ in 0..10 {
            let (sig, _) = det.process_packet(&speech_pkt, 0.12, true);
            match sig {
                BargeInSignal::SoftDuck => saw_duck = true,
                BargeInSignal::HardInterrupt { preroll_pcm } => {
                    hard_preroll = Some(preroll_pcm);
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_duck, "expected SoftDuck stage before HardInterrupt");
        let preroll = hard_preroll.expect("expected HardInterrupt");
        assert!(
            preroll.len() >= 320 * 7,
            "expected preserved pre-roll PCM, got {} samples",
            preroll.len()
        );
    }

    #[test]
    fn brief_transient_ducks_then_recovers_cleanly() {
        let mut det =
            BargeInDetector::with_vad(BargeInMode::Headphones, 60, 140, Box::new(FixedVad(0.9)));
        let loud = const_pcm(8000);
        let silent = const_pcm(0);

        let mut ducked = false;
        for _ in 0..3 {
            let (sig, _) = det.process_packet(&loud, 0.15, true);
            if sig == BargeInSignal::SoftDuck {
                ducked = true;
            }
        }
        assert!(ducked);

        let mut resumed = false;
        for _ in 0..10 {
            let (sig, _) = det.process_packet(&silent, 0.15, true);
            if sig == BargeInSignal::FalseAlarmResume {
                resumed = true;
                break;
            }
        }
        assert!(resumed, "expected FalseAlarmResume after brief transient");
        assert!(!det.is_soft_ducking());
    }

    #[test]
    fn push_to_talk_never_auto_interrupts() {
        let mut det =
            BargeInDetector::with_vad(BargeInMode::PushToTalk, 60, 140, Box::new(FixedVad(1.0)));
        let loud = const_pcm(20_000);
        for _ in 0..15 {
            let (sig, _) = det.process_packet(&loud, 0.0, true);
            assert_eq!(sig, BargeInSignal::None);
        }
    }
}
