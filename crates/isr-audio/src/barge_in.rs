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
use crate::second_speaker::{SecondSpeaker, SpeechScore, MIN_DBFS, MIN_POSTERIOR};

const EARSHOT_FRAME: usize = 256;
const PREROLL_MAX_SAMPLES: usize = 16_000 * 350 / 1000; // 350 ms @ 16 kHz
const OPEN_SPEAKER_PREROLL_SAMPLES: usize = 16_000 * 220 / 1000; // 220 ms clean tail on open speakers
const REF_RING_FRAMES: usize = 20; // 20 * 20 ms = 400 ms acoustic delay window
const PACKET_MS: u32 = 20;

/// Shared far-end playback RMS envelope updated by [`crate::AudioSink`] in 20 ms buckets and
/// read by [`BargeInDetector`] to distinguish speaker echo from genuine user speech.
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

    /// Lock-attempting push safe for real-time audio callbacks (never blocks CoreAudio).
    pub fn try_push_rms(&self, rms: f32) {
        if let Ok(mut q) = self.frames.try_lock() {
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

    /// Peak playback RMS within the recent acoustic echo window (last ~280 ms = 14 x 20 ms).
    pub fn recent_echo_rms(&self) -> f32 {
        let Ok(q) = self.frames.lock() else {
            return 0.0;
        };
        q.iter().rev().take(14).copied().fold(0.0f32, f32::max)
    }

    /// Live playback RMS over the last ~40 ms (2 x 20 ms) — drops quickly after SoftDuck.
    pub fn current_echo_rms(&self) -> f32 {
        let Ok(q) = self.frames.lock() else {
            return 0.0;
        };
        q.iter().rev().take(2).copied().fold(0.0f32, f32::max)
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
    pub eff_ref_rms: f32,
    pub required_rms: f32,
    /// Present only for a fresh 32 ms voice-processed score.
    pub voice_score: Option<SpeechScore>,
    pub vad_prob: f32,
    pub vad_thresh: f32,
    pub speech_active: bool,
    pub soft_ducking: bool,
    pub consec_speech_frames: u32,
    pub consec_silence_frames: u32,
    pub soft_duck_frames: u32,
    pub hard_interrupt_frames: u32,
    pub preroll_samples: usize,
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
    voice: Option<Box<SecondSpeaker>>,
    vad_buf: [i16; EARSHOT_FRAME],
    vad_len: usize,
    last_vad_prob: f32,
    soft_duck_frames: u32,
    hard_interrupt_frames: u32,
    false_alarm_silence_frames: u32,
    consec_speech_frames: u32,
    consec_silence_frames: u32,
    soft_ducking: bool,
    frames_in_soft_duck: u32,
    post_duck_speech_frames: u32,
    duck_entry_mic_rms: f32,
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
            voice: None,
            vad_buf: [0; EARSHOT_FRAME],
            vad_len: 0,
            last_vad_prob: 0.0,
            soft_duck_frames,
            hard_interrupt_frames,
            false_alarm_silence_frames: 8, // 160 ms silence recovers from false alarm without breaking on stop consonants
            consec_speech_frames: 0,
            consec_silence_frames: 0,
            soft_ducking: false,
            frames_in_soft_duck: 0,
            post_duck_speech_frames: 0,
            duck_entry_mic_rms: 0.0,
            preroll: VecDeque::with_capacity(PREROLL_MAX_SAMPLES + 512),
        }
    }

    /// Allocate the scorer once, outside both audio callbacks.
    pub fn enable_voice_processing(&mut self) {
        self.voice = Some(Box::default());
        self.reset_turn();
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

    /// True when SoftDuck has cleared the acoustic propagation settle window (i.e. speaker
    /// attenuation has physically reached the mic and any remaining voice is external).
    pub fn is_past_duck_settle(&self) -> bool {
        self.soft_ducking && self.frames_in_soft_duck > self.duck_settle_frames()
    }

    fn duck_settle_frames(&self) -> u32 {
        match self.mode {
            BargeInMode::Headphones => 0,
            BargeInMode::Auto => 8, // 160 ms real MacBook CoreAudio DAC+room+mic settle after -20 dB duck
            BargeInMode::Strict => 10, // 200 ms acoustic settle for loud rooms
            BargeInMode::PushToTalk => u32::MAX,
        }
    }

    fn post_duck_confirm_frames(&self) -> u32 {
        match self.mode {
            BargeInMode::Headphones => self
                .hard_interrupt_frames
                .saturating_sub(self.soft_duck_frames)
                .max(2),
            BargeInMode::Auto => 3, // 60 ms sustained external speech post-settle (~220 ms total)
            BargeInMode::Strict => 4, // 80 ms sustained external speech post-settle (~280 ms total)
            BargeInMode::PushToTalk => u32::MAX,
        }
    }

    pub fn reset_turn(&mut self) {
        if let Some(voice) = &mut self.voice {
            voice.reset();
        }
        self.consec_speech_frames = 0;
        self.consec_silence_frames = 0;
        self.soft_ducking = false;
        self.frames_in_soft_duck = 0;
        self.post_duck_speech_frames = 0;
        self.duck_entry_mic_rms = 0.0;
        self.preroll.clear();
    }

    /// Force an immediate hard interrupt (e.g. from confirmed non-echo ASR token during SoftDuck
    /// or user pressing `Space`), returning any buffered pre-roll PCM.
    pub fn trigger_hard_interrupt(&mut self) -> Vec<i16> {
        let mut pcm: Vec<i16> = self.preroll.drain(..).collect();
        // On open speakers, trim pre-roll to the clean recent onset tail so pre-duck TTS echo
        // is not replayed into JSR ASR.
        if self.voice.is_none()
            && matches!(self.mode, BargeInMode::Auto | BargeInMode::Strict)
            && pcm.len() > OPEN_SPEAKER_PREROLL_SAMPLES
        {
            let keep_from = pcm.len() - OPEN_SPEAKER_PREROLL_SAMPLES;
            pcm.drain(..keep_from);
        }
        self.consec_speech_frames = 0;
        self.consec_silence_frames = 0;
        self.soft_ducking = false;
        self.frames_in_soft_duck = 0;
        self.post_duck_speech_frames = 0;
        self.duck_entry_mic_rms = 0.0;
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

    /// Feed an Apple-processed microphone packet. The generation must be
    /// verified against live speech playback. No Earshot, second AEC or
    /// duck-and-wait probe is applied to this already cancelled signal.
    pub fn process_voice_packet(
        &mut self,
        pcm: &[i16],
        ref_rms: f32,
        generation: Option<u64>,
    ) -> (BargeInSignal, BargeInTelemetry) {
        let Some(voice) = self.voice.as_mut() else {
            return (BargeInSignal::None, BargeInTelemetry::default());
        };
        let armed = matches!(self.mode, BargeInMode::Auto | BargeInMode::Strict);
        let generation = generation.filter(|g| *g != 0 && armed);
        if voice.generation() != generation {
            self.preroll.clear();
        }
        let score = voice.observe(pcm, generation);
        if generation.is_some() && pcm.len() == crate::PACKET_SAMPLES {
            self.push_preroll(pcm);
        }
        let btel = BargeInTelemetry {
            mic_rms: measure_pcm_levels(pcm).0,
            ref_rms,
            required_rms: 10.0_f32.powf(MIN_DBFS / 20.0),
            voice_score: score,
            vad_prob: score.map_or(0.0, |s| s.posterior),
            vad_thresh: MIN_POSTERIOR,
            speech_active: score.is_some_and(|s| s.posterior >= MIN_POSTERIOR),
            consec_speech_frames: score.map_or(0, |s| s.consecutive_votes),
            hard_interrupt_frames: 2,
            preroll_samples: self.preroll.len(),
            ..Default::default()
        };
        let signal = if score.is_some_and(|s| s.confirms(self.mode)) {
            BargeInSignal::HardInterrupt {
                preroll_pcm: self.trigger_hard_interrupt(),
            }
        } else {
            BargeInSignal::None
        };
        (signal, btel)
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
        let (raw_rms, _) = measure_pcm_levels(pcm);
        self.process_packet_with_context(pcm, raw_rms, ref_rms, ref_rms, 0.0, assistant_speaking)
    }

    /// Echo-aware packet processing with Duck-and-Verify acoustic probing:
    /// - `raw_mic_rms`: raw microphone RMS before AEC (prevents AEC artifacts from creating phantom speech)
    /// - `ref_rms`: recent (~280 ms) peak far-end echo RMS (adjusted for converged AEC ERLE)
    /// - `live_ref_rms`: current (~40 ms) far-end RMS (drops immediately once speaker ducks to 10%)
    /// - `echo_gain_est`: online estimated room coupling (`mic_rms / far_rms`, or `0.0` if unknown)
    pub fn process_packet_with_context(
        &mut self,
        pcm: &[i16],
        raw_mic_rms: f32,
        ref_rms: f32,
        live_ref_rms: f32,
        echo_gain_est: f32,
        assistant_speaking: bool,
    ) -> (BargeInSignal, BargeInTelemetry) {
        self.push_preroll(pcm);
        let (clean_rms, _peak) = measure_pcm_levels(pcm);
        // Never trust an AEC residual that is louder than the actual microphone input.
        let mic_rms = if raw_mic_rms.is_finite() && raw_mic_rms >= 0.0 {
            clean_rms.min(raw_mic_rms)
        } else {
            clean_rms
        };
        let vad_prob = self.run_vad(pcm);

        let (base_echo_ratio, noise_floor, vad_thresh) = match self.mode {
            BargeInMode::Headphones => (0.0f32, 0.012f32, 0.45f32),
            BargeInMode::Auto => (1.05f32, 0.025f32, 0.65f32),
            BargeInMode::Strict => (1.50f32, 0.032f32, 0.74f32),
            BargeInMode::PushToTalk => (f32::INFINITY, f32::INFINITY, 1.1f32),
        };

        // Adapt echo floor upward when the user's Mac speaker volume creates >1x mic coupling.
        let echo_ratio = if matches!(self.mode, BargeInMode::Auto | BargeInMode::Strict)
            && echo_gain_est.is_finite()
            && echo_gain_est > 0.0
        {
            base_echo_ratio.max(echo_gain_est * 1.20).min(3.0)
        } else {
            base_echo_ratio
        };

        let settle_frames = self.duck_settle_frames();
        let in_post_settle = self.soft_ducking && self.frames_in_soft_duck >= settle_frames;
        let eff_ref = if assistant_speaking {
            // Do NOT prematurely slash the echo floor right when SoftDuck triggers: hold the
            // full acoustic-window `ref_rms` until speaker attenuation physically reaches the mic,
            // then switch to the live post-duck speaker RMS (`live_ref_rms`).
            if in_post_settle {
                live_ref_rms
            } else {
                ref_rms
            }
        } else {
            0.0
        };
        let required_rms = if assistant_speaking {
            (eff_ref * echo_ratio + noise_floor).min(0.65)
        } else {
            noise_floor
        };

        // Anti-Self-Echo Invariant: after SoftDuck drops the speaker by -20 dB (gain=0.10) and
        // the 160 ms CoreAudio + room settle window elapses, pure speaker echo collapses sharply
        // relative to `duck_entry_mic_rms`, whereas a real human speaker stays strong.
        let echo_collapsed = in_post_settle
            && matches!(self.mode, BargeInMode::Auto | BargeInMode::Strict)
            && self.duck_entry_mic_rms > 0.025
            && mic_rms < self.duck_entry_mic_rms * 0.42
            && mic_rms < 0.095;

        let speech_active = !echo_collapsed && vad_prob >= vad_thresh && mic_rms >= required_rms;

        if !assistant_speaking || self.mode == BargeInMode::PushToTalk {
            self.consec_speech_frames = 0;
            self.consec_silence_frames = 0;
            self.soft_ducking = false;
            self.frames_in_soft_duck = 0;
            self.post_duck_speech_frames = 0;
            self.duck_entry_mic_rms = 0.0;
            return (
                BargeInSignal::None,
                BargeInTelemetry {
                    voice_score: None,
                    mic_rms,
                    ref_rms,
                    eff_ref_rms: eff_ref,
                    required_rms: if self.mode == BargeInMode::PushToTalk {
                        f32::INFINITY
                    } else {
                        0.012
                    },
                    vad_prob,
                    vad_thresh: if self.mode == BargeInMode::PushToTalk {
                        vad_thresh
                    } else {
                        0.45
                    },
                    speech_active: vad_prob >= 0.45 && mic_rms >= 0.012,
                    soft_ducking: false,
                    consec_speech_frames: 0,
                    consec_silence_frames: 0,
                    soft_duck_frames: self.soft_duck_frames,
                    hard_interrupt_frames: self.hard_interrupt_frames,
                    preroll_samples: self.preroll.len(),
                },
            );
        }

        let preroll_before = self.preroll.len();
        let signal = if !self.soft_ducking {
            if speech_active {
                self.consec_speech_frames += 1;
                self.consec_silence_frames = 0;
                self.duck_entry_mic_rms = self.duck_entry_mic_rms.max(mic_rms);
                if self.consec_speech_frames >= self.soft_duck_frames {
                    self.soft_ducking = true;
                    self.frames_in_soft_duck = 0;
                    self.post_duck_speech_frames = 0;
                    BargeInSignal::SoftDuck
                } else {
                    BargeInSignal::None
                }
            } else {
                self.consec_speech_frames = 0;
                self.consec_silence_frames += 1;
                self.duck_entry_mic_rms = 0.0;
                BargeInSignal::None
            }
        } else {
            self.frames_in_soft_duck += 1;
            if self.frames_in_soft_duck <= settle_frames {
                // Acoustic propagation settle phase: wait for -20 dB duck to traverse DAC + room + mic.
                if speech_active {
                    self.consec_speech_frames += 1;
                    self.consec_silence_frames = 0;
                } else {
                    self.consec_silence_frames += 1;
                    if self.consec_silence_frames >= self.false_alarm_silence_frames {
                        self.soft_ducking = false;
                        self.consec_speech_frames = 0;
                        self.frames_in_soft_duck = 0;
                        self.post_duck_speech_frames = 0;
                        self.duck_entry_mic_rms = 0.0;
                        return (
                            BargeInSignal::FalseAlarmResume,
                            BargeInTelemetry {
                                voice_score: None,
                                mic_rms,
                                ref_rms,
                                eff_ref_rms: eff_ref,
                                required_rms,
                                vad_prob,
                                vad_thresh,
                                speech_active,
                                soft_ducking: false,
                                consec_speech_frames: 0,
                                consec_silence_frames: self.consec_silence_frames,
                                soft_duck_frames: self.soft_duck_frames,
                                hard_interrupt_frames: self.hard_interrupt_frames,
                                preroll_samples: preroll_before,
                            },
                        );
                    }
                }
                BargeInSignal::None
            } else if speech_active {
                // Post-settle verified external speaker speech!
                self.consec_speech_frames += 1;
                self.post_duck_speech_frames += 1;
                self.consec_silence_frames = 0;
                if self.post_duck_speech_frames >= self.post_duck_confirm_frames() {
                    let preroll_pcm = self.trigger_hard_interrupt();
                    BargeInSignal::HardInterrupt { preroll_pcm }
                } else {
                    BargeInSignal::None
                }
            } else {
                self.consec_silence_frames += 1;
                // Recover swiftly (60 ms) when speaker echo visibly collapsed after ducking.
                let recover_frames = if echo_collapsed {
                    3
                } else {
                    self.false_alarm_silence_frames
                };
                if self.consec_silence_frames >= recover_frames {
                    self.soft_ducking = false;
                    self.consec_speech_frames = 0;
                    self.frames_in_soft_duck = 0;
                    self.post_duck_speech_frames = 0;
                    self.duck_entry_mic_rms = 0.0;
                    BargeInSignal::FalseAlarmResume
                } else {
                    BargeInSignal::None
                }
            }
        };

        (
            signal,
            BargeInTelemetry {
                voice_score: None,
                mic_rms,
                ref_rms,
                eff_ref_rms: eff_ref,
                required_rms,
                vad_prob,
                vad_thresh,
                speech_active,
                soft_ducking: self.soft_ducking,
                consec_speech_frames: self.consec_speech_frames,
                consec_silence_frames: self.consec_silence_frames,
                soft_duck_frames: self.soft_duck_frames,
                hard_interrupt_frames: self.hard_interrupt_frames,
                preroll_samples: preroll_before,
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
        for _ in 0..20 {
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

    #[test]
    fn loud_unattenuated_speaker_echo_never_hard_interrupts_via_duck_probe() {
        // Simulate a MacBook speaker turned up very loud: mic hears 1.6x ref_rms (0.24 RMS vs 0.15 ref),
        // with a 100 ms (5-packet) acoustic delay between SoftDuck (gain 1.0 -> 0.10) and mic drop!
        let mut det =
            BargeInDetector::with_vad(BargeInMode::Auto, 60, 120, Box::new(FixedVad(0.95)));
        let loud_echo = const_pcm((0.24 * 32767.0) as i16);
        let ducked_echo = const_pcm((0.024 * 32767.0) as i16); // -20 dB after duck reaches mic

        let mut saw_duck = false;
        let mut saw_resume = false;
        let mut frames_since_duck: Option<usize> = None;

        for _ in 0..30 {
            let (mic_pkt, live_ref) = match frames_since_duck {
                None => (&loud_echo, 0.15f32),
                Some(k) if k < 7 => (&loud_echo, 0.015f32), // unducked echo still in flight (~140 ms)!
                Some(_) => (&ducked_echo, 0.015f32),        // -20 dB duck has reached mic!
            };
            let raw_rms = measure_pcm_levels(mic_pkt).0;
            let (sig, _) =
                det.process_packet_with_context(mic_pkt, raw_rms, 0.15, live_ref, 0.0, true);
            match sig {
                BargeInSignal::SoftDuck => {
                    saw_duck = true;
                    frames_since_duck = Some(0);
                }
                BargeInSignal::FalseAlarmResume => {
                    saw_resume = true;
                    frames_since_duck = None;
                }
                BargeInSignal::HardInterrupt { .. } => {
                    panic!("pure speaker echo MUST NEVER cause HardInterrupt!");
                }
                BargeInSignal::None => {
                    if let Some(k) = frames_since_duck.as_mut() {
                        *k += 1;
                    }
                }
            }
        }
        assert!(saw_duck, "expected initial SoftDuck probe on 1.6x echo");
        assert!(
            saw_resume,
            "expected FalseAlarmResume once -20 dB duck proved sound was self-echo"
        );
    }

    #[test]
    fn real_human_speaker_over_loud_echo_interrupts_cleanly_after_duck_probe() {
        let mut det =
            BargeInDetector::with_vad(BargeInMode::Auto, 60, 120, Box::new(FixedVad(0.95)));
        let human_plus_echo = const_pcm((0.26 * 32767.0) as i16);
        let human_after_duck = const_pcm((0.18 * 32767.0) as i16); // speaker dropped, human still talking!

        let mut saw_duck = false;
        let mut hard_at: Option<usize> = None;
        let mut frames_since_duck: Option<usize> = None;

        for step in 0..24 {
            let (mic_pkt, live_ref) = match frames_since_duck {
                None => (&human_plus_echo, 0.15f32),
                Some(k) if k < 7 => (&human_plus_echo, 0.015f32),
                Some(_) => (&human_after_duck, 0.015f32),
            };
            let raw_rms = measure_pcm_levels(mic_pkt).0;
            let (sig, _) =
                det.process_packet_with_context(mic_pkt, raw_rms, 0.15, live_ref, 1.2, true);
            match sig {
                BargeInSignal::SoftDuck => {
                    saw_duck = true;
                    frames_since_duck = Some(0);
                }
                BargeInSignal::HardInterrupt { preroll_pcm } => {
                    assert!(!preroll_pcm.is_empty());
                    hard_at = Some((step + 1) * 20);
                    break;
                }
                BargeInSignal::FalseAlarmResume => {
                    panic!("genuine human speaker should not false-alarm resume");
                }
                BargeInSignal::None => {
                    if let Some(k) = frames_since_duck.as_mut() {
                        *k += 1;
                    }
                }
            }
        }
        assert!(saw_duck);
        let ms = hard_at.expect("expected HardInterrupt for genuine human speaker");
        assert!(
            ms <= 320,
            "expected crisp human barge-in <= 320 ms, got {ms} ms"
        );
    }
}
