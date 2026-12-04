//! Zero-compute low-power acoustic sleep gate wrapping `ultra-gate::Sentinel0`
//! (pure-integer 10 ms wake detector from `neverhuman/jsr`) + 600 ms pre-roll journal.
//!
//! When the room is quiet for `sleep_after_ms` (default 2.0 s), JSR Conformer ASR is paused
//! completely (0% neural compute). The moment speech begins, `Sentinel0` wakes in <1 ms and
//! replays the buffered 600 ms pre-roll so the opening syllable is never clipped.

use std::collections::VecDeque;

use ultra_gate::{GateConfig, Sentinel0, HOP};

use crate::SAMPLE_RATE;

const PREROLL_SAMPLES: usize = (SAMPLE_RATE as usize) * 600 / 1000; // 600 ms @ 16 kHz = 9,600 samples

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SleepState {
    Dormant,
    Active,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SleepEvent {
    /// Staying dormant — caller MUST skip JSR ASR compute for this packet!
    StayDormant,
    /// Just woke from dormant — caller MUST feed `preroll_pcm` into JSR ASR immediately!
    Wake { preroll_pcm: Vec<i16> },
    /// Staying active — caller feeds current packet into JSR ASR normally.
    StayActive,
    /// Transitioned back into low-power dormant sleep — caller can reset idle ASR state.
    EnterSleep,
}

pub struct SleepGate {
    enabled: bool,
    sentinel: Sentinel0,
    hop_buf: [i16; HOP],
    hop_len: usize,
    journal: VecDeque<i16>,
    state: SleepState,
    quiet_limit_samples: u64,
    quiet_samples: u64,
    dormant_samples: u64,
    total_samples: u64,
    wake_count: u64,
}

impl SleepGate {
    pub fn new(enabled: bool, sleep_after_ms: u32) -> Self {
        let quiet_limit_samples =
            (u64::from(sleep_after_ms.max(400)) * u64::from(SAMPLE_RATE)) / 1000;
        Self {
            enabled,
            sentinel: Sentinel0::new(GateConfig::default()),
            hop_buf: [0; HOP],
            hop_len: 0,
            journal: VecDeque::with_capacity(PREROLL_SAMPLES + 512),
            state: if enabled {
                SleepState::Dormant
            } else {
                SleepState::Active
            },
            quiet_limit_samples,
            quiet_samples: 0,
            dormant_samples: 0,
            total_samples: 0,
            wake_count: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.state = SleepState::Active;
            self.quiet_samples = 0;
        }
    }

    pub fn state(&self) -> SleepState {
        self.state
    }

    pub fn wake_count(&self) -> u64 {
        self.wake_count
    }

    /// Percentage of total observed audio time spent in 0%-ASR-compute `Dormant` sleep.
    pub fn sleep_duty_pct(&self) -> f32 {
        if self.total_samples == 0 {
            return 0.0;
        }
        (self.dormant_samples as f64 / self.total_samples as f64 * 100.0) as f32
    }

    /// Force active state (e.g. right after an interruption or typed prompt).
    pub fn force_wake(&mut self) {
        self.state = SleepState::Active;
        self.quiet_samples = 0;
    }

    /// Process a 16 kHz PCM16 mic packet.
    /// Pass `hold_awake = true` whenever the assistant is thinking/speaking or ASR has an open partial.
    pub fn process_packet(&mut self, pcm: &[i16], hold_awake: bool) -> SleepEvent {
        let n = pcm.len() as u64;
        self.total_samples += n;

        // Always update 600 ms rolling pre-roll journal.
        for &s in pcm {
            if self.journal.len() >= PREROLL_SAMPLES {
                self.journal.pop_front();
            }
            self.journal.push_back(s);
        }

        // Feed pure-integer Sentinel-0 in exact 160-sample (10 ms) hops.
        let mut hot = false;
        for &s in pcm {
            self.hop_buf[self.hop_len] = s;
            self.hop_len += 1;
            if self.hop_len == HOP {
                if self.sentinel.push_hop(&self.hop_buf).hot {
                    hot = true;
                }
                self.hop_len = 0;
            }
        }

        if !self.enabled {
            self.state = SleepState::Active;
            return SleepEvent::StayActive;
        }

        if hold_awake {
            self.quiet_samples = 0;
            if self.state == SleepState::Dormant {
                self.state = SleepState::Active;
                self.wake_count += 1;
                let preroll_pcm: Vec<i16> = self.journal.iter().copied().collect();
                return SleepEvent::Wake { preroll_pcm };
            }
            return SleepEvent::StayActive;
        }

        match self.state {
            SleepState::Dormant => {
                if hot {
                    self.state = SleepState::Active;
                    self.quiet_samples = 0;
                    self.wake_count += 1;
                    let preroll_pcm: Vec<i16> = self.journal.iter().copied().collect();
                    SleepEvent::Wake { preroll_pcm }
                } else {
                    self.dormant_samples += n;
                    SleepEvent::StayDormant
                }
            }
            SleepState::Active => {
                if hot {
                    self.quiet_samples = 0;
                    SleepEvent::StayActive
                } else {
                    self.quiet_samples += n;
                    if self.quiet_samples >= self.quiet_limit_samples {
                        self.state = SleepState::Dormant;
                        self.quiet_samples = 0;
                        SleepEvent::EnterSleep
                    } else {
                        SleepEvent::StayActive
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speech_burst(len: usize) -> Vec<i16> {
        (0..len)
            .map(|i| {
                let t = i as f32 / 16000.0;
                ((2.0 * std::f32::consts::PI * 320.0 * t).sin() * 14000.0) as i16
            })
            .collect()
    }

    #[test]
    fn silence_stays_dormant_then_speech_wakes_with_preroll() {
        let mut gate = SleepGate::new(true, 1000);
        let silence = vec![0i16; 320];

        // 2 seconds of silence stays completely dormant (100% sleep duty)
        for _ in 0..100 {
            assert_eq!(
                gate.process_packet(&silence, false),
                SleepEvent::StayDormant
            );
        }
        assert!(gate.sleep_duty_pct() > 99.0);
        assert_eq!(gate.wake_count(), 0);

        // Sudden speech burst wakes immediately with full 600 ms pre-roll journal
        let burst = speech_burst(320);
        let mut woke_preroll = None;
        for _ in 0..5 {
            if let SleepEvent::Wake { preroll_pcm } = gate.process_packet(&burst, false) {
                woke_preroll = Some(preroll_pcm);
                break;
            }
        }
        let preroll = woke_preroll.expect("expected Sentinel0 wake on speech burst");
        assert_eq!(preroll.len(), PREROLL_SAMPLES);
        assert_eq!(gate.wake_count(), 1);

        // 1.2 s of silence returns cleanly to Dormant
        let mut slept = false;
        for _ in 0..60 {
            if gate.process_packet(&silence, false) == SleepEvent::EnterSleep {
                slept = true;
                break;
            }
        }
        assert!(slept, "expected transition back to Dormant sleep");
        assert_eq!(gate.state(), SleepState::Dormant);
    }

    #[test]
    fn disabled_gate_stays_always_active() {
        let mut gate = SleepGate::new(false, 500);
        let silence = vec![0i16; 320];
        for _ in 0..50 {
            assert_eq!(gate.process_packet(&silence, false), SleepEvent::StayActive);
        }
        assert_eq!(gate.sleep_duty_pct(), 0.0);
    }
}
