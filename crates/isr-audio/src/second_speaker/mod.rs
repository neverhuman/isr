//! Local inference for already echo-cancelled, mono 16 kHz audio.
//! One fresh decision per 512 samples. The 20 ms caller must not reuse an
//! earlier score to fill a packet without a completed frame.
mod model;
mod silero;

use crate::PACKET_SAMPLES;
use isr_core::BargeInMode;

/// Shipped alongside the embedded Silero VAD weights.
pub const SILERO_LICENSE: &str = include_str!("silero/LICENSE");

pub const MIN_POSTERIOR: f32 = 0.85;
pub const MIN_DBFS: f32 = -46.0;
const MIN_LOGIT: f32 = 3.380_468_4;
const FRAME: usize = 512;

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct SpeechScore {
    pub posterior: f32,
    pub db50: f32,
    pub logit: f32,
    pub consecutive_votes: u32,
}

impl SpeechScore {
    /// Apply the 50 ms energy floor only to the newest frame in the streak.
    pub fn reference(self) -> bool {
        self.consecutive_votes >= 2 && self.db50 >= MIN_DBFS
    }

    pub fn learned(self) -> bool {
        self.logit >= MIN_LOGIT
    }

    /// The learned classifier may veto a stop. It cannot initiate one alone.
    pub fn confirms(self, mode: BargeInMode) -> bool {
        match mode {
            BargeInMode::Auto => self.reference(),
            BargeInMode::Strict => self.reference() && self.learned(),
            _ => false,
        }
    }
}

pub struct SecondSpeaker {
    vad: silero::Silero,
    model: model::Model,
    frame: [f32; FRAME],
    filled: usize,
    votes: u32,
    generation: Option<u64>,
}

impl Default for SecondSpeaker {
    fn default() -> Self {
        Self {
            vad: silero::Silero::new(),
            model: model::Model::new(),
            frame: [0.0; FRAME],
            filled: 0,
            votes: 0,
            generation: None,
        }
    }
}

impl SecondSpeaker {
    pub(crate) fn generation(&self) -> Option<u64> {
        self.generation
    }

    pub fn reset(&mut self) {
        self.generation = None;
        self.filled = 0;
        self.votes = 0;
        self.vad.reset();
        self.model.reset();
    }

    /// Call with None during idle, mute, gaps, chimes or a lost render reference.
    /// Keep all recurrent state, including partial audio, local to one render.
    pub fn observe(&mut self, pcm: &[i16], generation: Option<u64>) -> Option<SpeechScore> {
        if pcm.len() != PACKET_SAMPLES {
            self.reset();
            return None;
        }
        let generation = generation.filter(|g| *g != 0);
        if self.generation != generation {
            self.reset();
            self.generation = generation;
        }
        generation?;
        let mut fresh = None;
        for &sample in pcm {
            self.frame[self.filled] = f32::from(sample) / 32768.0;
            self.filled += 1;
            if self.filled == FRAME {
                self.filled = 0;
                let posterior = self.vad.score(&self.frame);
                let logit = self.model.score(&self.frame, posterior);
                let db50 = self.model.db50();
                if !(0.0..=1.0).contains(&posterior) || !logit.is_finite() || !db50.is_finite() {
                    self.reset();
                    return None;
                }
                self.votes = if posterior >= MIN_POSTERIOR {
                    self.votes.saturating_add(1)
                } else {
                    0
                };
                fresh = Some(SpeechScore {
                    posterior,
                    db50,
                    logit,
                    consecutive_votes: self.votes,
                });
            }
        }
        fresh
    }
}

#[cfg(test)]
mod tests;
