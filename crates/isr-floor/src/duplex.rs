//! Deterministic eligibility fence and reversible lean/yield/resume state
//! machine for full-duplex capture packets (N5 / U7).
//! The VAD and echo canceller supply independent speech evidence. Text alone grants no rights.

use isr_core::{PlayedWindow, TapePayload};
use serde::{Deserialize, Serialize};

/// Reversible -6 dB lean gain factor (`10^(-6/20)`).
pub const LEAN_GAIN_LINEAR: f32 = 0.501_187_2;
/// Hard ceiling on simultaneously armed while-speaking stop/interrupt keywords (N5).
pub const MAX_KWS_KEYWORDS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuplexAction {
    #[default]
    None,
    Lean,
    Yield,
    Resume,
}

impl DuplexAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lean => "lean",
            Self::Yield => "yield",
            Self::Resume => "resume",
        }
    }
}

/// Bounded while-speaking keyword spotter table (`<= 32` normalized keywords).
#[derive(Debug, Default, Clone)]
pub struct KeywordSpotter {
    keywords: Vec<String>,
}

impl KeywordSpotter {
    pub fn compile<S: AsRef<str>>(items: impl IntoIterator<Item = S>) -> Result<Self, String> {
        let mut keywords = Vec::new();
        for item in items {
            let norm = item
                .as_ref()
                .trim()
                .trim_end_matches(['.', '!', '?'])
                .to_ascii_lowercase();
            if norm.is_empty() {
                continue;
            }
            if !keywords.contains(&norm) {
                keywords.push(norm);
            }
            if keywords.len() > MAX_KWS_KEYWORDS {
                return Err(format!(
                    "keyword spotter exceeds {MAX_KWS_KEYWORDS}-keyword cap"
                ));
            }
        }
        Ok(Self { keywords })
    }

    pub fn len(&self) -> usize {
        self.keywords.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keywords.is_empty()
    }

    /// Match an independent, non-echo spoken fragment against the armed keyword list.
    pub fn spot(&self, text: &str, played: Option<&PlayedWindow>, wake_word: &str) -> Option<&str> {
        let norm = text
            .trim()
            .trim_end_matches(['.', '!', '?'])
            .to_ascii_lowercase();
        if norm.is_empty() {
            return None;
        }
        if played.is_some_and(|w| w.is_echo(&norm, wake_word)) {
            return None;
        }
        self.keywords
            .iter()
            .find(|k| *k == &norm)
            .map(String::as_str)
    }
}

/// Input clock is 16 kHz. Use one observation per 20 ms capture packet.
#[derive(Clone, Copy, Debug, Default)]
pub struct DuplexFrame {
    pub sample: u64,
    pub rendering: bool,
    pub tail: bool,
    pub reference_ok: bool,
    /// Near speech supported independently of the playback reference.
    pub independent: bool,
    pub directed: bool,
    pub backchannel: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DuplexVerdict {
    pub duck: bool,
    pub can_interrupt: bool,
    pub can_recognize: bool,
    /// Necessary acoustic condition only. Finality, session identity,
    /// operation grants and current preview checks remain separate.
    pub can_commit: bool,
}

#[derive(Default)]
pub struct DuplexGate {
    latest: Option<u64>,
    recent: u8,
    last: DuplexVerdict,
    leaning: bool,
    dynamic_tail_frames: u8,
}

impl DuplexGate {
    pub fn last(&self) -> DuplexVerdict {
        self.last
    }

    pub fn is_leaning(&self) -> bool {
        self.leaning
    }

    pub fn target_gain(&self) -> f32 {
        if self.leaning {
            LEAN_GAIN_LINEAR
        } else {
            1.0
        }
    }

    /// Evaluate the reversible `-6 dB` lean -> yield -> resume policy (U7.9 / D4).
    /// Other voices (`owner_verified == Some(false)`) may trigger ONLY a reversible
    /// `Lean` and can never `Yield` or commit writes. Push-to-talk bypasses echo gating
    /// only when explicitly held (`ptt_active == true`).
    pub fn evaluate_policy(
        &mut self,
        f: DuplexFrame,
        owner_verified: Option<bool>,
        ptt_active: bool,
    ) -> (DuplexVerdict, DuplexAction, TapePayload) {
        if f.rendering {
            // Track dynamic acoustic tail (~160 ms = 8 x 20 ms hops after playback stops).
            self.dynamic_tail_frames = 8;
        } else if self.dynamic_tail_frames > 0 {
            self.dynamic_tail_frames -= 1;
        }
        let mut effective = f;
        if !effective.rendering && self.dynamic_tail_frames > 0 {
            effective.tail = true;
        }
        let mut verdict = self.observe(effective);
        let is_other_voice = owner_verified == Some(false);
        if is_other_voice {
            // D4: other voices may cause reversible lean only — never interrupt or commit.
            verdict.can_interrupt = false;
            verdict.can_commit = false;
        }
        if ptt_active && !is_other_voice {
            verdict.can_recognize = true;
            verdict.can_interrupt = f.rendering;
        }

        let action = if verdict.can_interrupt {
            self.leaning = false;
            DuplexAction::Yield
        } else if verdict.duck || (f.rendering && f.independent && !f.backchannel) {
            self.leaning = true;
            DuplexAction::Lean
        } else if self.leaning && (!f.independent || f.backchannel || !f.rendering) {
            self.leaning = false;
            DuplexAction::Resume
        } else {
            DuplexAction::None
        };

        let class = if !f.independent && (f.rendering || effective.tail) {
            "echo"
        } else if f.backchannel {
            "backchannel"
        } else if is_other_voice && f.independent {
            "other_voice"
        } else if verdict.can_interrupt || verdict.can_commit {
            "owner_near"
        } else {
            "silence"
        };

        let payload = TapePayload::NearEndDecision {
            mic_sample: f.sample,
            p_near: if f.independent { 0.95 } else { 0.05 },
            p_owner: owner_verified.map(|v| if v { 0.95 } else { 0.05 }),
            p_backchannel: if f.backchannel { 0.95 } else { 0.05 },
            class: class.into(),
            action: action.as_str().into(),
            detector: if ptt_active {
                "ptt_fallback".into()
            } else {
                "deterministic_gate_v2".into()
            },
        };
        (verdict, action, payload)
    }

    pub fn observe(&mut self, f: DuplexFrame) -> DuplexVerdict {
        let mut gap = false;
        if let Some(previous) = self.latest {
            if f.sample <= previous {
                self.recent = 0;
                self.last = DuplexVerdict::default();
                return self.last;
            }
            gap = f.sample - previous != 320;
        }
        self.latest = Some(f.sample);
        let playback = f.rendering || f.tail;
        let uncertain = gap || (playback && !f.reference_ok);
        let near = f.independent && !f.backchannel;
        self.recent = if uncertain || f.backchannel {
            0
        } else {
            ((self.recent << 1) | u8::from(near)) & 7
        };
        let take = !uncertain && near && f.directed && self.recent.count_ones() >= 2;
        self.last = DuplexVerdict {
            duck: f.rendering && near && (uncertain || self.recent.count_ones() >= 2),
            can_interrupt: playback && take,
            can_recognize: !uncertain && (!playback || take),
            // Never let a short playback overlap grant an edit or command.
            can_commit: !playback && take,
        };
        self.last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_words_are_never_commands_even_with_a_lost_reference() {
        let mut gate = DuplexGate::default();
        for (i, _) in ["save", "stop", "edit mission", "next"].iter().enumerate() {
            let f = DuplexFrame {
                sample: i as u64 * 320,
                rendering: true,
                directed: true,
                reference_ok: i < 2,
                independent: i >= 2,
                ..Default::default()
            };
            let decision = gate.observe(f);
            assert!(!decision.can_commit && !decision.can_recognize && !decision.can_interrupt);
            assert_eq!(decision.duck, i >= 2);
        }
    }

    #[test]
    fn repeated_word_requires_independent_evidence_and_never_grants_an_edit() {
        let mut gate = DuplexGate::default();
        let mut f = DuplexFrame {
            rendering: true,
            reference_ok: true,
            independent: true,
            directed: true,
            ..Default::default()
        };
        assert!(!gate.observe(f).can_interrupt);
        f.sample += 320;
        let second = gate.observe(f);
        assert!(second.can_interrupt && second.can_recognize);
        assert!(!second.can_commit);
        f.sample += 320;
        f.backchannel = true;
        assert_eq!(gate.observe(f), DuplexVerdict::default());
        f.sample += 320;
        f.backchannel = false;
        f.rendering = false;
        f.tail = true;
        assert!(!gate.observe(f).can_commit);
    }

    #[test]
    fn reordered_packets_and_capture_gaps_invalidate_eligibility() {
        let mut gate = DuplexGate::default();
        let mut f = DuplexFrame {
            independent: true,
            directed: true,
            ..Default::default()
        };
        assert!(!gate.observe(f).can_commit);
        f.sample = 320;
        assert!(gate.observe(f).can_commit);
        assert_eq!(gate.observe(f), DuplexVerdict::default());
        f.sample = 3200;
        assert_eq!(gate.observe(f), DuplexVerdict::default());
        f.sample = 3520;
        assert!(!gate.observe(f).can_commit);
    }

    #[test]
    fn other_voices_only_lean_and_never_yield_or_commit_and_kws_caps_at_32() {
        let mut gate = DuplexGate::default();
        let f1 = DuplexFrame {
            sample: 0,
            rendering: true,
            reference_ok: true,
            independent: true,
            directed: true,
            ..Default::default()
        };
        let (v1, a1, _) = gate.evaluate_policy(f1, Some(false), false);
        assert_eq!(a1, DuplexAction::Lean);
        assert!(!v1.can_interrupt && !v1.can_commit);
        assert!((gate.target_gain() - LEAN_GAIN_LINEAR).abs() < 1e-4);

        let f2 = DuplexFrame { sample: 320, ..f1 };
        let (v2, a2, _) = gate.evaluate_policy(f2, Some(false), false);
        assert_eq!(a2, DuplexAction::Lean);
        assert!(!v2.can_interrupt && !v2.can_commit);

        // Resume when speech drops
        let f3 = DuplexFrame {
            sample: 640,
            rendering: true,
            reference_ok: true,
            independent: false,
            directed: false,
            ..Default::default()
        };
        let (_, a3, _) = gate.evaluate_policy(f3, Some(false), false);
        assert_eq!(a3, DuplexAction::Resume);
        assert!((gate.target_gain() - 1.0).abs() < 1e-6);

        // Bounded 32-keyword cap enforced
        let too_many: Vec<String> = (0..33).map(|i| format!("kw{i}")).collect();
        assert!(KeywordSpotter::compile(&too_many).is_err());
        let ok = KeywordSpotter::compile(["stop", "quiet"]).unwrap();
        assert_eq!(ok.spot("stop", None, "jarvis"), Some("stop"));
    }
}
