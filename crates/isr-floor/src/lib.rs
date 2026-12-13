//! Full-duplex conversational floor controller (`isr-floor`):
//! - Two-track state machine (user track × agent track)
//! - F1 End-of-Turn scorer (`p_done` -> dynamic hangover `160..900 ms`)
//! - F2 Speculative generation trigger
//! - F3 Merge window (`<= 300 ms` resumption merges instead of logging false barge-in, fixes D3)
//! - F4 Continuous overlap classification (`echo | backchannel | floor_take | side_speech`)
//! - Initiative Gate (§10.4) governing proactive speech vs waiting vs earcon vs queue vs drop.

use isr_core::{has_floor_take_cue, is_echo_overlap, PlayedWindow};
mod duplex;
pub use duplex::{
    DuplexAction, DuplexFrame, DuplexGate, DuplexVerdict, KeywordSpotter, LEAN_GAIN_LINEAR,
    MAX_KWS_KEYWORDS,
};

use isr_core::{AttentionLevel, InitiativeDisposition, OverlapClass, TurnState};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserTrack {
    Silent,
    Speaking,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentTrack {
    Idle,
    Planning,
    Preamble,
    Acting,
    Speaking,
    Yielding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloorState {
    pub user: UserTrack,
    pub agent: AgentTrack,
    pub muted: bool,
    pub dormant: bool,
}

impl Default for FloorState {
    fn default() -> Self {
        Self {
            user: UserTrack::Silent,
            agent: AgentTrack::Idle,
            muted: false,
            dormant: false,
        }
    }
}

impl FloorState {
    /// Derive the legacy single-badge `TurnState` for TUI presentation.
    pub fn badge_state(self) -> TurnState {
        if self.muted {
            return TurnState::Muted;
        }
        match self.agent {
            AgentTrack::Yielding => TurnState::Interrupted,
            AgentTrack::Speaking | AgentTrack::Preamble => TurnState::Speaking,
            AgentTrack::Planning | AgentTrack::Acting => TurnState::Thinking,
            AgentTrack::Idle => match self.user {
                UserTrack::Speaking | UserTrack::Paused => TurnState::Listening,
                UserTrack::Silent if self.dormant => TurnState::Dormant,
                UserTrack::Silent => TurnState::Idle,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EotEvaluation {
    pub p_done: f32,
    pub hangover_ms: u32,
    pub scorer_version: &'static str,
    pub reason: &'static str,
}

/// F1 End-of-turn scorer (v0 rules): maps partial text to `p_done` and dynamic hangover
/// `lerp(hangover_max_ms, hangover_min_ms, p_done)`.
pub fn score_end_of_turn(
    partial_text: &str,
    hangover_min_ms: u32,
    hangover_max_ms: u32,
) -> EotEvaluation {
    let trimmed = partial_text.trim();
    if trimmed.is_empty() {
        return EotEvaluation {
            p_done: 0.5,
            hangover_ms: (hangover_min_ms + hangover_max_ms) / 2,
            scorer_version: "rules-v0",
            reason: "empty_partial",
        };
    }

    let last_word = trimmed
        .split_whitespace()
        .last()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_ascii_lowercase();

    const CONTINUATION_WORDS: &[&str] = &[
        "and", "or", "but", "so", "because", "if", "when", "while", "with", "for", "to", "of",
        "in", "on", "at", "the", "a", "an", "that", "which", "um", "uh", "like", "well",
    ];

    let (p_done, reason) = if CONTINUATION_WORDS.contains(&last_word.as_str()) {
        (0.15_f32, "trailing_continuation_word")
    } else if trimmed.ends_with('?') || trimmed.ends_with('!') || trimmed.ends_with('.') {
        (0.92_f32, "terminal_punctuation")
    } else if trimmed.split_whitespace().count() >= 4 && starts_with_question_or_imperative(trimmed)
    {
        (0.84_f32, "complete_question_or_command")
    } else {
        (0.62_f32, "neutral_phrase")
    };

    let min_f = hangover_min_ms as f32;
    let max_f = hangover_max_ms.max(hangover_min_ms) as f32;
    let hangover = (max_f + (min_f - max_f) * p_done).round() as u32;
    EotEvaluation {
        p_done,
        hangover_ms: hangover.clamp(160, 1500),
        scorer_version: "rules-v0",
        reason,
    }
}

fn starts_with_question_or_imperative(text: &str) -> bool {
    let first = text
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase();
    matches!(
        first.as_str(),
        "what"
            | "how"
            | "why"
            | "when"
            | "where"
            | "who"
            | "is"
            | "are"
            | "can"
            | "could"
            | "did"
            | "does"
            | "check"
            | "show"
            | "tell"
            | "set"
            | "stop"
            | "run"
    )
}

/// F2 Speculative generation gate: start local reflex LLM during hangover once `p_done` and
/// trailing silence pass threshold.
pub fn should_speculate(p_done: f32, silence_ms: u32) -> bool {
    p_done >= 0.78 && silence_ms >= 120
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumptionAction {
    /// User resumed before first audio or within `merge_window_ms`: cancel & merge into one turn (`D3`).
    MergeContinuation,
    /// Genuine interruption after assistant audio was established.
    HardInterrupt,
}

/// F3 Merge window classifier (fixes D3).
pub fn classify_resumption(
    audio_started: bool,
    ms_since_first_audio: u64,
    merge_window_ms: u32,
) -> ResumptionAction {
    if !audio_started || ms_since_first_audio <= u64::from(merge_window_ms) {
        ResumptionAction::MergeContinuation
    } else {
        ResumptionAction::HardInterrupt
    }
}

/// F4 Overlap classifier during assistant speech: distinguishes echo, natural backchannels
/// ("mm-hm", "okay" -> keep talking!), genuine floor-takes ("wait", "stop", >= 3 novel words),
/// and unaddressed side-speech.
pub fn classify_overlap(
    heard_text: &str,
    active_spoken_window: &str,
    duration_ms: u32,
    addressed_window_open: bool,
    persona_name: &str,
) -> OverlapClass {
    if has_floor_take_cue(heard_text, persona_name) {
        return OverlapClass::FloorTake;
    }
    if is_echo_overlap(heard_text, active_spoken_window) {
        return OverlapClass::Echo;
    }
    classify_novel(heard_text, duration_ms, addressed_window_open)
}

/// Use only completed playback for echo decisions. A floor-take cue can be
/// vetoed only by that same cue in the aligned, narrow playback interval.
pub fn classify_played_overlap(
    heard_text: &str,
    window: &PlayedWindow,
    duration_ms: u32,
    addressed_window_open: bool,
    persona_name: &str,
) -> OverlapClass {
    if window.is_echo(heard_text, persona_name) {
        return OverlapClass::Echo;
    }
    if has_floor_take_cue(heard_text, persona_name) {
        return OverlapClass::FloorTake;
    }
    classify_novel(heard_text, duration_ms, addressed_window_open)
}

fn classify_novel(heard_text: &str, duration_ms: u32, addressed_window_open: bool) -> OverlapClass {
    let trimmed = heard_text.trim();
    if trimmed.is_empty() {
        return OverlapClass::Echo;
    }

    let normalized_words: Vec<String> = trimmed
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'')
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();

    if normalized_words.is_empty() {
        return OverlapClass::Echo;
    }

    const BACKCHANNEL_LEXICON: &[&str] = &[
        "yeah", "yep", "yes", "mm", "mm-hm", "mmhm", "mhm", "uh-huh", "uhhuh", "right", "okay",
        "ok", "sure", "got", "it", "cool", "nice", "aha", "hmm",
    ];
    if normalized_words.len() <= 2
        && duration_ms < 700
        && normalized_words
            .iter()
            .all(|w| BACKCHANNEL_LEXICON.contains(&w.as_str()))
    {
        return OverlapClass::Backchannel;
    }

    if !addressed_window_open {
        return OverlapClass::SideSpeech;
    }

    if normalized_words.len() >= 3 {
        OverlapClass::FloorTake
    } else {
        OverlapClass::SideSpeech
    }
}

#[derive(Debug, Clone, Copy)]
pub struct InitiativeInput {
    pub level: AttentionLevel,
    pub floor: FloorState,
    pub dnd: bool,
    pub hourly_used: u32,
    pub hourly_budget: u32,
    pub allow_page: bool,
    pub is_duplicate: bool,
    pub is_stale: bool,
}

/// Initiative Gate (§10.4): decides whether ISR may speak first, wait for a gap, play an earcon,
/// queue for the next turn, or drop.
pub fn evaluate_initiative(input: InitiativeInput) -> (InitiativeDisposition, &'static str) {
    if input.is_stale || input.is_duplicate {
        return (InitiativeDisposition::Drop, "stale_or_duplicate");
    }
    if input.level == AttentionLevel::Page && !input.allow_page {
        return (InitiativeDisposition::QueueForNextTurn, "page_not_allowed");
    }
    if input.dnd && input.level != AttentionLevel::Page {
        return (InitiativeDisposition::QueueForNextTurn, "dnd_active");
    }
    if input.hourly_used >= input.hourly_budget && input.level != AttentionLevel::Page {
        return (
            InitiativeDisposition::QueueForNextTurn,
            "hourly_budget_exhausted",
        );
    }

    let busy = input.floor.user != UserTrack::Silent || input.floor.agent != AgentTrack::Idle;
    match input.level {
        AttentionLevel::Page => {
            if input.floor.user == UserTrack::Speaking {
                (InitiativeDisposition::WaitForGap, "page_wait_user_gap")
            } else {
                (InitiativeDisposition::SpeakNow, "page_immediate")
            }
        }
        AttentionLevel::Warn => {
            if busy {
                (InitiativeDisposition::EarconOnly, "warn_busy_earcon")
            } else {
                (InitiativeDisposition::SpeakNow, "warn_idle_speak")
            }
        }
        AttentionLevel::Info => {
            if busy {
                (InitiativeDisposition::QueueForNextTurn, "info_queued")
            } else {
                (
                    InitiativeDisposition::QueueForNextTurn,
                    "info_non_intrusive",
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f1_eot_scorer_extends_hangover_on_trailing_conjunction() {
        let mid = score_end_of_turn("check the build and", 160, 900);
        let done = score_end_of_turn("How is the run on xbabe2?", 160, 900);
        assert!(mid.hangover_ms > 700, "mid hangover {}", mid.hangover_ms);
        assert!(done.hangover_ms < 300, "done hangover {}", done.hangover_ms);
        assert!(should_speculate(done.p_done, 140));
        assert!(!should_speculate(mid.p_done, 140));
    }

    #[test]
    fn f3_merge_window_prevents_false_interruption_during_thinking() {
        assert_eq!(
            classify_resumption(false, 0, 300),
            ResumptionAction::MergeContinuation
        );
        assert_eq!(
            classify_resumption(true, 180, 300),
            ResumptionAction::MergeContinuation
        );
        assert_eq!(
            classify_resumption(true, 950, 300),
            ResumptionAction::HardInterrupt
        );
    }

    #[test]
    fn only_recent_aligned_cues_can_veto_floor_takes() {
        let transcript = "stop the deploy";
        assert_eq!(
            classify_overlap(transcript, transcript, 300, true, "jarvis"),
            OverlapClass::FloorTake
        );
        let window = PlayedWindow::from_spans(
            4000,
            [
                ("stop", 0, 2000),
                ("the", 2000, 3000),
                ("deploy", 3000, 4000),
            ],
        );
        assert_eq!(
            classify_played_overlap(transcript, &window, 300, true, "jarvis"),
            OverlapClass::Echo
        );
        assert_eq!(
            classify_played_overlap(transcript, &window.advanced(8000), 300, true, "jarvis"),
            OverlapClass::FloorTake
        );
        assert_eq!(
            classify_played_overlap("stop, cancel", &window, 300, true, "jarvis"),
            OverlapClass::FloorTake
        );
        assert_eq!(
            classify_played_overlap("Jarvis!", &window, 300, true, "jarvis"),
            OverlapClass::FloorTake
        );
    }

    #[test]
    fn f4_overlap_preserves_backchannels_and_stops_on_floor_take() {
        assert_eq!(
            classify_overlap("mm-hm", "The build finished on main", 280, true, "jarvis"),
            OverlapClass::Backchannel
        );
        assert_eq!(
            classify_overlap(
                "wait stop",
                "The build finished on main",
                400,
                true,
                "jarvis"
            ),
            OverlapClass::FloorTake
        );
        assert_eq!(
            classify_overlap(
                "just tell me the count",
                "The build finished on main",
                650,
                true,
                "jarvis"
            ),
            OverlapClass::FloorTake
        );
        assert_eq!(
            classify_overlap(
                "finished on main",
                "The build finished on main",
                500,
                true,
                "jarvis"
            ),
            OverlapClass::Echo
        );
    }

    #[test]
    fn initiative_gate_respects_dnd_and_page_authority() {
        let base = InitiativeInput {
            level: AttentionLevel::Warn,
            floor: FloorState::default(),
            dnd: true,
            hourly_used: 0,
            hourly_budget: 6,
            allow_page: false,
            is_duplicate: false,
            is_stale: false,
        };
        assert_eq!(
            evaluate_initiative(base).0,
            InitiativeDisposition::QueueForNextTurn
        );

        let page_allowed = InitiativeInput {
            level: AttentionLevel::Page,
            allow_page: true,
            ..base
        };
        assert_eq!(
            evaluate_initiative(page_allowed).0,
            InitiativeDisposition::SpeakNow
        );
    }
}
