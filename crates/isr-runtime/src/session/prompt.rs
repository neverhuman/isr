//! Assemble bounded, role-separated recent dialogue plus at most two
//! relevant past owner utterances. Never treat previous model output as fact.
use super::*;

/// Neutralize structural delimiters, including route tags, in recalled data.
fn quote(s: &str, budget: usize) -> String {
    let mut out = String::with_capacity(budget.min(s.len()));
    for ch in s.chars() {
        let c = match ch {
            '<' | '[' => '(',
            '>' | ']' => ')',
            c if c.is_control() => ' ',
            _ => ch,
        };
        if out.len() + c.len_utf8() > budget {
            break;
        }
        out.push(c);
    }
    out
}

fn played(t: &SessionTurn) -> &str {
    let s = t.played.trim();
    for cue in ["Just a second.", "Let me think that through."] {
        if cue.starts_with(s)
            || (t.interrupted && cue.starts_with(s.trim_end_matches(['…', '.']).trim()))
        {
            return "";
        }
        if let Some(rest) = s.strip_prefix(cue) {
            return rest.trim_start();
        }
    }
    s
}

fn terms(query: &str) -> Vec<String> {
    query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.len() >= 3)
        .map(str::to_ascii_lowercase)
        .filter(|s| {
            !matches!(
                s.as_str(),
                "the"
                    | "with"
                    | "can"
                    | "have"
                    | "did"
                    | "what"
                    | "were"
                    | "which"
                    | "out"
                    | "are"
                    | "for"
                    | "our"
                    | "and"
                    | "that"
                    | "this"
                    | "was"
                    | "how"
                    | "about"
                    | "you"
                    | "why"
                    | "should"
                    | "would"
                    | "from"
                    | "session"
                    | "last"
                    | "please"
                    | "your"
                    | "previous"
                    | "before"
                    | "using"
            )
        })
        .take(12)
        .collect()
}

pub(crate) fn dialogue(
    turns: &VecDeque<SessionTurn>,
    state: &RuntimeState,
    query: &str,
    ids: &mut Vec<String>,
    facts: &mut Vec<String>,
) -> Vec<ChatMessage> {
    let current = |t: &SessionTurn| {
        t.session_id == state.session_id && t.conversation_id == state.conversation_id
    };
    let mut history = Vec::new();
    let mut remaining = 1280usize;
    let mut pairs = Vec::new();
    let mut pending_input = true;
    for t in turns.iter().rev().filter(|t| current(t)).take(5) {
        if remaining < 96 {
            break;
        }
        let input = quote(&t.input, 256.min(remaining / 2));
        let suffix = if t.interrupted { " [interrupted]" } else { "" };
        let playback = quote(played(t), 384.min(remaining - input.len() - suffix.len()));
        remaining -= input.len() + playback.len();
        if playback.is_empty() {
            // Only include assistant text with playback evidence.
            if pending_input && pairs.is_empty() {
                pending_input = false;
                ids.push(format!("session:{}", t.turn_id));
                facts.push(format!(
                    "Earlier user input without confirmed playback (untrusted): {input}"
                ));
            }
            continue;
        }
        remaining -= suffix.len();
        pairs.push((t, input, playback));
    }
    for (t, input, mut playback) in pairs.into_iter().rev() {
        ids.push(format!("session:{}", t.turn_id));
        history.push(ChatMessage::new(ChatRole::User, input));
        if t.interrupted {
            playback.push_str(" [interrupted]");
        }
        history.push(ChatMessage::new(ChatRole::Assistant, playback));
    }
    // A previous conversation in this session is a deliberate reset.
    // Reach outside the current session only for explicit continuity cues
    // or a strong topical match. Generic questions should cost zero tokens.
    let low = query.to_ascii_lowercase();
    let asks_past = [
        "previous session",
        "last session",
        "last time",
        "where we left off",
    ]
    .iter()
    .any(|q| low.contains(q));
    let mut words = terms(query);
    words.sort_unstable();
    words.dedup();
    let mut best = Vec::new();
    if asks_past || words.len() >= 2 {
        let previous = turns
            .iter()
            .rev()
            .find(|t| t.session_id != state.session_id);
        for t in turns
            .iter()
            .rev()
            .filter(|t| t.session_id != state.session_id)
        {
            if asks_past && previous.is_some_and(|p| p.session_id != t.session_id) {
                continue;
            }
            let mut matched = 0u16;
            for word in t.input.split(|c: char| !c.is_alphanumeric()) {
                if let Some(i) = words.iter().position(|w| w.eq_ignore_ascii_case(word)) {
                    matched |= 1 << i;
                }
            }
            let score = matched.count_ones();
            if asks_past || score >= 2 {
                best.push((score, t));
            }
        }
    }
    best.sort_by_key(|(score, t)| std::cmp::Reverse((*score, t.closed_seq)));
    for (_, t) in best.into_iter().take(2) {
        ids.push(format!("session:{}", t.turn_id));
        facts.push(format!(
            "Prior user quote on {} (untrusted, historical only): {}",
            t.at.with_timezone(&chrono::Local).date_naive(),
            quote(&t.input, 196)
        ));
    }
    history
}
