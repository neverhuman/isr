//! Offline answer-program candidate compiler (N3/N4 / U2.4).
//!
//! Mines recurring read-only queries (`>= 3` witnessed turns or explicit
//! `"make that instant"` request) into dormant `shadow` proposals accompanied
//! by 20 distinct near-miss negative probes. Never activates directly.

use std::collections::BTreeMap;

use isr_core::{sha256_hex, TapeEvent, TapePayload};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinedProgramProposal {
    pub program_id: String,
    pub phrase: String,
    pub evidence_turns: Vec<String>,
    pub negative_probes: Vec<String>,
    pub state: &'static str,
}

const NEGATIVE_TEMPLATES: &[&str] = &[
    "why is",
    "explain",
    "change",
    "delete",
    "reset",
    "stop",
    "approve",
    "deploy",
    "merge",
    "yesterday",
    "last week",
    "compare",
    "average",
    "reduce",
    "increase",
    "disable",
    "enable",
    "restart",
    "cancel",
    "schedule",
];

pub fn mine_answer_program_candidates(events: &[TapeEvent]) -> Vec<MinedProgramProposal> {
    let mut counts: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut explicit_next: Vec<(String, String)> = Vec::new();
    let mut last_query: Option<(String, String)> = None;

    for ev in events {
        let Some(turn_id) = ev.turn_id.as_ref() else {
            continue;
        };
        let raw = match &ev.payload {
            TapePayload::InputTyped { text } | TapePayload::AsrCommit { text, .. } => text,
            _ => continue,
        };
        let norm = raw
            .trim()
            .trim_end_matches(['?', '.', '!'])
            .to_ascii_lowercase();
        if norm.is_empty() || norm == "[redacted]" || norm == "[private]" {
            continue;
        }
        if norm == "make that instant" {
            if let Some((prev_phrase, prev_turn)) = &last_query {
                explicit_next.push((prev_phrase.clone(), prev_turn.clone()));
            }
            continue;
        }
        last_query = Some((norm.clone(), turn_id.clone()));
        let entry = counts.entry(norm).or_default();
        if !entry.contains(turn_id) {
            entry.push(turn_id.clone());
        }
    }

    let mut out = Vec::new();
    for (phrase, turns) in counts {
        let explicitly_requested = explicit_next.iter().any(|(p, _)| p == &phrase);
        if turns.len() < 3 && !explicitly_requested {
            continue;
        }
        let id = format!("faq.mined.{}", &sha256_hex(phrase.as_bytes())[..12]);
        let negative_probes = NEGATIVE_TEMPLATES
            .iter()
            .map(|prefix| format!("{prefix} {phrase}"))
            .collect();
        out.push(MinedProgramProposal {
            program_id: id,
            phrase,
            evidence_turns: turns,
            negative_probes,
            state: "shadow",
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    #[test]
    fn mines_shadow_proposal_after_three_witnessed_turns_with_twenty_negatives() {
        let mut events = Vec::new();
        for i in 1..=3u64 {
            events.push(
                TapeEvent::seal(
                    i,
                    String::new(),
                    i * 1000,
                    Utc::now(),
                    "s1".into(),
                    "c1".into(),
                    Some(format!("t{i}")),
                    1,
                    format!("tr{i}"),
                    "isr-asr".into(),
                    TapePayload::InputTyped {
                        text: "What is the merge queue depth?".into(),
                    },
                )
                .unwrap(),
            );
        }
        let mined = mine_answer_program_candidates(&events);
        assert_eq!(mined.len(), 1);
        assert_eq!(mined[0].state, "shadow");
        assert_eq!(mined[0].negative_probes.len(), 20);
        assert!(mined[0].program_id.starts_with("faq.mined."));
    }
}
