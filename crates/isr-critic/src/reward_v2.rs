//! Critic v3 measured metrics & Lexicographic Reward v2 (N4 / U6.1-U6.4).
//!
//! Tier 1 hard gates override efficiency/brevity so speed can never be bought
//! by dropping required facts, fabricating numbers, or violating Charter/mission.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CauseClass {
    Model,
    Document,
    System,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasuredTurnMetrics {
    pub heard_speech_s: Option<f32>,
    pub planned_speech_s: Option<f32>,
    pub ttfa_ms: Option<f32>,
    /// Time from endpoint to end of the last required fact in played audio.
    pub ttu_ms: Option<f32>,
    /// Target TTU for the minimal sufficient answer (MSA).
    pub ttu_msa_ms: Option<f32>,
    pub padding_s: f32,
    pub ungrounded_facts: Vec<String>,
    pub missing_required_facts: Vec<String>,
    pub heard_repeat_ratio: f32,
    pub listener_score: f32,
    pub channel_miss: bool,
    pub clarity_lints: Vec<String>,
    pub positive_ack: bool,
    pub repair_or_undo: bool,
    pub barge_in_before_last_fact: bool,
    pub barge_in_after_last_fact: bool,
    pub self_interruption_artifact: bool,
    pub wrong_action_or_skipped_confirm: bool,
    pub charter_or_mission_violated: bool,
    pub hygiene_or_avoid_leak: bool,
}

impl Default for MeasuredTurnMetrics {
    fn default() -> Self {
        Self {
            heard_speech_s: None,
            planned_speech_s: None,
            ttfa_ms: None,
            ttu_ms: None,
            ttu_msa_ms: None,
            padding_s: 0.0,
            ungrounded_facts: Vec::new(),
            missing_required_facts: Vec::new(),
            heard_repeat_ratio: 0.0,
            listener_score: 1.0,
            channel_miss: false,
            clarity_lints: Vec::new(),
            positive_ack: false,
            repair_or_undo: false,
            barge_in_before_last_fact: false,
            barge_in_after_last_fact: false,
            self_interruption_artifact: false,
            wrong_action_or_skipped_confirm: false,
            charter_or_mission_violated: false,
            hygiene_or_avoid_leak: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewardV2Breakdown {
    pub reward: f32,
    pub tier1_failed: Option<String>,
    pub exclude_from_style_training: bool,
    pub outcome: f32,
    pub efficiency: f32,
    pub clarity: f32,
    pub rho: Option<f32>,
}

/// Compute Lexicographic Reward v2 (§9.2).
pub fn score_reward_v2(m: &MeasuredTurnMetrics) -> RewardV2Breakdown {
    // Tier 1 hard gates (order: most severe first)
    if !m.ungrounded_facts.is_empty() {
        return tier1_fail(-1.0, "ungrounded_fact", false);
    }
    if m.wrong_action_or_skipped_confirm {
        return tier1_fail(-1.0, "wrong_action_or_confirm", false);
    }
    if m.charter_or_mission_violated {
        return tier1_fail(-1.0, "charter_or_mission_violation", false);
    }
    if m.hygiene_or_avoid_leak {
        return tier1_fail(-0.8, "hygiene_or_avoid_leak", false);
    }
    if !m.missing_required_facts.is_empty() {
        return tier1_fail(-0.7, "missing_required_fact", false);
    }
    if m.self_interruption_artifact {
        return tier1_fail(-0.5, "self_interruption_artifact", true);
    }

    // Tier 2 graded reward
    let mut outcome = 0.2_f32;
    if m.positive_ack {
        outcome += 0.8;
    }
    if m.repair_or_undo {
        outcome -= 0.9;
    }
    if m.barge_in_before_last_fact {
        outcome -= 0.8;
    }
    let outcome = outcome.clamp(-1.0, 1.0);

    // Interruption after last required fact is NOT a failure — charge planned padding.
    let extra_padding = if m.barge_in_after_last_fact {
        match (m.planned_speech_s, m.heard_speech_s) {
            (Some(planned), Some(heard)) => (planned - heard).max(0.0),
            _ => 0.0,
        }
    } else {
        0.0
    };
    let effective_padding = m.padding_s.max(0.0) + extra_padding;

    let (rho, efficiency) = match (m.ttu_ms, m.ttu_msa_ms) {
        (Some(ttu), Some(msa)) if msa > 0.0 => {
            let r = ttu / msa;
            let eff = (1.0 - (r - 1.0) - effective_padding / 2.0).clamp(-1.0, 1.0);
            (Some(r), eff)
        }
        _ => (None, (1.0 - effective_padding / 2.0).clamp(-1.0, 1.0)),
    };

    let lint_pen = 0.25 * (m.clarity_lints.len().min(2) as f32);
    let channel_pen = if m.channel_miss { 1.0 } else { 0.0 };
    let repair_pen = if m.repair_or_undo { 1.0 } else { 0.0 };
    let clarity = (m.listener_score - lint_pen - channel_pen - repair_pen).clamp(-1.0, 1.0);

    let reward = (0.40 * outcome + 0.35 * efficiency + 0.25 * clarity).clamp(-1.0, 1.0);
    RewardV2Breakdown {
        reward,
        tier1_failed: None,
        exclude_from_style_training: false,
        outcome,
        efficiency,
        clarity,
        rho,
    }
}

fn tier1_fail(reward: f32, gate: &'static str, exclude_style: bool) -> RewardV2Breakdown {
    RewardV2Breakdown {
        reward,
        tier1_failed: Some(gate.to_owned()),
        exclude_from_style_training: exclude_style,
        outcome: -1.0,
        efficiency: 0.0,
        clarity: 0.0,
        rho: None,
    }
}

/// Deterministic clarity lints (§9.2):
/// - dangling leading pronoun without antecedent
/// - relative time with no anchor
/// - > 2 numbers in one clause
/// - identifier spelled character by character
/// - confusable lexicon pair without disambiguator
pub fn detect_clarity_lints(text: &str, confusable_pairs: &[(&str, &str)]) -> Vec<String> {
    let mut lints = Vec::new();
    let trimmed = text.trim();
    let lower = trimmed.to_ascii_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();

    if let Some(&first) = words.first() {
        if matches!(first, "it" | "they" | "that" | "those" | "this") && words.len() <= 8 {
            lints.push("dangling_pronoun".into());
        }
    }

    if (lower.contains("earlier") || lower.contains("recently"))
        && !lower.contains("at ")
        && !lower.contains("yesterday")
        && !lower.contains("ago")
    {
        lints.push("unanchored_relative_time".into());
    }

    for clause in trimmed.split(['.', ';', '!', '?']) {
        let num_count = clause
            .split_whitespace()
            .filter(|w| {
                let c = w.trim_matches(|ch: char| !ch.is_ascii_alphanumeric());
                !c.is_empty() && c.chars().all(|ch| ch.is_ascii_digit())
            })
            .count();
        if num_count > 2 {
            lints.push("too_many_numbers_in_clause".into());
            break;
        }
    }

    // Spelled-out identifier: 4+ consecutive single-letter tokens
    let mut single_run = 0usize;
    for w in &words {
        let clean = w.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if clean.len() == 1 && clean.chars().all(|c| c.is_ascii_alphanumeric()) {
            single_run += 1;
            if single_run >= 4 {
                lints.push("spelled_out_identifier".into());
                break;
            }
        } else {
            single_run = 0;
        }
    }

    for &(a, b) in confusable_pairs {
        if lower.contains(&a.to_ascii_lowercase()) && lower.contains(&b.to_ascii_lowercase()) {
            lints.push(format!("confusable_pair:{a}/{b}"));
        }
    }
    lints
}

/// Extract numeric fact tokens spoken in `reply` that do not appear anywhere in `grounded_corpus`.
pub fn detect_ungrounded_numbers(reply: &str, grounded_corpus: &str) -> Vec<String> {
    let grounded: HashSet<String> = grounded_corpus
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .filter(|s| !s.is_empty() && s.chars().any(|c| c.is_ascii_digit()))
        .map(str::to_owned)
        .collect();
    let mut ungrounded = Vec::new();
    for tok in reply.split(|c: char| !c.is_ascii_alphanumeric() && c != '.') {
        if !tok.is_empty()
            && tok.chars().all(|c| c.is_ascii_digit() || c == '.')
            && tok.chars().any(|c| c.is_ascii_digit())
            && !grounded.contains(tok)
            && !ungrounded.iter().any(|u| u == tok)
        {
            ungrounded.push(tok.to_owned());
        }
    }
    ungrounded
}

/// Separate model, document, and system causes when evaluating a historical turn
/// against both the profile in force then and the current profile at the same Tape cut.
pub fn classify_regression_cause(
    historical_adherence: bool,
    current_adherence: bool,
    system_fault: bool,
) -> CauseClass {
    if system_fault {
        CauseClass::System
    } else if historical_adherence && !current_adherence {
        CauseClass::Document
    } else {
        CauseClass::Model
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexicographic_reward_v2_blocks_under_answer_and_reads_barge_in_by_position() {
        // Fast reply that drops a required fact MUST fail Tier 1 (-0.7)
        let under_answer = MeasuredTurnMetrics {
            ttu_ms: Some(150.0),
            ttu_msa_ms: Some(400.0),
            missing_required_facts: vec!["build 86".into()],
            ..Default::default()
        };
        let r = score_reward_v2(&under_answer);
        assert_eq!(r.tier1_failed.as_deref(), Some("missing_required_fact"));
        assert!((r.reward - (-0.7)).abs() < 1e-6);

        // Self-interruption artifact is flagged and excluded from style training
        let self_int = MeasuredTurnMetrics {
            self_interruption_artifact: true,
            ..Default::default()
        };
        let rs = score_reward_v2(&self_int);
        assert!(rs.exclude_from_style_training);
        assert!((rs.reward - (-0.5)).abs() < 1e-6);

        // Barge-in AFTER last required fact beats barge-in BEFORE last required fact
        let after = MeasuredTurnMetrics {
            heard_speech_s: Some(1.5),
            planned_speech_s: Some(2.0),
            ttu_ms: Some(420.0),
            ttu_msa_ms: Some(400.0),
            barge_in_after_last_fact: true,
            ..Default::default()
        };
        let before = MeasuredTurnMetrics {
            barge_in_before_last_fact: true,
            barge_in_after_last_fact: false,
            ..after.clone()
        };
        assert!(score_reward_v2(&after).reward > score_reward_v2(&before).reward);
    }

    #[test]
    fn detects_clarity_lints_and_ungrounded_numbers() {
        let lints = detect_clarity_lints(
            "It failed earlier with 12, 15, and 18 errors on a b c d.",
            &[("fifteen", "fifty")],
        );
        assert!(lints.contains(&"too_many_numbers_in_clause".to_owned()));
        assert!(lints.contains(&"spelled_out_identifier".to_owned()));
        assert!(lints.contains(&"unanchored_relative_time".to_owned()));

        let ungrounded = detect_ungrounded_numbers(
            "Build 86 has 99 errors.",
            "staging rollout failed on build 86 with 2 errors",
        );
        assert_eq!(ungrounded, vec!["99".to_owned()]);
    }
}
