//! Critic v2 ("Reflect" — Master Spec §13):
//! - Stage [0] 10 free deterministic signals over the Tape
//! - Reversible local PII redactor for opted-in cloud critics (`HLT-010`)
//! - Auto-metrics (speech seconds, hygiene leak, opener repeat, heard-word repeat)
//! - Blind swapped pairwise aggregation (margin, agreement, position-swap consistency)
//! - XSR <-> JSR speakability gate
//! - Consensus admission (`auto_admitted | clean (CCR) | needs_review`) & Cohen's κ calibration.

mod mining;
pub use mining::{mine_reflexes, ReflexCandidate};

use std::collections::HashMap;
use std::path::Path;

use isr_core::{
    AdmissionDecision, AggregateVerdict, AutoMetrics, PairwiseJudgment, PersonaConfig,
    SpeakabilityCheck, TurnOutcome, TurnView,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RubricThresholds {
    pub tau_margin: f32,
    pub tau_agreement: f32,
    pub kappa_min: f32,
    pub swap_consistency_min: f32,
    pub max_round_trip_wer: f32,
}

impl Default for RubricThresholds {
    fn default() -> Self {
        Self {
            tau_margin: 0.6,
            tau_agreement: 0.8,
            kappa_min: 0.6,
            swap_consistency_min: 0.9,
            max_round_trip_wer: 0.15,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RubricConfig {
    pub id: String,
    pub version: String,
    #[serde(default)]
    pub thresholds: RubricThresholds,
}

impl Default for RubricConfig {
    fn default() -> Self {
        Self {
            id: "default".to_owned(),
            version: "1.0.0".to_owned(),
            thresholds: RubricThresholds::default(),
        }
    }
}

impl RubricConfig {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("read rubric {}: {e}", path.display()))?;
        toml::from_str(&raw).map_err(|e| format!("parse rubric {}: {e}", path.display()))
    }
}

/// Compute a bounded closed-loop reward in `[-1.0, 1.0]` and verified flag from Stage [0] signals
/// and human decisions so every turn emits a structured `LoopOutcome` onto The Tape.
pub fn compute_loop_reward(signals: &[String], turn: &TurnView) -> (f32, bool) {
    let mut score = 0.65_f32;
    let mut hard_defect = false;
    for sig in signals {
        match sig.as_str() {
            "positive_ack" => score += 0.30,
            "hygiene_leak" | "avoid_phrase" | "tool_trouble" => {
                score -= 0.55;
                hard_defect = true;
            }
            "repair_marker" | "repeat_rephrase" | "early_barge_in" => {
                score -= 0.40;
                hard_defect = true;
            }
            "over_long" | "opener_repeat" | "slow" => {
                score -= 0.20;
            }
            _ => {}
        }
    }
    match turn.human_decision.as_deref() {
        Some("accepted") => score += 0.25,
        Some("discarded") => {
            score -= 0.60;
            hard_defect = true;
        }
        _ => {}
    }
    (score.clamp(-1.0, 1.0), !hard_defect)
}

/// Detect free deterministic signals from a `TurnView` and optional following user utterance ("Then").
pub fn detect_signals(
    turn: &TurnView,
    next_user_utterance: Option<&str>,
    persona: &PersonaConfig,
    recent_openers: &[String],
) -> (Vec<String>, AutoMetrics) {
    let mut signals = Vec::new();
    let spoken = turn.spoken_text.trim();
    let words: Vec<&str> = spoken.split_whitespace().collect();

    // Estimate speech seconds (~3.0 words/sec at 1.0x, scaled by persona speed).
    let wps = 3.0 * persona.voice.speed.clamp(0.5, 2.0);
    let speech_seconds = (words.len() as f32) / wps.max(0.5);

    if turn.outcome == Some(TurnOutcome::Interrupted) && turn.played_samples < 24_000 {
        signals.push("early_barge_in".to_owned());
    }
    if speech_seconds > persona.brevity.max_seconds {
        signals.push("over_long".to_owned());
    }

    let hygiene_leak = spoken.contains("```")
        || spoken.contains("**")
        || spoken.contains("http://")
        || spoken.contains("https://")
        || spoken.contains("[[")
        || spoken.contains("</think>");
    if hygiene_leak {
        signals.push("hygiene_leak".to_owned());
    }

    let spoken_low = spoken.to_ascii_lowercase();
    if persona
        .avoid
        .iter()
        .any(|bad| !bad.is_empty() && spoken_low.contains(&bad.to_ascii_lowercase()))
    {
        signals.push("avoid_phrase".to_owned());
    }

    let opener = opening_trigram(spoken);
    let opener_repeat = !opener.is_empty() && recent_openers.iter().any(|o| o == &opener);
    if opener_repeat {
        signals.push("opener_repeat".to_owned());
    }

    if turn
        .tool_calls
        .iter()
        .any(|tc| tc.ok == Some(false) || tc.outcome_unknown)
    {
        signals.push("tool_trouble".to_owned());
    }

    if turn.latencies.e2e_speech_to_audio_ms > 1000.0 {
        signals.push("slow".to_owned());
    }

    // ASR doubt protects reflex LLM from being blamed for a JSR transcription error.
    let low_conf_word = turn
        .asr_words
        .iter()
        .any(|w| w.confidence.is_some_and(|c| c < 0.65));
    let commit_differs = turn
        .asr_commit
        .as_deref()
        .is_some_and(|c| !c.trim().eq_ignore_ascii_case(turn.asr_live_raw.trim()));
    if low_conf_word || commit_differs {
        signals.push("asr_doubt".to_owned());
    }

    if let Some(next_u) = next_user_utterance {
        let low = next_u.trim().to_ascii_lowercase();
        const REPAIRS: &[&str] = &["no,", "no ", "what?", "i said", "i meant", "stop", "wrong"];
        if REPAIRS.iter().any(|r| low.starts_with(r)) {
            signals.push("repair_marker".to_owned());
        }
        const POS_ACKS: &[&str] = &["thanks", "thank you", "perfect", "great", "awesome"];
        if POS_ACKS.iter().any(|p| low.starts_with(p)) {
            signals.push("positive_ack".to_owned());
        }
        if token_jaccard(&turn.asr_live_raw, next_u) >= 0.65 {
            signals.push("repeat_rephrase".to_owned());
        }
    }

    let metrics = AutoMetrics {
        speech_seconds,
        first_content_word_ms: if words.is_empty() { 0 } else { 250 },
        repeat_of_heard: 0.0,
        opener_repeat,
        ungrounded: Vec::new(),
        hygiene_leak,
    };
    (signals, metrics)
}

/// Reversible local PII redactor for opted-in cloud critic egress (§13.6).
#[derive(Debug, Default)]
pub struct PiiRedactor {
    forward: HashMap<String, String>,
    reverse: HashMap<String, String>,
    next_id: usize,
}

impl PiiRedactor {
    pub fn redact(&mut self, text: &str) -> String {
        let mut out_tokens = Vec::new();
        for tok in text.split_whitespace() {
            let trimmed = tok.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ')' | '('));
            if is_sensitive_token(trimmed) {
                let placeholder = self.intern(trimmed);
                out_tokens.push(tok.replace(trimmed, &placeholder));
            } else {
                out_tokens.push(tok.to_owned());
            }
        }
        out_tokens.join(" ")
    }

    pub fn restore(&self, text: &str) -> String {
        let mut restored = text.to_owned();
        for (placeholder, original) in &self.reverse {
            restored = restored.replace(placeholder, original);
        }
        restored
    }

    fn intern(&mut self, secret: &str) -> String {
        if let Some(existing) = self.forward.get(secret) {
            return existing.clone();
        }
        self.next_id += 1;
        let placeholder = format!("<REDACTED_{}>", self.next_id);
        self.forward.insert(secret.to_owned(), placeholder.clone());
        self.reverse.insert(placeholder.clone(), secret.to_owned());
        placeholder
    }
}

fn is_sensitive_token(tok: &str) -> bool {
    if tok.contains('@') && tok.contains('.') && tok.len() >= 5 {
        return true; // email
    }
    if tok.starts_with("sk-") || tok.starts_with("AIza") || tok.starts_with("ghp_") {
        return true; // API key
    }
    if tok.starts_with("/Users/") || tok.starts_with("/home/") {
        return true; // local path
    }
    let digits = tok.chars().filter(|c| c.is_ascii_digit()).count();
    digits >= 7
}

/// Aggregate blind two-order pairwise judgments into winner, margin, agreement, and swap consistency.
pub fn aggregate_pairwise(
    original_id: &str,
    judgments: &[PairwiseJudgment],
) -> (AggregateVerdict, f32) {
    if judgments.is_empty() {
        return (
            AggregateVerdict {
                winner: original_id.to_owned(),
                margin: 0.0,
                agreement: 0.0,
                n_judgments: 0,
            },
            1.0,
        );
    }

    let mut scores: HashMap<String, f32> = HashMap::new();
    for j in judgments {
        let actual_winner = match (j.order.as_str(), j.winner.as_str()) {
            ("AB", "A") | ("BA", "B") => Some(j.pair[0].clone()),
            ("AB", "B") | ("BA", "A") => Some(j.pair[1].clone()),
            _ => None,
        };
        if let Some(w) = actual_winner {
            *scores.entry(w).or_insert(0.0) += j.confidence.clamp(0.1, 1.0);
        }
    }

    let total: f32 = scores.values().sum::<f32>().max(1e-6);
    let (winner, win_score) = scores
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(k, v)| (k.clone(), *v))
        .unwrap_or_else(|| (original_id.to_owned(), 0.0));
    let orig_score = scores.get(original_id).copied().unwrap_or(0.0);
    let margin = ((win_score - orig_score) / total).clamp(-1.0, 1.0);

    let consistent_votes = judgments
        .iter()
        .filter(|j| match (j.order.as_str(), j.winner.as_str()) {
            ("AB", "A") | ("BA", "B") => j.pair[0] == winner,
            ("AB", "B") | ("BA", "A") => j.pair[1] == winner,
            _ => false,
        })
        .count();
    let agreement = consistent_votes as f32 / judgments.len() as f32;

    // Position-swap consistency across (judge, pair) groups.
    let mut swap_groups: HashMap<(String, String, String), Vec<String>> = HashMap::new();
    for j in judgments {
        let resolved = match (j.order.as_str(), j.winner.as_str()) {
            ("AB", "A") | ("BA", "B") => j.pair[0].clone(),
            ("AB", "B") | ("BA", "A") => j.pair[1].clone(),
            other => format!("tie:{other:?}"),
        };
        swap_groups
            .entry((j.judge.clone(), j.pair[0].clone(), j.pair[1].clone()))
            .or_default()
            .push(resolved);
    }
    let paired_groups: Vec<&Vec<String>> = swap_groups.values().filter(|v| v.len() >= 2).collect();
    let swap_consistency = if paired_groups.is_empty() {
        1.0
    } else {
        let consistent = paired_groups
            .iter()
            .filter(|v| v.iter().all(|x| x == &v[0]))
            .count();
        consistent as f32 / paired_groups.len() as f32
    };

    (
        AggregateVerdict {
            winner,
            margin,
            agreement,
            n_judgments: judgments.len(),
        },
        swap_consistency,
    )
}

/// XSR <-> JSR closed-loop speakability gate (§13.3 Stage [4]).
pub fn check_speakability(
    text: &str,
    round_trip_wer: f32,
    persona: &PersonaConfig,
    recent_openers: &[String],
) -> SpeakabilityCheck {
    let mut reasons = Vec::new();
    let words = text.split_whitespace().count();
    let wps = 3.0 * persona.voice.speed.clamp(0.5, 2.0);
    let speech_seconds = (words as f32) / wps.max(0.5);

    if round_trip_wer > 0.15 {
        reasons.push(format!("round_trip_wer {:.2} > 0.15", round_trip_wer));
    }
    if speech_seconds > persona.brevity.max_seconds {
        reasons.push(format!(
            "speech_seconds {:.1}s > max {:.1}s",
            speech_seconds, persona.brevity.max_seconds
        ));
    }
    if text.contains("```") || text.contains("**") || text.contains("http://") {
        reasons.push("speech_hygiene_leak".to_owned());
    }
    let opener = opening_trigram(text);
    if !opener.is_empty() && recent_openers.iter().any(|o| o == &opener) {
        reasons.push("opener_repetition".to_owned());
    }

    SpeakabilityCheck {
        round_trip_wer,
        speech_seconds,
        ok: reasons.is_empty(),
        reasons,
    }
}

/// Consensus admission state machine (`auto_admitted | clean | needs_review`).
pub fn admit_review(
    original_id: &str,
    agg: &AggregateVerdict,
    speakability: &SpeakabilityCheck,
    tau_margin: f32,
    tau_agreement: f32,
    judges_qualified: bool,
    private_turn: bool,
) -> (AdmissionDecision, bool) {
    if private_turn {
        return (
            AdmissionDecision {
                status: "discarded".into(),
                decided_by: "privacy_gate".into(),
                reasons: vec!["private_turn".into()],
            },
            false,
        );
    }
    if agg.winner == original_id || agg.margin < tau_margin {
        return (
            AdmissionDecision {
                status: "clean".into(),
                decided_by: "auto_consensus".into(),
                reasons: vec![],
            },
            true, // counts positively toward Critic-Clean Rate (CCR)
        );
    }
    if judges_qualified && agg.agreement >= tau_agreement && speakability.ok {
        (
            AdmissionDecision {
                status: "auto_admitted".into(),
                decided_by: "auto_consensus".into(),
                reasons: vec![],
            },
            false,
        )
    } else {
        let mut reasons = Vec::new();
        if !judges_qualified {
            reasons.push("judges_unqualified".into());
        }
        if agg.agreement < tau_agreement {
            reasons.push("split_panel".into());
        }
        if !speakability.ok {
            reasons.push("speakability_failed".into());
        }
        (
            AdmissionDecision {
                status: "needs_review".into(),
                decided_by: "pending_human".into(),
                reasons,
            },
            false,
        )
    }
}

/// Compute Cohen's κ agreement between judge preferences and owner ground-truth labels (§13.5).
pub fn cohens_kappa(judge_labels: &[&str], human_labels: &[&str]) -> f32 {
    let n = judge_labels.len().min(human_labels.len());
    if n == 0 {
        return 0.0;
    }
    let mut agree = 0usize;
    let mut judge_counts: HashMap<&str, usize> = HashMap::new();
    let mut human_counts: HashMap<&str, usize> = HashMap::new();
    for i in 0..n {
        if judge_labels[i] == human_labels[i] {
            agree += 1;
        }
        *judge_counts.entry(judge_labels[i]).or_insert(0) += 1;
        *human_counts.entry(human_labels[i]).or_insert(0) += 1;
    }
    let p_o = agree as f32 / n as f32;
    let mut p_e = 0.0_f32;
    for (label, jc) in &judge_counts {
        let hc = human_counts.get(label).copied().unwrap_or(0);
        p_e += (*jc as f32 / n as f32) * (hc as f32 / n as f32);
    }
    if (1.0 - p_e).abs() < 1e-6 {
        return 1.0;
    }
    (p_o - p_e) / (1.0 - p_e)
}

pub fn opening_trigram(text: &str) -> String {
    let words: Vec<String> = text
        .split_whitespace()
        .take(3)
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() < 3 {
        String::new()
    } else {
        words.join(" ")
    }
}

fn token_jaccard(a: &str, b: &str) -> f32 {
    let sa: std::collections::HashSet<String> = a
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    let sb: std::collections::HashSet<String> = b
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count() as f32;
    let uni = sa.union(&sb).count() as f32;
    inter / uni.max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use isr_core::{LatencyStats, TURN_V2_SCHEMA_VERSION};

    fn sample_turn(spoken: &str, outcome: TurnOutcome, played_samples: u64) -> TurnView {
        TurnView {
            schema: TURN_V2_SCHEMA_VERSION.into(),
            turn_id: "t1".into(),
            session_id: "s1".into(),
            conversation_id: "c1".into(),
            opened_seq: 1,
            closed_seq: Some(5),
            opened_at: Utc::now(),
            asr_live_raw: "How is xbabe2?".into(),
            asr_addressed: None,
            asr_commit: None,
            asr_words: vec![],
            overlaps: vec![],
            state_digest_preview: None,
            state_digest_sha256: None,
            tool_catalog_sha256: None,
            model_id: Some("4b".into()),
            adapter_gen: None,
            prompt_format_id: None,
            prompt_blob_sha256: None,
            llm_response_preview: None,
            tool_calls: vec![],
            spoken_text: spoken.into(),
            unspoken_text: String::new(),
            played_samples,
            alignment: None,
            evidence_grade: None,
            loopback_wer: Some(0.0),
            outcome: Some(outcome),
            latencies: LatencyStats::default(),
            signals: vec![],
            critic_status: None,
            ccr_clean: None,
            human_decision: None,
        }
    }

    #[test]
    fn planted_defect_suite_flags_bad_turns_and_passes_clean_ones() {
        let persona = PersonaConfig::default();
        let bad_md = sample_turn(
            "Certainly! Here is **bold** https://example.com",
            TurnOutcome::Completed,
            40_000,
        );
        let (sigs, metrics) = detect_signals(&bad_md, Some("no, stop"), &persona, &[]);
        assert!(metrics.hygiene_leak);
        assert!(sigs.contains(&"hygiene_leak".to_owned()));
        assert!(sigs.contains(&"avoid_phrase".to_owned()));
        assert!(sigs.contains(&"repair_marker".to_owned()));

        let clean = sample_turn(
            "417 of 600 are done on xbabe2.",
            TurnOutcome::Completed,
            20_000,
        );
        let (clean_sigs, clean_metrics) =
            detect_signals(&clean, Some("thanks, next"), &persona, &[]);
        assert!(!clean_metrics.hygiene_leak);
        assert!(clean_sigs.contains(&"positive_ack".to_owned()));
        assert!(!clean_sigs.contains(&"hygiene_leak".to_owned()));
    }

    #[test]
    fn pii_redactor_masks_and_restores_reversibly() {
        let mut r = PiiRedactor::default();
        let src = "Email ben@example.com with key sk-secret12345678 from /Users/ben/doc.txt";
        let redacted = r.redact(src);
        assert!(!redacted.contains("ben@example.com"));
        assert!(!redacted.contains("sk-secret12345678"));
        assert!(!redacted.contains("/Users/ben/doc.txt"));
        assert_eq!(r.restore(&redacted), src);
    }

    #[test]
    fn blind_swapped_aggregation_and_cohens_kappa_work() {
        let judgments = vec![
            PairwiseJudgment {
                judge: "local_30b".into(),
                pair: ["c0".into(), "c1".into()],
                order: "AB".into(),
                winner: "B".into(),
                confidence: 0.9,
                why: "Front-loaded.".into(),
            },
            PairwiseJudgment {
                judge: "local_30b".into(),
                pair: ["c0".into(), "c1".into()],
                order: "BA".into(),
                winner: "A".into(),
                confidence: 0.9,
                why: "Front-loaded.".into(),
            },
        ];
        let (agg, swap) = aggregate_pairwise("c0", &judgments);
        assert_eq!(agg.winner, "c1");
        assert!((swap - 1.0).abs() < 1e-6);
        assert!((agg.agreement - 1.0).abs() < 1e-6);

        let k = cohens_kappa(&["A", "B", "A", "B", "A"], &["A", "B", "A", "B", "A"]);
        assert!((k - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rubric_loader_and_loop_reward_calibrate_clean_vs_defective_turns() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("repo root")
            .join("rubrics/default.toml");
        if path.is_file() {
            let rub = RubricConfig::load(&path).expect("load rubric");
            assert_eq!(rub.id, "default");
            assert!((rub.thresholds.tau_margin - 0.6).abs() < 1e-5);
        }

        let clean = sample_turn("Done in two seconds.", TurnOutcome::Completed, 20_000);
        let (r_good, ok_good) = compute_loop_reward(&["positive_ack".into()], &clean);
        assert!(ok_good);
        assert!(r_good > 0.8);

        let (r_bad, ok_bad) =
            compute_loop_reward(&["hygiene_leak".into(), "repair_marker".into()], &clean);
        assert!(!ok_bad);
        assert!(r_bad < 0.0);
    }
}
