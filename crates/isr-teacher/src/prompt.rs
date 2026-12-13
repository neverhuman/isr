//! Teacher QA prompt construction and structured JSON response parsing.

use chrono::Utc;
use isr_core::{RoutedTool, TeacherReview, TeacherScores, TurnRecord};
use serde::Deserialize;

pub const TEACHER_SYSTEM_PROMPT: &str = "\
You are an expert voice-assistant coach and training-data curator building a high-quality fine-tuning dataset for a tiny, ultra-fast local spoken model (Qwen3.5-4B / 2B / LFM2.5-1.2B).

Given a real spoken conversation turn (including live ASR, refined commit ASR, interruption timing, and the fast model's actual reply), evaluate whether a MORE useful, MORE human-like, better-paced spoken reply was possible.

Rules for `ideal_response`:
- Must sound genuinely natural when spoken aloud via TTS (1 to 3 crisp sentences, 15–50 words unless deeper detail was clearly asked for).
- Zero markdown, zero bullet lists, zero robotic preamble ('Certainly!', 'Great question!').
- If the user interrupted the assistant (`was_interrupted: true`), treat that as a strong clue about pacing, length, or relevance.
- If the question truly needed deep reasoning or external escalation rather than a guess, set `should_have_routed` to {\"name\": \"escalate_deep\", \"arguments\": {\"query\": \"...\"}}.

Respond with ONLY valid JSON matching this schema:
{
  \"ideal_response\": \"string\",
  \"should_have_routed\": null | { \"name\": \"string\", \"arguments\": {} },
  \"scores\": {
    \"helpfulness\": 1..5,
    \"naturalness\": 1..5,
    \"conciseness\": 1..5,
    \"interruption_recovery\": 1..5
  },
  \"critique\": \"1-2 sentence explanation of what improved\",
  \"memory_updates\": [\"optional durable user fact\"],
  \"train_worthy\": true | false
}";

pub fn build_teacher_user_prompt(turn: &TurnRecord) -> String {
    let payload = serde_json::json!({
        "asr_live": turn.asr_live,
        "asr_commit": turn.asr_commit,
        "asr_low_confidence_words": turn.asr_words.iter()
            .filter(|w| w.confidence < 0.75)
            .collect::<Vec<_>>(),
        "conversation_history": turn.prompt_messages,
        "memory_context": turn.memory_context,
        "served_state":turn.served_state,
        "catalog_sha256":turn.catalog_sha256,
        "route":turn.route,
        "fast_model": turn.fast_model,
        "fast_response_full": turn.fast_response_full,
        "spoken_prefix": turn.spoken_prefix,
        "was_interrupted": turn.was_interrupted,
        "interrupted_at_ms": turn.interrupted_at_ms,
        "routed_tool": turn.routed_tool,
        "latencies_ms": {
            "asr_live": turn.latencies.asr_live_ms,
            "llm_ttft": turn.latencies.llm_ttft_ms,
            "tts_ttfa": turn.latencies.tts_ttfa_ms,
            "e2e": turn.latencies.e2e_speech_to_audio_ms,
        }
    });
    format!(
        "Evaluate this voice turn and produce the structured JSON review:\n{}",
        serde_json::to_string_pretty(&payload).unwrap_or_default()
    )
}

/// Strict review schema (D6): missing `scores` fields or `train_worthy` fail validation rather
/// than silently defaulting to `train_worthy = true` or synthetic scores.
#[derive(Debug, Deserialize)]
struct RawTeacherJson {
    ideal_response: String,
    #[serde(default)]
    should_have_routed: Option<RoutedTool>,
    scores: RawScores,
    #[serde(default)]
    critique: String,
    #[serde(default)]
    memory_updates: Vec<String>,
    train_worthy: bool,
}

#[derive(Debug, Deserialize)]
struct RawScores {
    helpfulness: u8,
    naturalness: u8,
    conciseness: u8,
    interruption_recovery: u8,
}

/// Extract and parse the JSON object from raw LLM output (tolerates markdown code fences).
pub fn parse_teacher_review(
    turn_id: &str,
    teacher_model: &str,
    raw_text: &str,
) -> Result<TeacherReview, String> {
    let json_slice = extract_json_object(raw_text)
        .ok_or_else(|| format!("teacher output did not contain a JSON object: {raw_text}"))?;
    let parsed: RawTeacherJson = serde_json::from_str(json_slice)
        .map_err(|e| format!("failed to parse teacher JSON: {e} (raw: {json_slice})"))?;
    Ok(TeacherReview {
        turn_id: turn_id.to_owned(),
        teacher_model: teacher_model.to_owned(),
        reviewed_at_utc: Utc::now(),
        ideal_response: parsed.ideal_response.trim().to_owned(),
        should_have_routed: parsed.should_have_routed,
        scores: TeacherScores {
            helpfulness: parsed.scores.helpfulness.clamp(1, 5),
            naturalness: parsed.scores.naturalness.clamp(1, 5),
            conciseness: parsed.scores.conciseness.clamp(1, 5),
            interruption_recovery: parsed.scores.interruption_recovery.clamp(1, 5),
        },
        critique: parsed.critique.trim().to_owned(),
        memory_updates: parsed
            .memory_updates
            .into_iter()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect(),
        train_worthy: parsed.train_worthy,
    })
}

fn extract_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    if end >= start {
        Some(&s[start..=end])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fenced_teacher_json() {
        let raw = "```json\n{\"ideal_response\":\"It is sixty eight and clear right now.\",\"should_have_routed\":null,\"scores\":{\"helpfulness\":4,\"naturalness\":4,\"conciseness\":5,\"interruption_recovery\":5},\"critique\":\"Trimmed filler words.\",\"memory_updates\":[\"User likes brief weather updates\"],\"train_worthy\":true}\n```";
        let rev = parse_teacher_review("t1", "claude-sonnet-4-5", raw).expect("valid review");
        assert_eq!(rev.ideal_response, "It is sixty eight and clear right now.");
        assert_eq!(rev.scores.conciseness, 5);
        assert!(rev.train_worthy);
        assert_eq!(rev.memory_updates.len(), 1);
    }

    #[test]
    fn d6_rejects_partial_teacher_json_without_silent_defaults() {
        let partial = r#"{"ideal_response":"x","scores":{}}"#;
        assert!(parse_teacher_review("t2", "test", partial).is_err());
        let missing_train_worthy = r#"{"ideal_response":"x","scores":{"helpfulness":4,"naturalness":4,"conciseness":4,"interruption_recovery":4}}"#;
        assert!(parse_teacher_review("t3", "test", missing_train_worthy).is_err());
    }
}
