//! Offline evidence selection. The caller supplies complete, local,
//! non-tombstoned turns from one access partition. Never infer a read from
//! the set of paths in a prompt, or copy a spoken answer into a card.
#[cfg(test)]
mod tests;

use isr_core::{sha256_hex, TapeEvent, TapePayload as P, TurnOutcome};
use isr_tools::{builtin_tool_specs, cards::Catalog};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ReflexCandidate {
    pub id: String,
    pub path: String,
    pub evidence_turn_ids: Vec<String>,
    pub toml: String,
}

fn query_hash() -> Option<String> {
    builtin_tool_specs()
        .into_iter()
        .find(|t| t.name == "state.query" && t.card.side_effect == isr_core::SideEffectClass::Read)
        .map(|t| t.definition_sha256())
}

fn normalize(text: &str) -> Option<String> {
    if text.len() > 160 || text.contains(char::is_control) {
        return None;
    }
    let text = text.trim().trim_end_matches(['?', '.']);
    if !text
        .chars()
        .all(|ch| ch.is_alphanumeric() || matches!(ch, ' ' | '_' | '-' | '\'' | '’'))
    {
        return None;
    }
    let normalized = text.to_lowercase().replace(['\'', '’'], "");
    let words: Vec<_> = normalized.split_whitespace().collect();
    if !(2..=16).contains(&words.len())
        || !matches!(
            words[0],
            "what"
                | "whats"
                | "how"
                | "is"
                | "are"
                | "show"
                | "read"
                | "current"
                | "status"
                | "any"
        )
        || words.iter().any(|w| {
            super::is_sensitive_token(w)
                || matches!(
                    *w,
                    "password"
                        | "token"
                        | "secret"
                        | "private"
                        | "key"
                        | "yesterday"
                        | "last"
                        | "why"
                        | "not"
                        | "dont"
                        | "and"
                        | "or"
                        | "before"
                        | "since"
                        | "compare"
                        | "then"
                        | "if"
                )
        })
    {
        return None;
    }
    Some(words.join(" "))
}

fn safe_path(path: &str) -> bool {
    path.len() <= 160
        && path.split('/').all(|p| {
            !p.is_empty()
                && p.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
                && !super::is_sensitive_token(p)
        })
        && matches!(
            path.split('/').collect::<Vec<_>>().as_slice(),
            [
                "host",
                "power",
                "cpu_pct" | "rss_mb" | "sleep_duty_pct" | "wake_count"
            ] | ["proj", _, "quality" | "code" | "work" | "local", ..]
                | ["forge" | "fleet", _, ..]
        )
}

/// The preview must be the entire committed payload of a singleton query.
/// A prefix that returned siblings is insufficient evidence for a binding.
fn scalar(preview: &str, digest: &str, path: &str) -> Option<bool> {
    if preview.len() > 4096 || sha256_hex(preview.as_bytes()) != digest {
        return None;
    }
    let data: Value = serde_json::from_str(preview).ok()?;
    let [leaf] = data["leaves"].as_array()?.as_slice() else {
        return None;
    };
    let source = leaf["source"].as_str()?;
    let trusted = match source {
        "telemetry" => path.starts_with("host/power/"),
        "feed:jeryu" => {
            path.starts_with("forge/")
                || path.starts_with("proj/")
                    && (path.contains("/quality/") || path.contains("/code/"))
        }
        "feed:admiralty" => {
            path.starts_with("fleet/") || path.starts_with("proj/") && path.contains("/work/")
        }
        "feed:jankurai" => path.starts_with("proj/") && path.contains("/local/"),
        _ => false,
    };
    if leaf["path"].as_str()? != path || leaf["ver"].as_u64()? == 0 || !trusted {
        return None;
    }
    match &leaf["value"] {
        Value::Number(_) => Some(true),
        Value::Bool(_) => Some(false),
        _ => None,
    }
}

struct Observation<'a> {
    phrase: String,
    path: &'a str,
    numeric: bool,
    conversation: &'a str,
}

fn observe<'a>(events: &[&'a TapeEvent], turn: &str, hash: &str) -> Option<Observation<'a>> {
    let first = *events.first()?;
    let mut input = None;
    let mut committed = false;
    let mut call = None;
    let mut observed = None;
    let mut closed = false;
    let mut verified = false;
    let mut last = None;
    for &event in events {
        if event.session_id != first.session_id
            || event.conversation_id != first.conversation_id
            || last.is_some_and(|n| n >= event.seq)
            || !event.verify_hash().ok()?
        {
            return None;
        }
        last = Some(event.seq);
        match &event.payload {
            P::InputTyped { text } if input.is_none() && event.src == "isr-cli" => {
                input = Some((event.seq, normalize(text)?, false));
            }
            P::AsrEndpoint { raw_live_text, .. } if input.is_none() && event.src == "isr-cli" => {
                input = Some((event.seq, normalize(raw_live_text)?, true));
            }
            P::AsrCommit { text, words, .. } if !committed => {
                let (_, live, voice) = input.as_ref()?;
                if !voice
                    || normalize(text)? != *live
                    || words.is_empty()
                    || !words
                        .iter()
                        .all(|w| w.confidence.is_some_and(|c| (0.72..=1.).contains(&c)))
                {
                    return None;
                }
                committed = true;
            }
            P::ToolCall {
                call_id,
                operation_id,
                tool_name,
                args,
                card_sha256,
                tainted: false,
                cited_utterance_seq: Some(seq),
                ..
            } if call.is_none()
                && !closed
                && event.src == "isr-tools"
                && tool_name == "state.query"
                && card_sha256 == hash
                && !call_id.is_empty()
                && !operation_id.is_empty() =>
            {
                if *seq != input.as_ref()?.0 || args.as_object()?.len() != 1 {
                    return None;
                }
                let path = args["prefix"].as_str()?;
                if !safe_path(path) {
                    return None;
                }
                call = Some((call_id, operation_id, path));
            }
            P::ToolResult {
                call_id,
                operation_id,
                ok: true,
                outcome_unknown: false,
                result_blob_sha256,
                preview,
                state_writes,
                ..
            } if observed.is_none()
                && !closed
                && state_writes.is_empty()
                && event.src == "isr-tools" =>
            {
                let (id, op, path) = call?;
                if id != call_id || op != operation_id {
                    return None;
                }
                observed = Some(scalar(preview, result_blob_sha256, path)?);
            }
            P::TurnClose {
                outcome: TurnOutcome::Completed,
                tool_hops: 1,
                ..
            } if !closed && observed.is_some() => {
                closed = true;
            }
            P::LoopOutcome {
                turn_id,
                reward,
                verified: true,
                signals,
            } if closed
                && event.src == "isr-critic"
                && turn_id == turn
                && (0.65..=1.).contains(reward)
                && signals.iter().all(|s| s == "positive_ack") =>
            {
                verified = true;
            }
            P::CriticSignals {
                turn_id, signals, ..
            } if turn_id == turn && signals.iter().all(|s| s == "positive_ack") => {}
            P::HumanLabel {
                target_turn_id,
                decision,
                edited_text: None,
                ..
            } if target_turn_id == turn && decision == "accepted" => {}
            P::LlmResponse {
                cancelled: false,
                shadow: false,
                ..
            }
            | P::TurnOpen { .. }
            | P::StateDigest { .. }
            | P::MemoryContext { .. }
            | P::RouteDecision { .. }
            | P::AsrPartial { .. }
            | P::EotDecision { .. }
            | P::LlmRequest { .. }
            | P::LlmFirstToken { .. }
            | P::TtsSegmentStart { .. }
            | P::TtsMark { .. }
            | P::TtsFirstAudio { .. }
            | P::TtsPlayed { .. } => {}
            _ => return None,
        }
    }
    let (_, phrase, voice) = input?;
    if !verified || voice != committed {
        return None;
    }
    Some(Observation {
        phrase,
        path: call?.2,
        numeric: observed?,
        conversation: &first.conversation_id,
    })
}

/// Three distinct clean reads of the same leaf and phrase qualify for review.
/// No installation, activation, prompt processing or filesystem access occurs.
pub fn mine_reflexes(events: &[TapeEvent]) -> Vec<ReflexCandidate> {
    let Some(hash) = query_hash() else {
        return Vec::new();
    };
    let mut turns = BTreeMap::<&str, Vec<&TapeEvent>>::new();
    let mut denied = BTreeSet::new();
    for event in events {
        if let P::HumanLabel {
            target_turn_id,
            decision,
            edited_text,
            ..
        } = &event.payload
        {
            if decision != "accepted" || edited_text.is_some() {
                denied.insert(target_turn_id.as_str());
            }
        }
        if let Some(turn) = event.turn_id.as_deref().filter(|s| !s.is_empty()) {
            turns.entry(turn).or_default().push(event);
        }
    }
    let mut groups = BTreeMap::<_, Vec<&str>>::new();
    let mut bindings = BTreeMap::<_, BTreeSet<_>>::new();
    for (turn, rows) in turns {
        if denied.contains(turn) {
            continue;
        }
        if let Some(obs) = observe(&rows, turn, &hash) {
            bindings.entry(obs.phrase.clone()).or_default().insert((
                obs.path,
                obs.numeric,
                obs.conversation,
            ));
            groups
                .entry((obs.phrase, obs.path, obs.numeric, obs.conversation))
                .or_default()
                .push(turn);
        }
    }
    let mut catalog = Catalog::default();
    groups
        .into_iter()
        .filter_map(|((phrase, path, _, _), turns)| {
            if turns.len() < 3 || bindings[&phrase].len() != 1 {
                return None;
            }
            let candidate = proposal(path, &phrase, &turns)?;
            catalog.add_toml(&candidate.toml).ok()?;
            Some(candidate)
        })
        .collect()
}

fn proposal(path: &str, phrase: &str, turns: &[&str]) -> Option<ReflexCandidate> {
    let key = path.rsplit('/').next()?;
    let label = match key {
        "cpu_pct" => "CPU usage in percent".to_owned(),
        "rss_mb" => "memory usage in megabytes".to_owned(),
        "sleep_duty_pct" => "sleep duty in percent".to_owned(),
        _ => key.replace('_', " "),
    };
    let id = format!(
        "faq.mined.{}",
        &sha256_hex(format!("{path}\n{phrase}").as_bytes())[..24]
    );
    let field = format!("{{{{{key}}}}}");
    let probes: Vec<String> = [
        "why did {} change",
        "what was {} yesterday",
        "compare {} with last week",
        "change {} now",
        "reduce {}",
        "increase {}",
        "explain {}",
        "what will {} be tomorrow",
        "what was {} before restart",
        "what was {} after restart",
        "average {}",
        "what was {} an hour ago",
        "what is the history of {}",
        "disable {}",
        "enable {}",
        "how high was {}",
        "why is {} low",
        "what if {} doubles",
        "do not show {}",
        "why did {} spike",
    ]
    .iter()
    .map(|s| s.replace("{}", &label))
    .collect();
    let document = json!({
        "schema":"isr.reflex/v1","id":id,"tier":"read_only","status":"candidate",
        "match":{"exact":[phrase],"slot_patterns":[],"semantic_exemplars":[],
            "hard_negatives":probes,
            "min_score":0.95,"min_margin":0.15},
        "state":{"reads":[path],"max_staleness_ms":2000},
        "escape_to_llm":{"when_any":["any_leaf_missing"]},
        "render":{"variants":[format!("Current {label} is {field}."),format!("{label} is {field} right now.")]},
    });
    Some(ReflexCandidate {
        id,
        path: path.into(),
        evidence_turn_ids: turns.iter().map(|s| s.to_string()).collect(),
        toml: toml::to_string(&document).ok()?,
    })
}
