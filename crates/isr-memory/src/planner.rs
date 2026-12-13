//! Deterministic temporal query planner & bounded entity context packs (N3 / U3.4-U3.5).

use chrono::{DateTime, Duration, FixedOffset, Utc};
use serde::{Deserialize, Serialize};

pub const MAX_ENTITY_CONTEXT_PACK_TOKENS: usize = 600;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TemporalQueryPlan {
    ValueAtTime {
        subject: String,
        target_ms: i64,
        label: String,
    },
    DiffBetweenCuts {
        subject: String,
        from_ms: i64,
        to_ms: i64,
        label: String,
    },
    SinceLastHeard {
        subject: String,
    },
    FirstOrLastOccurrence {
        subject: String,
        first: bool,
    },
    CountOverWindow {
        subject: String,
        from_ms: i64,
        to_ms: i64,
    },
    NotTemporal,
}

/// Deterministically classify historical & delta questions without an LLM,
/// honoring the user's local timezone offset for "yesterday" / "this morning".
pub fn plan_temporal_query(
    utterance: &str,
    default_subject: &str,
    now_utc: DateTime<Utc>,
    tz_offset_secs: i32,
) -> TemporalQueryPlan {
    let lower = utterance
        .trim()
        .trim_end_matches(['?', '.', '!'])
        .to_ascii_lowercase();
    let offset = FixedOffset::east_opt(tz_offset_secs)
        .unwrap_or_else(|| FixedOffset::east_opt(0).expect("utc"));
    let local_now = now_utc.with_timezone(&offset);
    let now_ms = now_utc.timestamp_millis();

    let subject = extract_subject(&lower).unwrap_or_else(|| default_subject.to_owned());

    if lower.contains("since i last asked")
        || lower.contains("since last time")
        || lower.contains("what changed since i asked")
    {
        return TemporalQueryPlan::SinceLastHeard { subject };
    }

    if lower == "what changed"
        || lower.starts_with("what changed ")
        || lower.contains("compare with yesterday")
    {
        let from_ms = (now_utc - Duration::hours(24)).timestamp_millis();
        return TemporalQueryPlan::DiffBetweenCuts {
            subject,
            from_ms,
            to_ms: now_ms,
            label: "since yesterday".into(),
        };
    }

    if lower.contains("how many times") || lower.starts_with("count ") {
        let window = if lower.contains("last week") {
            Duration::days(7)
        } else if lower.contains("last hour") {
            Duration::hours(1)
        } else {
            Duration::hours(24)
        };
        return TemporalQueryPlan::CountOverWindow {
            subject,
            from_ms: (now_utc - window).timestamp_millis(),
            to_ms: now_ms,
        };
    }

    if lower.starts_with("when did") && lower.contains("first") {
        return TemporalQueryPlan::FirstOrLastOccurrence {
            subject,
            first: true,
        };
    }
    if lower.starts_with("when did") && (lower.contains("last") || lower.contains("most recent")) {
        return TemporalQueryPlan::FirstOrLastOccurrence {
            subject,
            first: false,
        };
    }

    if lower == "yesterday" || lower.contains("yesterday") {
        // Exact same local wall-clock time yesterday.
        let target = (local_now - Duration::days(1)).with_timezone(&Utc);
        return TemporalQueryPlan::ValueAtTime {
            subject,
            target_ms: target.timestamp_millis(),
            label: "at this time yesterday".into(),
        };
    }

    if lower.contains("last hour") || lower.contains("an hour ago") {
        let target = now_utc - Duration::hours(1);
        return TemporalQueryPlan::ValueAtTime {
            subject,
            target_ms: target.timestamp_millis(),
            label: "an hour ago".into(),
        };
    }

    if lower.contains("this morning") {
        let morning = local_now
            .date_naive()
            .and_hms_opt(9, 0, 0)
            .and_then(|dt| dt.and_local_timezone(offset).single())
            .map(|dt| dt.with_timezone(&Utc))
            .unwrap_or(now_utc - Duration::hours(4));
        return TemporalQueryPlan::ValueAtTime {
            subject,
            target_ms: morning.timestamp_millis(),
            label: "this morning".into(),
        };
    }

    TemporalQueryPlan::NotTemporal
}

fn extract_subject(lower: &str) -> Option<String> {
    for marker in [" for ", " on ", " about ", " of "] {
        if let Some((_, rest)) = lower.split_once(marker) {
            let candidate = rest
                .split_whitespace()
                .take_while(|w| {
                    !matches!(
                        *w,
                        "yesterday" | "today" | "last" | "this" | "since" | "an" | "ago"
                    )
                })
                .collect::<Vec<_>>()
                .join(" ");
            if !candidate.is_empty() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Format an explicit unknown-history spoken answer (never guess or fabricate).
pub fn format_unknown_history(subject: &str, label: &str) -> String {
    format!("I don't have recorded history for {subject} {label}.")
}

/// Assemble a bounded `<= 600`-token entity context pack from current state,
/// verified episode/timeline cards, and promoted memories (U3.5).
pub fn assemble_entity_context_pack(
    entity: &str,
    live_facts: &[String],
    cards: &[String],
    memories: &[String],
    max_tokens: usize,
) -> String {
    let budget = max_tokens.min(MAX_ENTITY_CONTEXT_PACK_TOKENS);
    let mut lines = vec![format!("[Entity Context: {entity}]")];
    let mut used = estimate_tokens(&lines[0]);

    for (header, items) in [
        ("Live:", live_facts),
        ("Timeline:", cards),
        ("Memory:", memories),
    ] {
        if items.is_empty() {
            continue;
        }
        let h_cost = estimate_tokens(header);
        if used + h_cost > budget {
            break;
        }
        lines.push(header.to_owned());
        used += h_cost;
        for item in items {
            let entry = format!("- {item}");
            let cost = estimate_tokens(&entry);
            if used + cost > budget {
                break;
            }
            lines.push(entry);
            used += cost;
        }
    }

    lines.join("\n")
}

fn estimate_tokens(text: &str) -> usize {
    let words = text.split_whitespace().count();
    words.max(text.len().div_ceil(4) / 2).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_local_yesterday_since_heard_and_caps_entity_pack_at_600_tokens() {
        let now = DateTime::parse_from_rfc3339("2026-12-13T15:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let plan = plan_temporal_query("Yesterday?", "isr/pr/42", now, -7 * 3600);
        match plan {
            TemporalQueryPlan::ValueAtTime {
                subject, target_ms, ..
            } => {
                assert_eq!(subject, "isr/pr/42");
                assert_eq!(target_ms, (now - Duration::days(1)).timestamp_millis());
            }
            other => panic!("expected ValueAtTime, got {other:?}"),
        }

        let heard = plan_temporal_query("What changed since I last asked?", "jeryu", now, 0);
        assert!(matches!(heard, TemporalQueryPlan::SinceLastHeard { .. }));

        let big_items: Vec<String> = (0..200)
            .map(|i| format!("Verified observation number {i} on staging rollout health check"))
            .collect();
        let pack = assemble_entity_context_pack("jeryu", &big_items, &big_items, &big_items, 999);
        assert!(estimate_tokens(&pack) <= MAX_ENTITY_CONTEXT_PACK_TOKENS);
    }
}
