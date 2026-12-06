//! Typed path-addressed World State tree (the *known* lane) + salience-ranked <=200-token digest
//! compiler (`isr-state`, Master Spec §10).

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use isr_core::{sha256_hex, AttentionLevel};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateLeaf {
    pub path: String,
    pub value: serde_json::Value,
    pub updated_at: DateTime<Utc>,
    pub source: String,
    pub ttl_ms: Option<u64>,
    pub priority: AttentionLevel,
    pub say_template: Option<String>,
}

impl StateLeaf {
    pub fn is_stale(&self, now: DateTime<Utc>) -> bool {
        let Some(ttl) = self.ttl_ms else {
            return false;
        };
        let age_ms = now
            .signed_duration_since(self.updated_at)
            .num_milliseconds()
            .max(0) as u64;
        age_ms > ttl
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledStateDigest {
    /// Slow pinned state placed in stable PromptCompiler slot `[4]`.
    pub slow_pinned: String,
    /// Per-turn changed/relevant state placed in volatile PromptCompiler slot `[6]`.
    pub volatile_delta: String,
    /// Deterministic SHA-256 of the combined digest recorded on `llm.request`.
    pub digest_sha256: String,
}

#[derive(Debug, Default, Clone)]
pub struct WorldStateTree {
    leaves: BTreeMap<String, StateLeaf>,
}

impl WorldStateTree {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put(&mut self, leaf: StateLeaf) {
        self.leaves.insert(leaf.path.clone(), leaf);
    }

    pub fn remove(&mut self, path: &str) -> Option<StateLeaf> {
        self.leaves.remove(path)
    }

    pub fn get(&self, path: &str) -> Option<&StateLeaf> {
        self.leaves.get(path)
    }

    pub fn len(&self) -> usize {
        self.leaves.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    /// Prefix query backing the `state.query` overflow tool (§10.3).
    pub fn query_prefix(&self, prefix: &str) -> Vec<&StateLeaf> {
        self.leaves
            .values()
            .filter(|leaf| prefix.is_empty() || leaf.path.starts_with(prefix))
            .collect()
    }

    pub fn snapshot_map(&self) -> BTreeMap<String, serde_json::Value> {
        self.leaves
            .iter()
            .map(|(k, v)| (k.clone(), v.value.clone()))
            .collect()
    }

    /// Compile a token-budgeted (default <= 200 tokens ~= 800 chars), salience-ranked digest
    /// separated into slow pinned leaves and volatile turn-relevant deltas.
    pub fn compile_digest(
        &self,
        utterance: &str,
        now: DateTime<Utc>,
        pins: &[String],
        max_tokens: usize,
    ) -> CompiledStateDigest {
        let char_budget = max_tokens.max(32) * 4;
        let query_terms: Vec<String> = utterance
            .split(|c: char| !c.is_alphanumeric())
            .map(str::to_ascii_lowercase)
            .filter(|w| w.len() >= 3)
            .collect();

        let mut pinned_lines = Vec::new();
        let mut ranked_volatile: Vec<(f32, String)> = Vec::new();

        for leaf in self.leaves.values() {
            let stale_tag = if leaf.is_stale(now) { " [stale]" } else { "" };
            let formatted = format!(
                "{} = {}{}",
                leaf.path,
                compact_value(&leaf.value),
                stale_tag
            );
            if matches_pin(&leaf.path, pins) {
                pinned_lines.push(formatted);
                continue;
            }
            let prio_w = match leaf.priority {
                AttentionLevel::Page => 5.0_f32,
                AttentionLevel::Warn => 3.0_f32,
                AttentionLevel::Info => 1.0_f32,
            };
            let age_s = now
                .signed_duration_since(leaf.updated_at)
                .num_seconds()
                .max(0) as f32;
            let recency_w = 1.0 / (1.0 + age_s / 60.0);
            let hay = format!("{} {}", leaf.path, formatted).to_ascii_lowercase();
            let hits = query_terms
                .iter()
                .filter(|t| hay.contains(t.as_str()))
                .count() as f32;
            let relevance_w = 1.0 + hits * 2.5;
            ranked_volatile.push((prio_w * recency_w * relevance_w, formatted));
        }

        ranked_volatile.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let slow_pinned = join_within_budget(&pinned_lines, char_budget / 2);
        let volatile_strs: Vec<String> = ranked_volatile.into_iter().map(|(_, s)| s).collect();
        let volatile_delta = join_within_budget(&volatile_strs, char_budget / 2);

        let combined = format!("{slow_pinned}\n---\n{volatile_delta}");
        let digest_sha256 = sha256_hex(combined.as_bytes());
        CompiledStateDigest {
            slow_pinned,
            volatile_delta,
            digest_sha256,
        }
    }
}

fn matches_pin(path: &str, pins: &[String]) -> bool {
    pins.iter().any(|pat| {
        if let Some(prefix) = pat.strip_suffix('*') {
            path.starts_with(prefix)
        } else {
            path == pat
        }
    })
}

fn compact_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn join_within_budget(lines: &[String], max_chars: usize) -> String {
    let mut out = String::new();
    for line in lines {
        let extra = if out.is_empty() {
            line.len()
        } else {
            line.len() + 3
        };
        if out.len() + extra > max_chars {
            break;
        }
        if !out.is_empty() {
            out.push_str(" · ");
        }
        out.push_str(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    #[test]
    fn salience_digest_ranks_relevant_and_pinned_within_budget() {
        let now = Utc::now();
        let mut tree = WorldStateTree::new();
        tree.put(StateLeaf {
            path: "jmcp/approvals/deploy".into(),
            value: serde_json::json!("awaiting_approval"),
            updated_at: now,
            source: "mcp:jmcp".into(),
            ttl_ms: None,
            priority: AttentionLevel::Warn,
            say_template: None,
        });
        tree.put(StateLeaf {
            path: "fleet/xbabe2/run".into(),
            value: serde_json::json!("417/600 running"),
            updated_at: now - Duration::seconds(2),
            source: "mcp:fleet".into(),
            ttl_ms: Some(3000),
            priority: AttentionLevel::Info,
            say_template: None,
        });
        tree.put(StateLeaf {
            path: "weather/stale".into(),
            value: serde_json::json!("72F"),
            updated_at: now - Duration::seconds(120),
            source: "mcp:weather".into(),
            ttl_ms: Some(5000),
            priority: AttentionLevel::Info,
            say_template: None,
        });

        let d1 = tree.compile_digest(
            "How's the run on xbabe2?",
            now,
            &["jmcp/approvals/*".into()],
            200,
        );
        let d2 = tree.compile_digest(
            "How's the run on xbabe2?",
            now,
            &["jmcp/approvals/*".into()],
            200,
        );
        assert_eq!(d1.digest_sha256, d2.digest_sha256);
        assert!(d1.slow_pinned.contains("jmcp/approvals/deploy"));
        assert!(d1.volatile_delta.starts_with("fleet/xbabe2/run"));
        assert!(d1.volatile_delta.contains("[stale]"));
    }
}
