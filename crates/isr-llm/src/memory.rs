//! Compact local JSON memory store (`~/.local/share/isr/memory.json`) for durable user facts
//! & preferences injected into the fast model's tight system prompt budget.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryFact {
    pub fact: String,
    pub added_at_utc: DateTime<Utc>,
    pub source: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct MemoryFile {
    schema: String,
    facts: Vec<MemoryFact>,
}

#[derive(Debug, Clone)]
pub struct MemoryStore {
    path: PathBuf,
    facts: Vec<MemoryFact>,
}

impl MemoryStore {
    pub fn load_or_create(path: PathBuf) -> Self {
        let facts = if path.is_file() {
            std::fs::read_to_string(&path)
                .ok()
                .and_then(|raw| serde_json::from_str::<MemoryFile>(&raw).ok())
                .map(|mf| mf.facts)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        Self { path, facts }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn all_facts(&self) -> &[MemoryFact] {
        &self.facts
    }

    /// Add a durable fact (case-insensitive deduplication) and persist atomically to disk.
    pub fn add_fact(&mut self, fact: impl Into<String>, source: impl Into<String>) -> bool {
        let clean = fact.into().trim().to_owned();
        if clean.is_empty() {
            return false;
        }
        let norm = clean.to_ascii_lowercase();
        if self
            .facts
            .iter()
            .any(|f| f.fact.to_ascii_lowercase() == norm)
        {
            return false;
        }
        self.facts.push(MemoryFact {
            fact: clean,
            added_at_utc: Utc::now(),
            source: source.into(),
        });
        // Bound memory store to most recent 200 durable facts.
        if self.facts.len() > 200 {
            let excess = self.facts.len() - 200;
            self.facts.drain(0..excess);
        }
        let _ = self.save();
        true
    }

    pub fn save(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let payload = MemoryFile {
            schema: "isr.memory/v1".to_owned(),
            facts: self.facts.clone(),
        };
        let json = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, json)
            .map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &self.path)
            .map_err(|e| format!("failed to rename memory store: {e}"))?;
        Ok(())
    }

    /// Retrieve top-K relevant facts by token overlap + recency bias (keeps fast-path prompt tiny).
    pub fn retrieve(&self, query: &str, max_k: usize) -> Vec<String> {
        if self.facts.is_empty() || max_k == 0 {
            return Vec::new();
        }
        let q_tokens: HashSet<String> = tokenize(query);
        let n = self.facts.len();
        let mut scored: Vec<(f32, usize)> = self
            .facts
            .iter()
            .enumerate()
            .filter_map(|(idx, mf)| {
                let f_tokens = tokenize(&mf.fact);
                let overlap = q_tokens.intersection(&f_tokens).count() as f32;
                let recency = (idx + 1) as f32 / (n as f32 + 1.0);
                let score = overlap * 3.0 + recency;
                (overlap > 0.).then_some((score, idx))
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(max_k)
            .map(|(_, idx)| self.facts[idx].fact.clone())
            .collect()
    }
}

fn tokenize(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(|w| w.to_ascii_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_store_deduplicates_persists_and_retrieves() {
        let dir = std::env::temp_dir().join(format!("isr-mem-test-{}", std::process::id()));
        let path = dir.join("memory.json");
        let _ = std::fs::remove_dir_all(&dir);

        let mut store = MemoryStore::load_or_create(path.clone());
        assert!(store.add_fact("User lives in San Francisco", "teacher"));
        assert!(!store.add_fact("user lives in san francisco", "teacher"));
        assert!(store.add_fact("User prefers concise spoken answers", "teacher"));
        assert!(store.add_fact("User works on Rust speech engines", "teacher"));

        let reloaded = MemoryStore::load_or_create(path);
        assert_eq!(reloaded.all_facts().len(), 3);
        let top = reloaded.retrieve("How is the weather in San Francisco?", 2);
        assert_eq!(top[0], "User lives in San Francisco");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
