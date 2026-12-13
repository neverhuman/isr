//! Event-sourced Facts & behavioural Lessons with JMCP promotion states
//! (`shadow -> proposed -> promoted | expired | quarantined`, Master Spec §11)
//! plus deterministic Tape hydration, pinning, forgetting, and explainability.

pub mod planner;
pub use planner::{
    assemble_entity_context_pack, format_unknown_history, plan_temporal_query, TemporalQueryPlan,
    MAX_ENTITY_CONTEXT_PACK_TOKENS,
};

use chrono::{DateTime, Utc};
use isr_core::MemoryPromotionState;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    Fact,
    Lesson,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: String,
    pub kind: MemoryKind,
    pub text: String,
    pub state: MemoryPromotionState,
    pub proposer: String,
    pub promoter: Option<String>,
    pub evidence_turn_ids: Vec<String>,
    pub counterexample_turn_ids: Vec<String>,
    pub pinned: bool,
    pub hits: u32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Default, Clone)]
pub struct PromotionMemory {
    entries: Vec<MemoryEntry>,
}

impl PromotionMemory {
    pub fn new() -> Self {
        Self::default()
    }

    /// Propose a user-stated fact (`Proposed`) or critic-inferred fact/lesson (`Shadow`).
    /// Never promotes directly without evidence or owner confirmation (fixes D9).
    pub fn propose(
        &mut self,
        kind: MemoryKind,
        text: impl Into<String>,
        proposer: impl Into<String>,
        evidence_turn_id: impl Into<String>,
        user_explicit: bool,
    ) -> String {
        let clean = text.into().trim().to_owned();
        let turn = evidence_turn_id.into();
        let now = Utc::now();
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.kind == kind && e.text.eq_ignore_ascii_case(&clean))
        {
            if !existing.evidence_turn_ids.contains(&turn) {
                existing.evidence_turn_ids.push(turn);
            }
            if existing.state == MemoryPromotionState::Shadow
                && existing.evidence_turn_ids.len() >= 2
            {
                existing.state = MemoryPromotionState::Proposed;
            }
            existing.updated_at = now;
            return existing.id.clone();
        }

        let id = format!(
            "{}_{}",
            if kind == MemoryKind::Fact {
                "mem"
            } else {
                "les"
            },
            Uuid::new_v4().simple()
        );
        let initial_state = if user_explicit {
            MemoryPromotionState::Proposed
        } else {
            MemoryPromotionState::Shadow
        };
        self.entries.push(MemoryEntry {
            id: id.clone(),
            kind,
            text: clean,
            state: initial_state,
            proposer: proposer.into(),
            promoter: None,
            evidence_turn_ids: vec![turn],
            counterexample_turn_ids: Vec::new(),
            pinned: false,
            hits: 0,
            created_at: now,
            updated_at: now,
        });
        id
    }

    /// Deterministically replay a `TapePayload::MemoryTransition` during startup hydration.
    pub fn replay_transition(
        &mut self,
        item_id: &str,
        text: &str,
        state: MemoryPromotionState,
        evidence_turn_ids: &[String],
        proposer: &str,
        at: DateTime<Utc>,
    ) {
        if let Some(existing) = self.entries.iter_mut().find(|e| e.id == item_id) {
            if !text.trim().is_empty() && text != "[private]" && text != "[redacted]" {
                existing.text = text.trim().to_owned();
            }
            existing.state = state;
            if state == MemoryPromotionState::Expired {
                existing.pinned = false;
            }
            for ev_id in evidence_turn_ids {
                if !existing.evidence_turn_ids.contains(ev_id) {
                    existing.evidence_turn_ids.push(ev_id.clone());
                }
            }
            if state == MemoryPromotionState::Promoted {
                existing.promoter = Some(proposer.to_owned());
            }
            existing.updated_at = at;
            return;
        }
        let kind = if item_id.starts_with("les_") {
            MemoryKind::Lesson
        } else {
            MemoryKind::Fact
        };
        self.entries.push(MemoryEntry {
            id: item_id.to_owned(),
            kind,
            text: text.trim().to_owned(),
            state,
            proposer: proposer.to_owned(),
            promoter: (state == MemoryPromotionState::Promoted).then(|| proposer.to_owned()),
            evidence_turn_ids: evidence_turn_ids.to_vec(),
            counterexample_turn_ids: Vec::new(),
            pinned: false,
            hits: 0,
            created_at: at,
            updated_at: at,
        });
    }

    pub fn promote(&mut self, id: &str, promoter: impl Into<String>) -> Result<(), String> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or_else(|| format!("memory entry '{id}' not found"))?;
        entry.state = MemoryPromotionState::Promoted;
        entry.promoter = Some(promoter.into());
        entry.updated_at = Utc::now();
        Ok(())
    }

    pub fn quarantine(
        &mut self,
        id: &str,
        counterexample_turn_id: impl Into<String>,
    ) -> Result<(), String> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or_else(|| format!("memory entry '{id}' not found"))?;
        entry.state = MemoryPromotionState::Quarantined;
        entry
            .counterexample_turn_ids
            .push(counterexample_turn_id.into());
        entry.updated_at = Utc::now();
        Ok(())
    }

    pub fn set_pinned(&mut self, id: &str, pinned: bool) -> Result<(), String> {
        self.replay_pin(id, pinned, Utc::now())
    }

    pub fn replay_pin(&mut self, id: &str, pinned: bool, at: DateTime<Utc>) -> Result<(), String> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or_else(|| format!("memory entry '{id}' not found"))?;
        if entry.state == MemoryPromotionState::Expired {
            return Err("cannot pin expired memory".into());
        }
        entry.pinned = pinned;
        entry.updated_at = at;
        Ok(())
    }

    pub fn forget(&mut self, id: &str) -> Result<MemoryEntry, String> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or_else(|| format!("memory entry '{id}' not found"))?;
        entry.state = MemoryPromotionState::Expired;
        entry.pinned = false;
        entry.updated_at = Utc::now();
        Ok(entry.clone())
    }

    pub fn get(&self, id: &str) -> Option<&MemoryEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    pub fn find_by_text(&self, query: &str) -> Vec<&MemoryEntry> {
        let low = query.trim().to_ascii_lowercase();
        if low.is_empty() {
            return Vec::new();
        }
        self.entries
            .iter()
            .filter(|e| {
                e.state != MemoryPromotionState::Expired
                    && e.text.to_ascii_lowercase().contains(&low)
            })
            .collect()
    }

    pub fn explain(&self, id: &str) -> Option<String> {
        let e = self.get(id)?;
        let kind = match e.kind {
            MemoryKind::Fact => "fact",
            MemoryKind::Lesson => "lesson",
        };
        let promoter = e.promoter.as_deref().unwrap_or("unpromoted");
        let evidence = if e.evidence_turn_ids.is_empty() {
            "none".to_owned()
        } else {
            e.evidence_turn_ids.join(", ")
        };
        Some(format!(
            "{kind} '{}' is {:?} (proposed by {}, promoter: {}, hits: {}, pinned: {}, evidence turns: {}).",
            e.text, e.state, e.proposer, promoter, e.hits, e.pinned, evidence
        ))
    }

    pub fn all(&self) -> &[MemoryEntry] {
        &self.entries
    }

    pub fn promoted_lessons(&self) -> Vec<&MemoryEntry> {
        self.entries
            .iter()
            .filter(|e| e.kind == MemoryKind::Lesson && e.state == MemoryPromotionState::Promoted)
            .collect()
    }

    /// Retrieve top-K promoted (and pinned) facts for a user utterance.
    pub fn retrieve_facts(&mut self, query: &str, k: usize) -> Vec<MemoryEntry> {
        let q_terms: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .map(str::to_ascii_lowercase)
            .filter(|w| w.len() >= 3)
            .collect();

        let mut scored: Vec<(usize, f32)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.kind == MemoryKind::Fact && e.state == MemoryPromotionState::Promoted
            })
            .filter_map(|(idx, e)| {
                let low = e.text.to_ascii_lowercase();
                let overlap = low
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|t| q_terms.iter().any(|s| s == t))
                    .count() as f32;
                if overlap == 0. {
                    return None;
                }
                let pin_bonus = if e.pinned { 10.0 } else { 0.0 };
                let hit_bonus = (e.hits as f32).min(5.0) * 0.2;
                Some((idx, pin_bonus + overlap * 2.0 + hit_bonus))
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut out = Vec::new();
        for (idx, _) in scored.into_iter().take(k) {
            self.entries[idx].hits = self.entries[idx].hits.saturating_add(1);
            out.push(self.entries[idx].clone());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critic_proposal_starts_shadow_and_requires_promotion() {
        let mut mem = PromotionMemory::new();
        let id = mem.propose(
            MemoryKind::Lesson,
            "Lead status answers with what changed.",
            "critic",
            "t1",
            false,
        );
        assert!(mem.promoted_lessons().is_empty());
        assert_eq!(mem.all()[0].state, MemoryPromotionState::Shadow);

        // Second independent turn moves it to Proposed.
        mem.propose(
            MemoryKind::Lesson,
            "Lead status answers with what changed.",
            "critic",
            "t2",
            false,
        );
        assert_eq!(mem.all()[0].state, MemoryPromotionState::Proposed);

        mem.promote(&id, "owner").expect("promote");
        assert_eq!(mem.promoted_lessons().len(), 1);
        assert!(mem.explain(&id).expect("explain").contains("t1, t2"));

        mem.quarantine(&id, "t9").expect("quarantine");
        assert!(mem.promoted_lessons().is_empty());
        assert_eq!(mem.all()[0].state, MemoryPromotionState::Quarantined);
    }

    #[test]
    fn replay_pin_and_forget_roundtrip() {
        let mut mem = PromotionMemory::new();
        let now = Utc::now();
        mem.replay_transition(
            "mem_abc",
            "Owner prefers concise metric units.",
            MemoryPromotionState::Promoted,
            &["t10".into()],
            "owner",
            now,
        );
        mem.set_pinned("mem_abc", true).expect("pin");
        let found = mem.retrieve_facts("units", 4);
        assert_eq!(found.len(), 1);
        assert!(found[0].pinned);

        let before = mem.all()[0].hits;
        assert!(mem.retrieve_facts("nit checkout", 4).is_empty());
        assert_eq!(mem.all()[0].hits, before);
        mem.forget("mem_abc").expect("forget");
        assert!(mem.retrieve_facts("units", 4).is_empty());
    }
}
