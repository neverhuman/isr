//! Event-sourced Facts & behavioural Lessons with JMCP promotion states
//! (`shadow -> proposed -> promoted | expired | quarantined`, Master Spec §11).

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
            // Second independent observation promotes a Shadow critic proposal to Proposed.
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
            .map(|(idx, e)| {
                let low = e.text.to_ascii_lowercase();
                let overlap = q_terms.iter().filter(|t| low.contains(t.as_str())).count() as f32;
                let pin_bonus = if e.pinned { 10.0 } else { 0.0 };
                let hit_bonus = (e.hits as f32).min(5.0) * 0.2;
                (idx, pin_bonus + overlap * 2.0 + hit_bonus + 0.1)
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

        mem.quarantine(&id, "t9").expect("quarantine");
        assert!(mem.promoted_lessons().is_empty());
        assert_eq!(mem.all()[0].state, MemoryPromotionState::Quarantined);
    }
}
