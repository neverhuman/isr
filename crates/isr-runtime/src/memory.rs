//! Owner memory transitions and human review evidence.
use super::*;

impl RuntimeHandle {
    pub fn propose_memory(
        &self,
        text: &str,
        proposer: &str,
        turn_id: &str,
        user_explicit: bool,
    ) -> Result<String, String> {
        let (id, state, sid, cid, gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            let id = guard
                .memory
                .propose(MemoryKind::Fact, text, proposer, turn_id, user_explicit);
            let st = guard
                .memory
                .get(&id)
                .map(|m| m.state)
                .unwrap_or(MemoryPromotionState::Shadow);
            (
                id,
                st,
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        self.tape.append(
            sid,
            cid,
            Some(turn_id.to_owned()),
            gen,
            new_trace_id(),
            proposer,
            TapePayload::MemoryTransition {
                item_id: id.clone(),
                text: text.to_owned(),
                state,
                evidence_turn_ids: vec![turn_id.to_owned()],
                proposer: proposer.to_owned(),
            },
        )?;
        Ok(id)
    }

    pub fn promote_memory(&self, id: &str, actor: &str) -> Result<(), String> {
        let (text, evidence, sid, cid, gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard.memory.promote(id, actor)?;
            let entry = guard
                .memory
                .get(id)
                .ok_or_else(|| format!("memory '{id}' missing"))?;
            (
                entry.text.clone(),
                entry.evidence_turn_ids.clone(),
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        self.tape.append(
            sid,
            cid,
            None,
            gen,
            new_trace_id(),
            actor,
            TapePayload::MemoryTransition {
                item_id: id.to_owned(),
                text,
                state: MemoryPromotionState::Promoted,
                evidence_turn_ids: evidence,
                proposer: actor.to_owned(),
            },
        )?;
        Ok(())
    }

    pub fn quarantine_memory(&self, id: &str, actor: &str) -> Result<(), String> {
        let (text, evidence, sid, cid, gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard.memory.quarantine(id, actor)?;
            let entry = guard
                .memory
                .get(id)
                .ok_or_else(|| format!("memory '{id}' missing"))?;
            (
                entry.text.clone(),
                entry.evidence_turn_ids.clone(),
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        self.tape.append(
            sid,
            cid,
            None,
            gen,
            new_trace_id(),
            actor,
            TapePayload::MemoryTransition {
                item_id: id.to_owned(),
                text,
                state: MemoryPromotionState::Quarantined,
                evidence_turn_ids: evidence,
                proposer: actor.to_owned(),
            },
        )?;
        Ok(())
    }

    pub fn list_memories(&self) -> Result<Vec<MemoryEntry>, String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.memory.all().to_vec())
    }

    pub fn search_memory(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.memory.retrieve_facts(query, limit))
    }

    pub fn record_human_label(
        &self,
        target_turn_id: &str,
        decision: &str,
        edited_text: Option<String>,
        blind_pair_choice: Option<String>,
        actor: &str,
    ) -> Result<TapeEvent, String> {
        let (sid, cid, gen) = {
            let guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        self.tape.append(
            sid,
            cid,
            Some(target_turn_id.to_owned()),
            gen,
            new_trace_id(),
            actor,
            TapePayload::HumanLabel {
                target_turn_id: target_turn_id.to_owned(),
                decision: decision.to_owned(),
                edited_text,
                blind_pair_choice,
            },
        )
    }
}
