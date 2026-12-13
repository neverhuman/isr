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
        if text.trim().is_empty() {
            return Err("empty memory".into());
        }
        self.commit_memory(proposer, Some(turn_id.to_owned()), |memory| {
            Ok(memory.propose(MemoryKind::Fact, text, proposer, turn_id, user_explicit))
        })
    }

    pub fn promote_memory(&self, id: &str, actor: &str) -> Result<(), String> {
        self.commit_memory(actor, None, |memory| {
            memory.promote(id, actor)?;
            Ok(id.to_owned())
        })
        .map(|_| ())
    }

    pub fn quarantine_memory(&self, id: &str, actor: &str) -> Result<(), String> {
        self.commit_memory(actor, None, |memory| {
            memory.quarantine(id, actor)?;
            Ok(id.to_owned())
        })
        .map(|_| ())
    }

    fn commit_memory(
        &self,
        actor: &str,
        turn: Option<String>,
        change: impl FnOnce(&mut PromotionMemory) -> Result<String, String>,
    ) -> Result<String, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        let mut staged = guard.memory.clone();
        let id = change(&mut staged)?;
        let entry = staged
            .get(&id)
            .ok_or_else(|| format!("memory '{id}' missing"))?;
        self.tape.append(
            guard.session_id.clone(),
            guard.conversation_id.clone(),
            turn,
            guard.generation_id,
            new_trace_id(),
            actor,
            TapePayload::MemoryTransition {
                item_id: id.clone(),
                text: entry.text.clone(),
                state: entry.state,
                evidence_turn_ids: entry.evidence_turn_ids.clone(),
                proposer: actor.to_owned(),
            },
        )?;
        guard.memory = staged;
        Ok(id)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn config() -> (PathBuf, LayeredConfig) {
        let dir = std::env::temp_dir().join(format!("isr-memory-{}", Uuid::new_v4()));
        let mut cfg = LayeredConfig::default();
        cfg.paths.data_dir = dir.display().to_string();
        (dir, cfg)
    }

    #[test]
    fn pin_replays_in_order_and_forget_clears_it() {
        let (dir, cfg) = config();
        let start = || RuntimeHandle::start(cfg.clone(), PersonaConfig::default()).expect("start");
        let rt = start();
        let id = rt.propose_memory("blue", "user", "t1", true).expect("save");
        rt.promote_memory(&id, "user").expect("promote");
        let pin = |rt: &RuntimeHandle, pinned: Value| {
            rt.execute_action(
                "memory.pin",
                json!({"id": id, "pinned": pinned}),
                "user",
                Some(1),
                true,
                None,
            )
        };
        assert!(pin(&rt, json!("false")).is_err());
        assert!(!rt.list_memories().expect("memory fixture")[0].pinned);
        assert!(pin(&rt, json!(true)).expect("pin").ok);
        drop(rt);
        let rt = start();
        assert!(rt.list_memories().expect("memory fixture")[0].pinned);
        assert!(pin(&rt, json!(false)).expect("unpin").ok);
        drop(rt);
        let rt = start();
        assert!(!rt.list_memories().expect("memory fixture")[0].pinned);
        assert!(pin(&rt, json!(true)).expect("pin").ok);
        assert!(
            rt.execute_action(
                "memory.forget",
                json!({"id": id}),
                "user",
                Some(2),
                true,
                None
            )
            .expect("forget")
            .ok
        );
        drop(rt);
        let rt = start();
        let memories = rt.list_memories().expect("memory fixture");
        assert_eq!(memories[0].state, MemoryPromotionState::Expired);
        assert!(!memories[0].pinned);
        assert!(pin(&rt, json!(true)).is_err());
        drop(rt);
        std::fs::remove_dir_all(dir).expect("memory fixture");
    }

    #[test]
    fn failed_write_never_publishes_memory_or_reports_success() {
        let (dir, cfg) = config();
        let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).expect("memory fixture");
        let id = rt
            .propose_memory("blue", "user", "t1", true)
            .expect("memory fixture");
        let before = rt.list_memories().expect("memory fixture");
        let segment = dir.join("tape/tape-000000.jsonl");
        std::fs::rename(&segment, dir.join("saved.jsonl")).expect("memory fixture");
        std::fs::create_dir(&segment).expect("memory fixture");
        assert!(rt.propose_memory("green", "user", "t2", true).is_err());
        assert!(rt.promote_memory(&id, "user").is_err());
        assert!(rt.quarantine_memory(&id, "user").is_err());
        let error = rt
            .execute_action("memory.pin", json!({"id": id}), "user", Some(1), true, None)
            .expect_err("write blocked");
        assert!(error.contains("open segment"), "{error}");
        assert_eq!(rt.list_memories().expect("memory fixture"), before);
        drop(rt);
        std::fs::remove_dir_all(dir).expect("memory fixture");
    }

    #[test]
    fn malformed_legacy_tail_imports_no_prefix() {
        let (dir, cfg) = config();
        std::fs::create_dir_all(&dir).expect("memory fixture");
        std::fs::write(
            dir.join("memory.json"),
            br#"{"schema":"isr.memory/v1","facts":[{"fact":"blue"},{}]}"#,
        )
        .expect("memory fixture");
        assert!(RuntimeHandle::start(cfg, PersonaConfig::default()).is_err());
        let tape = TapeStore::open(&dir).expect("memory fixture");
        assert!(tape
            .list_memory_transitions()
            .expect("memory fixture")
            .is_empty());
        assert!(!dir.join("memory-v1.imported").exists());
        drop(tape);
        std::fs::remove_dir_all(dir).expect("memory fixture");
    }
}
