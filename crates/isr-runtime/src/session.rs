//! Session recall is a read of committed local evidence. Neither the fast model
//! nor a proposed answer gets to promote a fact or attest that work finished.
use super::*;
use isr_core::{ConfirmTier, LatencyClass, SideEffectClass, VoiceCard, TOOLCARD_SCHEMA_VERSION};
use isr_tape::SessionTurn;
use std::collections::VecDeque;

mod prompt;
mod recall;
pub(super) use prompt::dialogue;
pub use recall::is_session_query;

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct SessionAnswer {
    pub spoken: String,
    pub session_id: String,
    pub kind: String,
    pub turn_ids: Vec<String>,
    pub source_seqs: Vec<u64>,
}

pub(super) fn spec() -> ToolSpec {
    ToolSpec {
        name: "session.recall".into(),
        server: "builtin".into(),
        description: "Read the owner's session summary, focus, decisions or open items.".into(),
        input_schema: json!({"type":"object","properties":{"query":{"type":"string","maxLength":256}},"required":["query"],"additionalProperties":false}),
        card: VoiceCard {
            schema: TOOLCARD_SCHEMA_VERSION.into(),
            tool: "session.recall".into(),
            speakable: "review this or the previous session".into(),
            latency_class: LatencyClass::Instant,
            side_effect: SideEffectClass::Read,
            confirm: ConfirmTier::None,
            interruptible: true,
            filler: vec![],
            result_say: None,
            state_writes: vec![],
            examples: vec![],
            enabled_when: "awake".into(),
        },
    }
}

impl RuntimeState {
    pub(super) fn clear_dialogue(&mut self) {
        self.assist = None;
        self.last_spoken_text.clear();
        self.last_unspoken_text.clear();
    }
}

impl RuntimeHandle {
    /// A new session is a durable boundary. A new conversation only resets
    /// prompt history within the same session.
    pub fn rotate_session(&self) -> Result<(String, String, u64), String> {
        let mut g = self.state.lock().map_err(|_| "runtime lock")?;
        let sid = format!("s_{}", Uuid::new_v4().simple());
        let cid = format!("c_{}", Uuid::new_v4().simple());
        let gen = g.generation_id + 1;
        self.tape.append(
            &sid,
            &cid,
            None,
            gen,
            new_trace_id(),
            "isr-runtime",
            TapePayload::SessionStart {
                isr_git_sha: env!("CARGO_PKG_VERSION").to_owned(),
                jsr_rev: JSR_PIN_REV.to_owned(),
                xsr_rev: XSR_PIN_REV.to_owned(),
                config_sha256: g.cfg.config_sha256()?,
                persona_id: g.persona.name.clone(),
                mic_label: "runtime".to_owned(),
                sink_label: "runtime".to_owned(),
            },
        )?;
        g.session_id = sid.clone();
        g.conversation_id = cid.clone();
        g.generation_id = gen;
        g.decision_epoch += 1;
        g.lease_holder = None;
        g.clear_dialogue();
        Ok((sid, cid, gen))
    }

    /// Trusted in-process read. Callers exposing it externally must establish
    /// local owner authorization. Never infer authorization from a transcript.
    pub fn session_recall(&self, query: &str) -> Result<Option<SessionAnswer>, String> {
        let g = self.state.lock().map_err(|_| "runtime lock")?;
        self.read_session(&g, query)
    }

    fn read_session(&self, g: &RuntimeState, query: &str) -> Result<Option<SessionAnswer>, String> {
        if g.private_mode {
            return Ok(is_session_query(query).then(|| SessionAnswer {
                session_id: String::new(),
                kind: "private".into(),
                spoken: "Session recall is paused in private mode.".into(),
                turn_ids: vec![],
                source_seqs: vec![],
            }));
        }
        let rev = self.tape.turn_revisions().1;
        let turns = self.tape.session_turns()?;
        let answer = recall::answer(query, &g.session_id, &turns);
        if rev != self.tape.turn_revisions().1 {
            return Err("Session changed during recall. Please try again.".into());
        }
        Ok(answer)
    }

    pub(super) fn session_tool(
        &self,
        args: &Value,
        actor: &str,
        approved: bool,
    ) -> Result<ActionReceipt, String> {
        if !approved
            && !matches!(
                actor,
                "user" | "user_typed" | "tui_key" | "user_voice" | "owner" | "cli_do"
            )
        {
            return Err("Session recall requires the local owner.".into());
        }
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .filter(|_| args.as_object().is_some_and(|obj| obj.len() == 1))
            .ok_or("Supply a single session query.")?;
        let g = self.state.lock().map_err(|_| "runtime lock")?;
        let spec = g
            .tools
            .get("session.recall")
            .ok_or("Session recall is unavailable.")?;
        if !g.tools.is_pin_valid("session.recall")
            || !matches!(
                evaluate_policy(&PolicyInput {
                    spec,
                    args,
                    tainted: false,
                    cited_utterance_seq: None,
                    owner_channel_approved: approved,
                    asr_confidence: None,
                    safety_read_only: g.safety_read_only,
                }),
                PolicyDecision::Allow
            )
        {
            return Err("Session recall is unavailable.".into());
        }
        let answer = self
            .read_session(&g, query)?
            .ok_or("Use a supported session question.")?;
        Ok(ActionReceipt {
            ok: answer.kind != "private",
            tool_name: "session.recall".into(),
            spoken_summary: answer.spoken.clone(),
            undo_token: None,
            ui_card: None,
            state_rev: g.world.state_rev(),
            pending_approval_id: None,
            data: json!(answer),
        })
    }
}
