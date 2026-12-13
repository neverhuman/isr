//! Read-side projection over committed dialogue. Tape owns the evidence. We
//! never persist a second plaintext transcript or poll SQLite while listening.
use super::*;
use isr_core::{DeliveryEvidenceGrade, TurnOutcome};
use std::collections::VecDeque;

const TURN_LIMIT: usize = 256;
// Reflexes and rejected inputs can have no close event. Bound their lifetime.
const PENDING_LIMIT: usize = 32;

#[derive(Debug, Clone)]
pub struct SessionTurn {
    pub session_id: String,
    pub conversation_id: String,
    pub turn_id: String,
    pub input_seq: u64,
    pub closed_seq: u64,
    pub at: DateTime<Utc>,
    pub input: String,
    pub played: String,
    pub interrupted: bool,
}

#[derive(Default)]
pub(super) struct SessionWindow {
    private: bool,
    pending: VecDeque<SessionTurn>,
    closed: Arc<VecDeque<SessionTurn>>,
}

fn clean(text: &str) -> String {
    let text = text.trim();
    if matches!(text, "[private]" | "[redacted]" | "[BLANK_AUDIO]") {
        return String::new();
    }
    text.chars()
        .take(512)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

impl SessionWindow {
    pub(super) fn hydrate(&mut self, conn: &Connection) -> Result<(), String> {
        // Fetch only the indexed kinds we need from a bounded set of turns.
        // In particular, omit late ASR commits, reviews and model generations.
        let mut stmt = conn
            .prepare(
                "WITH recent AS (
                SELECT turn_id, session_id, conversation_id, seq
                FROM events t WHERE kind='turn.close' AND turn_id IS NOT NULL
                AND NOT EXISTS (SELECT 1 FROM tombstones WHERE target_id=t.turn_id)
                AND json_extract(raw_json, '$.payload.outcome') IN ('completed','interrupted')
                ORDER BY seq DESC LIMIT ?1
             )
             SELECT e.raw_json FROM recent r JOIN events e
               ON e.turn_id=r.turn_id AND e.session_id=r.session_id
               AND e.conversation_id=r.conversation_id AND e.seq<=r.seq
             WHERE e.kind IN ('input.typed','asr.endpoint','tts.played','turn.close')
             ORDER BY r.seq,e.seq",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([TURN_LIMIT], |row| row.get::<_, String>(0))
            .map_err(|e| e.to_string())?;
        let mut rebuilt = Self::default();
        for row in rows {
            let raw = row.map_err(|e| e.to_string())?;
            rebuilt.observe(&serde_json::from_str(&raw).map_err(|e| e.to_string())?);
        }
        self.closed = rebuilt.closed;
        Ok(())
    }

    pub(super) fn privacy(&mut self, enabled: bool) {
        self.private = enabled;
        self.pending.clear();
    }

    pub(super) fn forget(&mut self, id: &str) {
        self.pending.retain(|t| t.turn_id != id);
        Arc::make_mut(&mut self.closed).retain(|t| t.turn_id != id);
    }

    pub(super) fn observe(&mut self, event: &TapeEvent) {
        let Some(id) = event.turn_id.as_deref() else {
            return;
        };
        if self.private {
            return;
        }
        let same = |t: &SessionTurn| {
            t.turn_id == id
                && t.session_id == event.session_id
                && t.conversation_id == event.conversation_id
        };
        match &event.payload {
            TapePayload::InputTyped { text }
            | TapePayload::AsrEndpoint {
                raw_live_text: text,
                ..
            } => {
                // A bridged request or a host-authored turn can be present
                // on Tape without becoming an owner assertion.
                if matches!(event.src.as_str(), "isr-ws" | "isr-host")
                    || event.src.starts_with("mcp:")
                {
                    return;
                }
                let input = clean(text);
                if input.is_empty() || self.pending.iter().any(same) {
                    return;
                }
                if self.pending.len() == PENDING_LIMIT {
                    self.pending.pop_front();
                }
                self.pending.push_back(SessionTurn {
                    session_id: event.session_id.clone(),
                    conversation_id: event.conversation_id.clone(),
                    turn_id: id.into(),
                    input_seq: event.seq,
                    closed_seq: 0,
                    at: event.t_wall,
                    input,
                    played: String::new(),
                    interrupted: false,
                });
            }
            TapePayload::TtsPlayed {
                spoken_text,
                played_samples,
                evidence_grade,
                ..
            } if *played_samples > 0
                && matches!(
                    evidence_grade,
                    DeliveryEvidenceGrade::RenderedPcm
                        | DeliveryEvidenceGrade::EstimatedDevicePresentation
                        | DeliveryEvidenceGrade::ObservedLoopback
                ) =>
            {
                if let Some(t) = self.pending.iter_mut().find(|t| same(t)) {
                    t.played = clean(spoken_text);
                }
            }
            TapePayload::TurnClose { outcome, .. } => {
                let Some(mut t) = self
                    .pending
                    .iter()
                    .position(same)
                    .and_then(|i| self.pending.remove(i))
                else {
                    return;
                };
                if !matches!(outcome, TurnOutcome::Completed | TurnOutcome::Interrupted)
                    || self.closed.iter().any(same)
                {
                    return;
                }
                t.closed_seq = event.seq;
                t.interrupted = *outcome == TurnOutcome::Interrupted;
                let closed = Arc::make_mut(&mut self.closed);
                if closed.len() == TURN_LIMIT {
                    closed.pop_front();
                }
                closed.push_back(t);
            }
            _ => {}
        }
    }
}

impl TapeStore {
    /// Cheap immutable view. Consume immediately and discard on revision changes.
    /// The playback prefix is an estimate, never an assertion that a person heard it.
    pub fn session_turns(&self) -> Result<Arc<VecDeque<SessionTurn>>, String> {
        let window = self
            .sessions
            .lock()
            .map_err(|_| "session window poisoned")?;
        if window.private {
            return Ok(Arc::default());
        }
        Ok(Arc::clone(&window.closed))
    }
}

// A later prompt may quote this turn. Invalidate the copied prompt, not
// the independent input, time stamps, or recordings from that later turn.
pub(super) fn dependent_blobs(conn: &Connection, id: &str) -> Result<Vec<String>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT DISTINCT json_extract(p.raw_json,'$.payload.prompt_blob_sha256')
         FROM events m
         JOIN events p ON p.turn_id=m.turn_id AND p.kind='llm.request'
         JOIN json_each(m.raw_json,'$.payload.fact_ids') AS ref
         WHERE m.kind='memory.context' AND ref.value=?1",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([format!("session:{id}")], |row| row.get(0))
        .map_err(|e| e.to_string())?;
    rows.collect::<Result<_, _>>().map_err(|e| e.to_string())
}
