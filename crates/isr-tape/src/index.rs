//! Rebuildable secondary temporal, FTS5, entity, heard-fact (L2), and verified
//! episode/timeline card (L3/L4) indexes strictly owned by `crates/isr-tape` (N3 / U3.2-U3.3).

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use isr_core::{TapeEvent, TapePayload};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::TapeStore;

pub(super) const INDEX_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS ev_time (
    seq INTEGER PRIMARY KEY,
    t_wall_ms INTEGER NOT NULL,
    lane TEXT NOT NULL,
    kind TEXT NOT NULL,
    turn_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_ev_time_t ON ev_time(t_wall_ms, seq);

CREATE TABLE IF NOT EXISTS leaf_history (
    path TEXT NOT NULL,
    seq INTEGER NOT NULL,
    t_wall_ms INTEGER NOT NULL,
    entity TEXT,
    value_json TEXT,
    value_num REAL,
    removed INTEGER NOT NULL DEFAULT 0,
    src TEXT NOT NULL,
    PRIMARY KEY (path, seq)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_leaf_history_entity_t ON leaf_history(entity, t_wall_ms);

CREATE VIRTUAL TABLE IF NOT EXISTS text_fts USING fts5(
    body,
    lane UNINDEXED,
    seq UNINDEXED,
    turn_id UNINDEXED,
    tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS ev_entity (
    entity TEXT NOT NULL,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    PRIMARY KEY (entity, seq, role)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS heard_fact (
    path TEXT NOT NULL,
    seq INTEGER NOT NULL,
    turn_id TEXT,
    leaf_ver INTEGER NOT NULL,
    value_hash TEXT NOT NULL,
    t_wall_ms INTEGER NOT NULL,
    PRIMARY KEY (path, seq)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS memory_card (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    level TEXT NOT NULL,
    entity TEXT NOT NULL,
    t_from_ms INTEGER NOT NULL,
    t_to_ms INTEGER NOT NULL,
    seq_from INTEGER NOT NULL,
    seq_to INTEGER NOT NULL,
    text TEXT NOT NULL,
    facts_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    state TEXT NOT NULL,
    model TEXT NOT NULL,
    created_ms INTEGER NOT NULL,
    superseded_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_card_entity_t ON memory_card(entity, t_from_ms);
"#;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeardFactRow {
    pub path: String,
    pub seq: u64,
    pub turn_id: Option<String>,
    pub leaf_ver: u64,
    pub value_hash: String,
    pub t_wall_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCardRecord {
    pub id: String,
    pub kind: String,  // "episode" | "timeline"
    pub level: String, // "turn" | "hour" | "day" | "week" | "month"
    pub entity: String,
    pub t_from_ms: i64,
    pub t_to_ms: i64,
    pub seq_from: u64,
    pub seq_to: u64,
    pub text: String,
    pub facts: Vec<String>,
    pub evidence: Vec<String>,
    pub state: String, // "draft" | "active" | "invalidated" | "superseded"
    pub model: String,
    pub created_ms: i64,
    pub superseded_by: Option<String>,
}

pub(super) fn clear_secondary(conn: &Connection) -> Result<(), String> {
    conn.execute_batch(
        "DELETE FROM ev_time;
         DELETE FROM leaf_history;
         DELETE FROM text_fts;
         DELETE FROM ev_entity;",
    )
    .map_err(|e| format!("clear secondary indexes: {e}"))
}

fn entity_from_path(path: &str) -> Option<String> {
    let mut parts = path.split('/');
    let head = parts.next()?;
    let second = parts.next()?;
    if matches!(
        head,
        "proj" | "project" | "host" | "fleet" | "forge" | "self"
    ) && !second.is_empty()
    {
        Some(format!("{head}/{second}"))
    } else {
        Some(head.to_owned())
    }
}

fn fts_body(payload: &TapePayload) -> Option<String> {
    match payload {
        TapePayload::AsrEndpoint { raw_live_text, .. } => Some(raw_live_text.clone()),
        TapePayload::AsrCommit { text, .. } | TapePayload::InputTyped { text } => {
            Some(text.clone())
        }
        TapePayload::TtsPlayed { spoken_text, .. } => Some(spoken_text.clone()),
        TapePayload::ToolResult { preview, .. } => Some(preview.clone()),
        TapePayload::MemoryTransition { text, .. } => Some(text.clone()),
        _ => None,
    }
}

pub(super) fn project_event(conn: &Connection, ev: &TapeEvent) -> Result<(), String> {
    let t_ms = ev.t_wall.timestamp_millis();
    let lane = format!("{:?}", ev.lane).to_ascii_lowercase();
    let kind = ev.payload.kind_name();
    conn.execute(
        "INSERT OR REPLACE INTO ev_time(seq, t_wall_ms, lane, kind, turn_id)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![ev.seq as i64, t_ms, lane, kind, ev.turn_id],
    )
    .map_err(|e| format!("index ev_time: {e}"))?;

    match &ev.payload {
        TapePayload::StateDelta {
            path,
            value,
            source,
            ..
        } => {
            let entity = entity_from_path(path);
            let value_json = serde_json::to_string(value).map_err(|e| e.to_string())?;
            let value_num = value.as_f64();
            conn.execute(
                "INSERT OR REPLACE INTO leaf_history(path, seq, t_wall_ms, entity, value_json, value_num, removed, src)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7)",
                params![path, ev.seq as i64, t_ms, entity, value_json, value_num, source],
            )
            .map_err(|e| format!("index leaf_history delta: {e}"))?;
            if let Some(ent) = entity {
                conn.execute(
                    "INSERT OR IGNORE INTO ev_entity(entity, seq, role) VALUES (?1, ?2, 'state_write')",
                    params![ent, ev.seq as i64],
                )
                .map_err(|e| format!("index ev_entity: {e}"))?;
            }
        }
        TapePayload::StateRemove { path, source } => {
            let entity = entity_from_path(path);
            conn.execute(
                "INSERT OR REPLACE INTO leaf_history(path, seq, t_wall_ms, entity, value_json, value_num, removed, src)
                 VALUES (?1, ?2, ?3, ?4, NULL, NULL, 1, ?5)",
                params![path, ev.seq as i64, t_ms, entity, source],
            )
            .map_err(|e| format!("index leaf_history remove: {e}"))?;
        }
        _ => {}
    }

    if let Some(body) = fts_body(&ev.payload) {
        let trimmed = body.trim();
        if !trimmed.is_empty() && trimmed != "[redacted]" && trimmed != "[private]" {
            conn.execute(
                "INSERT INTO text_fts(body, lane, seq, turn_id) VALUES (?1, ?2, ?3, ?4)",
                params![trimmed, lane, ev.seq as i64, ev.turn_id],
            )
            .map_err(|e| format!("index text_fts: {e}"))?;
        }
    }
    Ok(())
}

pub(super) fn cascade_redaction(conn: &Connection, turn_id: &str) -> Result<(), String> {
    conn.execute("DELETE FROM text_fts WHERE turn_id = ?1", params![turn_id])
        .map_err(|e| format!("cascade text_fts redact: {e}"))?;
    let pattern = format!("%\"{turn_id}\"%");
    conn.execute(
        "UPDATE memory_card SET state = 'invalidated' WHERE evidence_json LIKE ?1",
        params![pattern],
    )
    .map_err(|e| format!("cascade memory_card invalidate: {e}"))?;
    Ok(())
}

/// Deterministic check: every fact token in `facts` must appear in `evidence`
/// before a summary card may enter state `"active"` (U3.3).
pub fn verify_card_evidence(facts: &[String], evidence_corpus: &str) -> bool {
    let lower_corpus = evidence_corpus.to_ascii_lowercase();
    facts.iter().all(|fact| {
        let clean = fact.trim().to_ascii_lowercase();
        !clean.is_empty() && lower_corpus.contains(&clean)
    })
}

impl TapeStore {
    /// Confirm SQLite FTS5 compile option is active (N3 / F27).
    pub fn has_fts5(&self) -> Result<bool, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let mut stmt = guard
            .conn
            .prepare("PRAGMA compile_options")
            .map_err(|e| e.to_string())?;
        let mut rows = stmt.query([]).map_err(|e| e.to_string())?;
        while let Some(row) = rows.next().map_err(|e| e.to_string())? {
            let opt: String = row.get(0).map_err(|e| e.to_string())?;
            if opt.eq_ignore_ascii_case("ENABLE_FTS5") {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Resolve a wall-clock instant through `ev_time` and return the exact World State cut.
    pub fn state_at_time(&self, t_wall: DateTime<Utc>) -> Result<BTreeMap<String, Value>, String> {
        let t_ms = t_wall.timestamp_millis();
        let seq: Option<u64> = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| "tape store mutex poisoned".to_owned())?;
            guard
                .conn
                .query_row(
                    "SELECT seq FROM ev_time WHERE t_wall_ms <= ?1 ORDER BY t_wall_ms DESC, seq DESC LIMIT 1",
                    params![t_ms],
                    |r| r.get::<_, i64>(0),
                )
                .optional()
                .map_err(|e| e.to_string())?
                .map(|s| s.max(0) as u64)
        };
        match seq {
            Some(at_seq) if at_seq > 0 => self.state_at(at_seq),
            _ => Ok(BTreeMap::new()),
        }
    }

    /// Exact point-in-time leaf lookup via `leaf_history` respecting removals.
    pub fn leaf_value_at_time(
        &self,
        path: &str,
        t_wall: DateTime<Utc>,
    ) -> Result<Option<(Value, u64, i64)>, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let t_ms = t_wall.timestamp_millis();
        let row: Option<(Option<String>, i64, i64, i64)> = guard
            .conn
            .query_row(
                "SELECT value_json, seq, t_wall_ms, removed FROM leaf_history
                 WHERE path = ?1 AND t_wall_ms <= ?2
                 ORDER BY t_wall_ms DESC, seq DESC LIMIT 1",
                params![path, t_ms],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        match row {
            Some((Some(raw), seq, ts, 0)) => {
                let val: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
                Ok(Some((val, seq as u64, ts)))
            }
            _ => Ok(None),
        }
    }

    /// Witnessed leaf value transitions within `[t_from_ms, t_to_ms]`.
    pub fn leaf_changes_between(
        &self,
        path: &str,
        t_from_ms: i64,
        t_to_ms: i64,
    ) -> Result<Vec<(u64, i64, Option<Value>)>, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let mut stmt = guard
            .conn
            .prepare(
                "SELECT seq, t_wall_ms, value_json, removed FROM leaf_history
                 WHERE path = ?1 AND t_wall_ms >= ?2 AND t_wall_ms <= ?3
                 ORDER BY t_wall_ms ASC, seq ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![path, t_from_ms, t_to_ms], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            let (seq, ts, raw, removed) = row.map_err(|e| e.to_string())?;
            let val = if removed == 0 {
                raw.map(|s| serde_json::from_str(&s))
                    .transpose()
                    .map_err(|e| e.to_string())?
            } else {
                None
            };
            out.push((seq as u64, ts, val));
        }
        Ok(out)
    }

    /// Full-text search over heard, said, typed, and tool results via FTS5.
    pub fn search_text_fts(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<(u64, Option<String>, String)>, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        if guard.private_mode {
            return Ok(Vec::new());
        }
        let mut stmt = guard
            .conn
            .prepare(
                "SELECT seq, turn_id, body FROM text_fts WHERE text_fts MATCH ?1
                 ORDER BY seq DESC LIMIT ?2",
            )
            .map_err(|e| format!("fts prepare: {e}"))?;
        let rows = stmt
            .query_map(params![query, limit as i64], |r| {
                Ok((r.get::<_, i64>(0)? as u64, r.get(1)?, r.get(2)?))
            })
            .map_err(|e| format!("fts query: {e}"))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    /// Record a leaf version that was confirmed played to the user's ears (L2 ledger).
    pub fn record_heard_fact(
        &self,
        path: &str,
        seq: u64,
        turn_id: Option<&str>,
        leaf_ver: u64,
        value_hash: &str,
        t_wall_ms: i64,
    ) -> Result<(), String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        if guard.private_mode {
            return Ok(());
        }
        guard
            .conn
            .execute(
                "INSERT OR REPLACE INTO heard_fact(path, seq, turn_id, leaf_ver, value_hash, t_wall_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![path, seq as i64, turn_id, leaf_ver as i64, value_hash, t_wall_ms],
            )
            .map_err(|e| format!("record heard_fact: {e}"))?;
        Ok(())
    }

    pub fn last_heard_fact(&self, path: &str) -> Result<Option<HeardFactRow>, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        guard
            .conn
            .query_row(
                "SELECT path, seq, turn_id, leaf_ver, value_hash, t_wall_ms
                 FROM heard_fact WHERE path = ?1 ORDER BY seq DESC LIMIT 1",
                params![path],
                |r| {
                    Ok(HeardFactRow {
                        path: r.get(0)?,
                        seq: r.get::<_, i64>(1)? as u64,
                        turn_id: r.get(2)?,
                        leaf_ver: r.get::<_, i64>(3)? as u64,
                        value_hash: r.get(4)?,
                        t_wall_ms: r.get(5)?,
                    })
                },
            )
            .optional()
            .map_err(|e| e.to_string())
    }

    /// Store a verified L3/L4 memory card. A card cannot enter `"active"` unless
    /// every fact in `card.facts` is found in `evidence_corpus`. Optionally
    /// supersedes a prior card ID (`superseded_by`) without mutating history.
    pub fn upsert_verified_card(
        &self,
        card: &MemoryCardRecord,
        evidence_corpus: &str,
        supersedes_card_id: Option<&str>,
    ) -> Result<(), String> {
        if card.state == "active" && !verify_card_evidence(&card.facts, evidence_corpus) {
            return Err("card facts not verified against evidence".into());
        }
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let facts_json = serde_json::to_string(&card.facts).map_err(|e| e.to_string())?;
        let evidence_json = serde_json::to_string(&card.evidence).map_err(|e| e.to_string())?;
        guard
            .conn
            .execute(
                "INSERT OR REPLACE INTO memory_card
                 (id, kind, level, entity, t_from_ms, t_to_ms, seq_from, seq_to, text, facts_json, evidence_json, state, model, created_ms, superseded_by)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
                params![
                    card.id,
                    card.kind,
                    card.level,
                    card.entity,
                    card.t_from_ms,
                    card.t_to_ms,
                    card.seq_from as i64,
                    card.seq_to as i64,
                    card.text,
                    facts_json,
                    evidence_json,
                    card.state,
                    card.model,
                    card.created_ms,
                    card.superseded_by,
                ],
            )
            .map_err(|e| format!("upsert memory_card: {e}"))?;
        if let Some(old_id) = supersedes_card_id {
            guard
                .conn
                .execute(
                    "UPDATE memory_card SET state = 'superseded', superseded_by = ?1 WHERE id = ?2",
                    params![card.id, old_id],
                )
                .map_err(|e| format!("supersede memory_card: {e}"))?;
        }
        Ok(())
    }

    pub fn query_cards(
        &self,
        entity: Option<&str>,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryCardRecord>, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let mut stmt = guard
            .conn
            .prepare(
                "SELECT id, kind, level, entity, t_from_ms, t_to_ms, seq_from, seq_to, text, facts_json, evidence_json, state, model, created_ms, superseded_by
                 FROM memory_card
                 WHERE state = 'active'
                   AND (?1 IS NULL OR entity = ?1)
                   AND (?2 IS NULL OR kind = ?2)
                 ORDER BY t_to_ms DESC LIMIT ?3",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![entity, kind, limit as i64], |r| {
                let facts_raw: String = r.get(9)?;
                let ev_raw: String = r.get(10)?;
                Ok(MemoryCardRecord {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    level: r.get(2)?,
                    entity: r.get(3)?,
                    t_from_ms: r.get(4)?,
                    t_to_ms: r.get(5)?,
                    seq_from: r.get::<_, i64>(6)? as u64,
                    seq_to: r.get::<_, i64>(7)? as u64,
                    text: r.get(8)?,
                    facts: serde_json::from_str(&facts_raw).unwrap_or_default(),
                    evidence: serde_json::from_str(&ev_raw).unwrap_or_default(),
                    state: r.get(11)?,
                    model: r.get(12)?,
                    created_ms: r.get(13)?,
                    superseded_by: r.get(14)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }
}
