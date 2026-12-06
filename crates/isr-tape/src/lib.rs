//! The Tape (`isr.tape/v1`) — single-writer, hash-chained, 6-lane causal ledger,
//! content-addressed blob store, rebuildable SQLite WAL index, projections, and redaction.
//!
//! Jankurai boundary (`HLT-006` / `HLT-030`): `crates/isr-tape` is the SOLE owner of `rusqlite`
//! in the entire workspace.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use chrono::{DateTime, Utc};
use isr_core::{sha256_hex, DatasetEntry, TapeEvent, TapeLane, TapePayload, TurnView};
use rusqlite::{params, Connection};
use tokio::sync::broadcast;

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY,
    t_mono_ns INTEGER NOT NULL,
    t_wall TEXT NOT NULL,
    session_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    turn_id TEXT,
    generation_id INTEGER NOT NULL,
    lane TEXT NOT NULL,
    kind TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    src TEXT NOT NULL,
    prev_sha256 TEXT NOT NULL,
    entry_sha256 TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_turn ON events(turn_id, seq);
CREATE INDEX IF NOT EXISTS idx_events_conv ON events(conversation_id, seq);
CREATE INDEX IF NOT EXISTS idx_events_lane ON events(lane, seq);

CREATE TABLE IF NOT EXISTS tombstones (
    target_id TEXT PRIMARY KEY,
    target_kind TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS split_registry (
    conversation_id TEXT PRIMARY KEY,
    split TEXT NOT NULL,
    assigned_at TEXT NOT NULL
);
"#;

/// Exclusive single-writer lease on a Tape directory (ported from JSR `ultra-personal`).
pub struct WriterLease {
    lock_path: PathBuf,
}

impl WriterLease {
    pub fn acquire(tape_root: &Path) -> Result<Self, String> {
        fs::create_dir_all(tape_root)
            .map_err(|e| format!("create tape root {}: {e}", tape_root.display()))?;
        let lock_path = tape_root.join(".writer.lease");
        let open_lease = || {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
        };
        let mut f = match open_lease() {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if Self::reclaim_if_dead_pid(&lock_path) {
                    open_lease().map_err(|e2| {
                        format!(
                            "failed to acquire Tape WriterLease at {} after dead-pid cleanup: {e2}",
                            lock_path.display()
                        )
                    })?
                } else {
                    return Err(format!(
                        "failed to acquire Tape WriterLease at {} (another isrd running?): {e}",
                        lock_path.display()
                    ));
                }
            }
            Err(e) => {
                return Err(format!(
                    "failed to acquire Tape WriterLease at {}: {e}",
                    lock_path.display()
                ));
            }
        };
        let pid = std::process::id();
        let _ = writeln!(f, "pid={pid}\nacquired_utc={}", Utc::now().to_rfc3339());
        let _ = f.sync_data();
        Ok(Self { lock_path })
    }

    fn reclaim_if_dead_pid(lock_path: &Path) -> bool {
        let Ok(content) = fs::read_to_string(lock_path) else {
            return false;
        };
        let Some(pid) = content
            .lines()
            .find_map(|l| l.strip_prefix("pid="))
            .and_then(|v| v.trim().parse::<u32>().ok())
        else {
            return false;
        };
        // Never reclaim our own active process's lease.
        if pid == std::process::id() {
            return false;
        }
        #[cfg(unix)]
        let alive = std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        #[cfg(not(unix))]
        let alive = true;

        if alive {
            return false;
        }
        fs::remove_file(lock_path).is_ok()
    }
}

impl Drop for WriterLease {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

#[derive(Debug, Clone)]
pub struct TapeQuery {
    pub after_seq: Option<u64>,
    pub lane: Option<TapeLane>,
    pub conversation_id: Option<String>,
    pub turn_id: Option<String>,
    pub limit: usize,
}

impl Default for TapeQuery {
    fn default() -> Self {
        Self {
            after_seq: None,
            lane: None,
            conversation_id: None,
            turn_id: None,
            limit: 200,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChainVerification {
    pub total_events: usize,
    pub head_seq: u64,
    pub head_sha256: String,
    pub valid: bool,
}

struct TapeInner {
    root: PathBuf,
    segment_path: PathBuf,
    blobs_dir: PathBuf,
    conn: Connection,
    next_seq: u64,
    last_sha256: String,
    started_at: Instant,
    _lease: WriterLease,
}

/// Durable, hash-chained 6-lane Tape store with content-addressed blobs, rebuildable SQLite WAL
/// index, and live broadcast bus for TUI / MCP / ISR Studio subscribers.
#[derive(Clone)]
pub struct TapeStore {
    inner: Arc<Mutex<TapeInner>>,
    bus: broadcast::Sender<TapeEvent>,
}

impl TapeStore {
    pub fn open(data_dir: &Path) -> Result<Self, String> {
        let tape_dir = data_dir.join("tape");
        let blobs_dir = data_dir.join("blobs").join("sha256");
        fs::create_dir_all(&tape_dir).map_err(|e| format!("create tape dir: {e}"))?;
        fs::create_dir_all(&blobs_dir).map_err(|e| format!("create blobs dir: {e}"))?;

        let lease = WriterLease::acquire(&tape_dir)?;
        let segment_path = tape_dir.join("tape-000000.jsonl");
        let db_path = data_dir.join("index.sqlite");

        let conn = Connection::open(&db_path)
            .map_err(|e| format!("open sqlite {}: {e}", db_path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(|e| format!("set WAL: {e}"))?;
        conn.pragma_update(None, "synchronous", "NORMAL")
            .map_err(|e| format!("set synchronous: {e}"))?;
        conn.pragma_update(None, "busy_timeout", 5000_i64)
            .map_err(|e| format!("set busy_timeout: {e}"))?;
        conn.execute_batch(SCHEMA_SQL)
            .map_err(|e| format!("init tape sqlite schema: {e}"))?;
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at_ms) VALUES (?1, ?2)",
            params![1_i64, Utc::now().timestamp_millis()],
        )
        .map_err(|e| format!("record schema migration: {e}"))?;

        let (next_seq, last_sha256) = recover_head(&segment_path)?;
        let (bus, _) = broadcast::channel(512);

        Ok(Self {
            inner: Arc::new(Mutex::new(TapeInner {
                root: data_dir.to_path_buf(),
                segment_path,
                blobs_dir,
                conn,
                next_seq,
                last_sha256,
                started_at: Instant::now(),
                _lease: lease,
            })),
            bus,
        })
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TapeEvent> {
        self.bus.subscribe()
    }

    /// Store an arbitrary payload in the content-addressed blob store and return its `sha256` hex.
    pub fn put_blob(&self, bytes: &[u8]) -> Result<String, String> {
        let digest = sha256_hex(bytes);
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let subdir = guard.blobs_dir.join(&digest[..2]);
        fs::create_dir_all(&subdir).map_err(|e| format!("create blob subdir: {e}"))?;
        let path = subdir.join(&digest);
        if !path.exists() {
            let tmp = subdir.join(format!("{digest}.tmp"));
            fs::write(&tmp, bytes).map_err(|e| format!("write blob tmp: {e}"))?;
            fs::rename(&tmp, &path).map_err(|e| format!("rename blob: {e}"))?;
        }
        Ok(digest)
    }

    pub fn get_blob(&self, digest: &str) -> Result<Option<Vec<u8>>, String> {
        if digest.len() < 4 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid blob digest '{digest}'"));
        }
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let path = guard.blobs_dir.join(&digest[..2]).join(digest);
        if !path.is_file() {
            return Ok(None);
        }
        fs::read(&path)
            .map(Some)
            .map_err(|e| format!("read blob {digest}: {e}"))
    }

    /// Append a hash-chained event durably to the segment JSONL and WAL SQLite index, then publish
    /// to live bus subscribers.
    #[allow(clippy::too_many_arguments)]
    pub fn append(
        &self,
        session_id: impl Into<String>,
        conversation_id: impl Into<String>,
        turn_id: Option<String>,
        generation_id: u64,
        trace_id: impl Into<String>,
        src: impl Into<String>,
        payload: TapePayload,
    ) -> Result<TapeEvent, String> {
        let event = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| "tape store mutex poisoned".to_owned())?;
            let seq = guard.next_seq;
            let prev = guard.last_sha256.clone();
            let t_mono_ns = guard.started_at.elapsed().as_nanos() as u64;
            let t_wall = Utc::now();
            let ev = TapeEvent::seal(
                seq,
                prev,
                t_mono_ns,
                t_wall,
                session_id.into(),
                conversation_id.into(),
                turn_id,
                generation_id,
                trace_id.into(),
                src.into(),
                payload,
            )?;

            let line = serde_json::to_string(&ev).map_err(|e| format!("serialize event: {e}"))?;
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&guard.segment_path)
                .map_err(|e| format!("open segment: {e}"))?;
            writeln!(file, "{line}").map_err(|e| format!("write segment: {e}"))?;
            let force_sync = matches!(
                ev.payload,
                TapePayload::TurnClose { .. }
                    | TapePayload::ToolCall { .. }
                    | TapePayload::Consent { .. }
            );
            if force_sync {
                file.sync_data()
                    .map_err(|e| format!("fsync segment: {e}"))?;
            }

            index_event(&guard.conn, &ev, &line)?;
            guard.next_seq = seq + 1;
            guard.last_sha256 = ev.entry_sha256.clone();
            ev
        };

        let _ = self.bus.send(event.clone());
        Ok(event)
    }

    pub fn head_seq(&self) -> Result<u64, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        Ok(guard.next_seq.saturating_sub(1))
    }

    /// Walk the entire segment JSONL and verify dense sequence numbers and SHA-256 hash links.
    pub fn verify_chain(&self) -> Result<ChainVerification, String> {
        let segment_path = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| "tape store mutex poisoned".to_owned())?;
            guard.segment_path.clone()
        };
        verify_segment_file(&segment_path)
    }

    /// Delete and rebuild `index.sqlite` purely from the hash-chained Tape segments (Principle 1).
    pub fn rebuild_index(&self) -> Result<usize, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        guard
            .conn
            .execute("DELETE FROM events", [])
            .map_err(|e| format!("clear events table: {e}"))?;
        if !guard.segment_path.is_file() {
            return Ok(0);
        }
        let file = File::open(&guard.segment_path).map_err(|e| format!("open segment: {e}"))?;
        let mut count = 0usize;
        for line in BufReader::new(file).lines() {
            let line = line.map_err(|e| format!("read segment: {e}"))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let ev: TapeEvent =
                serde_json::from_str(trimmed).map_err(|e| format!("parse segment event: {e}"))?;
            if !ev.verify_hash()? {
                return Err(format!("hash mismatch at seq {}", ev.seq));
            }
            index_event(&guard.conn, &ev, trimmed)?;
            count += 1;
        }
        Ok(count)
    }

    pub fn query_events(&self, q: &TapeQuery) -> Result<Vec<TapeEvent>, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let mut sql = String::from("SELECT raw_json FROM events WHERE 1=1");
        let mut binds: Vec<rusqlite::types::Value> = Vec::new();
        if let Some(after) = q.after_seq {
            sql.push_str(" AND seq > ?");
            binds.push(rusqlite::types::Value::Integer(after as i64));
        }
        if let Some(lane) = q.lane {
            sql.push_str(" AND lane = ?");
            binds.push(rusqlite::types::Value::Text(lane_name(lane).to_owned()));
        }
        if let Some(conv) = &q.conversation_id {
            sql.push_str(" AND conversation_id = ?");
            binds.push(rusqlite::types::Value::Text(conv.clone()));
        }
        if let Some(tid) = &q.turn_id {
            sql.push_str(" AND turn_id = ?");
            binds.push(rusqlite::types::Value::Text(tid.clone()));
        }
        sql.push_str(" ORDER BY seq ASC LIMIT ?");
        binds.push(rusqlite::types::Value::Integer(q.limit.max(1) as i64));

        let mut stmt = guard
            .conn
            .prepare(&sql)
            .map_err(|e| format!("prepare query: {e}"))?;
        let rows = stmt
            .query_map(rusqlite::params_from_iter(binds.iter()), |row| {
                row.get::<_, String>(0)
            })
            .map_err(|e| format!("exec query: {e}"))?;
        let mut out = Vec::new();
        for row in rows {
            let raw = row.map_err(|e| format!("row error: {e}"))?;
            let ev: TapeEvent =
                serde_json::from_str(&raw).map_err(|e| format!("decode indexed event: {e}"))?;
            out.push(ev);
        }
        Ok(out)
    }

    pub fn project_turn(&self, turn_id: &str) -> Result<Option<TurnView>, String> {
        let events = self.query_events(&TapeQuery {
            turn_id: Some(turn_id.to_owned()),
            limit: 10_000,
            ..Default::default()
        })?;
        Ok(TurnView::project(turn_id, &events))
    }

    pub fn recent_turns(&self, limit: usize) -> Result<Vec<TurnView>, String> {
        let turn_ids = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| "tape store mutex poisoned".to_owned())?;
            let mut stmt = guard
                .conn
                .prepare(
                    "SELECT turn_id FROM events WHERE turn_id IS NOT NULL \
                     GROUP BY turn_id ORDER BY MAX(seq) DESC LIMIT ?1",
                )
                .map_err(|e| format!("prepare recent_turns: {e}"))?;
            let rows = stmt
                .query_map(params![limit.max(1) as i64], |r| r.get::<_, String>(0))
                .map_err(|e| format!("query recent_turns: {e}"))?;
            let mut ids = Vec::new();
            for r in rows {
                ids.push(r.map_err(|e| format!("turn id row: {e}"))?);
            }
            ids
        };
        let mut views = Vec::with_capacity(turn_ids.len());
        for tid in turn_ids {
            if let Some(v) = self.project_turn(&tid)? {
                views.push(v);
            }
        }
        Ok(views)
    }

    /// Reconstruct exact World State leaf map at sequence `at_seq` (`StateAt(seq)` projection).
    pub fn state_at(&self, at_seq: u64) -> Result<BTreeMap<String, serde_json::Value>, String> {
        let events = self.query_events(&TapeQuery {
            lane: Some(TapeLane::Known),
            limit: 100_000,
            ..Default::default()
        })?;
        let mut state = BTreeMap::new();
        for ev in events {
            if ev.seq > at_seq {
                break;
            }
            match ev.payload {
                TapePayload::StateSnapshot { blob_sha256, .. } => {
                    if let Some(bytes) = self.get_blob(&blob_sha256)? {
                        if let Ok(map) =
                            serde_json::from_slice::<BTreeMap<String, serde_json::Value>>(&bytes)
                        {
                            state = map;
                        }
                    }
                }
                TapePayload::StateDelta { path, value, .. } => {
                    state.insert(path, value);
                }
                _ => {}
            }
        }
        Ok(state)
    }

    /// Tombstone a turn and delete its content-addressed blobs while keeping the Tape hash chain
    /// intact (`isr tape redact --turn <id>`).
    pub fn redact_turn(&self, turn_id: &str, reason: &str) -> Result<usize, String> {
        let events = self.query_events(&TapeQuery {
            turn_id: Some(turn_id.to_owned()),
            limit: 10_000,
            ..Default::default()
        })?;
        let mut blobs_to_delete = Vec::new();
        for ev in &events {
            match &ev.payload {
                TapePayload::LlmRequest {
                    prompt_blob_sha256, ..
                } => blobs_to_delete.push(prompt_blob_sha256.clone()),
                TapePayload::LlmResponse {
                    raw_blob_sha256, ..
                } => blobs_to_delete.push(raw_blob_sha256.clone()),
                TapePayload::ToolResult {
                    result_blob_sha256, ..
                } => blobs_to_delete.push(result_blob_sha256.clone()),
                _ => {}
            }
        }
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        guard
            .conn
            .execute(
                "INSERT OR REPLACE INTO tombstones(target_id, target_kind, reason, created_at) \
                 VALUES (?1, 'turn', ?2, ?3)",
                params![turn_id, reason, Utc::now().to_rfc3339()],
            )
            .map_err(|e| format!("record tombstone: {e}"))?;
        let mut deleted = 0usize;
        for digest in blobs_to_delete {
            if digest.len() >= 4 {
                let p = guard.blobs_dir.join(&digest[..2]).join(&digest);
                if p.is_file() && fs::remove_file(&p).is_ok() {
                    deleted += 1;
                }
            }
        }
        Ok(deleted)
    }

    pub fn is_tombstoned(&self, target_id: &str) -> Result<bool, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let count: i64 = guard
            .conn
            .query_row(
                "SELECT COUNT(*) FROM tombstones WHERE target_id = ?1",
                params![target_id],
                |r| r.get(0),
            )
            .map_err(|e| format!("query tombstone: {e}"))?;
        Ok(count > 0)
    }

    /// Import legacy `dataset/turns.jsonl` (`isr.turn/v1`) entries into the Tape cleanly.
    pub fn migrate_legacy_v1(&self, turns_jsonl: &Path) -> Result<usize, String> {
        if !turns_jsonl.is_file() {
            return Ok(0);
        }
        let file = File::open(turns_jsonl)
            .map_err(|e| format!("open legacy {}: {e}", turns_jsonl.display()))?;
        let mut imported = 0usize;
        let mut turn_sessions: HashMap<String, String> = HashMap::new();
        for line in BufReader::new(file).lines() {
            let line = line.map_err(|e| format!("read legacy line: {e}"))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(entry) = serde_json::from_str::<DatasetEntry>(trimmed) else {
                continue;
            };
            let raw_json = serde_json::to_value(&entry).map_err(|e| e.to_string())?;
            let (sess, tid) = match &entry {
                DatasetEntry::Turn(t) => {
                    turn_sessions.insert(t.turn_id.clone(), t.session_id.clone());
                    (t.session_id.clone(), Some(t.turn_id.clone()))
                }
                DatasetEntry::AsrCommitUpdate { turn_id, .. }
                | DatasetEntry::HumanOverride { turn_id, .. } => (
                    turn_sessions
                        .get(turn_id)
                        .cloned()
                        .unwrap_or_else(|| "legacy".to_owned()),
                    Some(turn_id.clone()),
                ),
                DatasetEntry::TeacherReview(r) => (
                    turn_sessions
                        .get(&r.turn_id)
                        .cloned()
                        .unwrap_or_else(|| "legacy".to_owned()),
                    Some(r.turn_id.clone()),
                ),
            };
            self.append(
                sess.clone(),
                sess,
                tid,
                0,
                "legacy-import",
                "isr-tape::migrate-v1",
                TapePayload::LegacyTurn { raw_json },
            )?;
            imported += 1;
        }
        Ok(imported)
    }

    pub fn data_dir(&self) -> Result<PathBuf, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        Ok(guard.root.clone())
    }
}

fn lane_name(lane: TapeLane) -> &'static str {
    match lane {
        TapeLane::Heard => "heard",
        TapeLane::Known => "known",
        TapeLane::Thought => "thought",
        TapeLane::Did => "did",
        TapeLane::Said => "said",
        TapeLane::Meta => "meta",
    }
}

fn index_event(conn: &Connection, ev: &TapeEvent, raw_json: &str) -> Result<(), String> {
    conn.execute(
        "INSERT OR REPLACE INTO events(
            seq, t_mono_ns, t_wall, session_id, conversation_id, turn_id, generation_id,
            lane, kind, trace_id, src, prev_sha256, entry_sha256, raw_json
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        params![
            ev.seq as i64,
            ev.t_mono_ns as i64,
            ev.t_wall.to_rfc3339(),
            ev.session_id,
            ev.conversation_id,
            ev.turn_id,
            ev.generation_id as i64,
            lane_name(ev.lane),
            ev.payload.kind_name(),
            ev.trace_id,
            ev.src,
            ev.prev_sha256,
            ev.entry_sha256,
            raw_json,
        ],
    )
    .map_err(|e| format!("index tape event seq {}: {e}", ev.seq))?;
    Ok(())
}

fn recover_head(segment_path: &Path) -> Result<(u64, String), String> {
    if !segment_path.is_file() {
        return Ok((1, "genesis".to_owned()));
    }
    let verification = verify_segment_file(segment_path)?;
    if !verification.valid {
        return Err("Tape hash chain verification failed on open".to_owned());
    }
    Ok((verification.head_seq + 1, verification.head_sha256))
}

fn verify_segment_file(segment_path: &Path) -> Result<ChainVerification, String> {
    if !segment_path.is_file() {
        return Ok(ChainVerification {
            total_events: 0,
            head_seq: 0,
            head_sha256: "genesis".to_owned(),
            valid: true,
        });
    }
    let file = File::open(segment_path).map_err(|e| format!("open segment: {e}"))?;
    let mut expected_seq = 1u64;
    let mut expected_prev = "genesis".to_owned();
    let mut total = 0usize;
    for (idx, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("read line {}: {e}", idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: TapeEvent = serde_json::from_str(trimmed)
            .map_err(|e| format!("corrupt tape JSON at line {}: {e}", idx + 1))?;
        if ev.seq != expected_seq {
            return Err(format!(
                "tape sequence gap at line {}: expected {}, got {}",
                idx + 1,
                expected_seq,
                ev.seq
            ));
        }
        if ev.prev_sha256 != expected_prev {
            return Err(format!(
                "tape hash chain broken at seq {}: prev_sha256 mismatch",
                ev.seq
            ));
        }
        if !ev.verify_hash()? {
            return Err(format!("tape entry_sha256 tampered at seq {}", ev.seq));
        }
        expected_prev = ev.entry_sha256;
        expected_seq += 1;
        total += 1;
    }
    Ok(ChainVerification {
        total_events: total,
        head_seq: expected_seq.saturating_sub(1),
        head_sha256: expected_prev,
        valid: true,
    })
}

/// Deterministic split assignment by conversation hash (`H(conversation_id) mod 100`):
/// 0..=84 => `train`, 85..=94 => `dev`, 95..=99 => `confirm` (Master Spec §14.2).
pub fn conversation_split(conversation_id: &str) -> &'static str {
    let digest = sha256_hex(conversation_id.as_bytes());
    let bucket_hex = &digest[..8];
    let num = u32::from_str_radix(bucket_hex, 16).unwrap_or(0) % 100;
    match num {
        0..=84 => "train",
        85..=94 => "dev",
        _ => "confirm",
    }
}

/// Timestamp helper used by callers constructing wall timestamps.
pub fn now_utc() -> DateTime<Utc> {
    Utc::now()
}

#[cfg(test)]
mod tests {
    use super::*;
    use isr_core::{
        AttentionLevel, DeliveryAlignment, DeliveryEvidenceGrade, LatencyStats, TurnOutcome,
    };

    #[test]
    fn tape_store_chains_verifies_rebuilds_and_redacts() {
        let dir = std::env::temp_dir().join(format!("isr-tape-test-{}", uuid::Uuid::new_v4()));
        let _ = fs::remove_dir_all(&dir);
        let store = TapeStore::open(&dir).expect("open tape");

        // Second writer fails lease acquisition.
        assert!(TapeStore::open(&dir).is_err());

        let blob = store.put_blob(b"compiled prompt bytes").expect("put blob");
        store
            .append(
                "s1",
                "c1",
                Some("t1".into()),
                1,
                "trace-1",
                "isr-state",
                TapePayload::StateDelta {
                    path: "fleet/xbabe2/run".into(),
                    value: serde_json::json!({"completed": 417, "total": 600}),
                    source: "mcp:fleet".into(),
                    priority: AttentionLevel::Info,
                    ttl_ms: Some(3000),
                },
            )
            .expect("append state");

        store
            .append(
                "s1",
                "c1",
                Some("t1".into()),
                1,
                "trace-1",
                "isr-asr",
                TapePayload::AsrEndpoint {
                    raw_live_text: "How is xbabe2?".into(),
                    mic_sample_start: 0,
                    mic_sample_end: 16_000,
                    live_ms: 35.0,
                    hangover_ms: 200,
                },
            )
            .expect("append asr");

        store
            .append(
                "s1",
                "c1",
                Some("t1".into()),
                1,
                "trace-1",
                "isr-mind",
                TapePayload::LlmRequest {
                    role: "reflex".into(),
                    model_id: "Qwen3.5-4B-4bit".into(),
                    adapter_gen: None,
                    prompt_format_id: "pf_v1".into(),
                    prompt_blob_sha256: blob.clone(),
                    catalog_sha256: "cat1".into(),
                    digest_sha256: "dig1".into(),
                    state_digest_preview: "[now] xbabe2 417/600".into(),
                    evidence_level: isr_core::InputEvidenceLevel::IsrRequestExact,
                    observed_through_seq: 2,
                },
            )
            .expect("append llm req");

        store
            .append(
                "s1",
                "c1",
                Some("t1".into()),
                1,
                "trace-1",
                "isr-tts",
                TapePayload::TtsPlayed {
                    spoken_text: "417 of 600 done.".into(),
                    unspoken_text: String::new(),
                    played_samples: 14_000,
                    alignment: DeliveryAlignment::AsrPrefix,
                    evidence_grade: DeliveryEvidenceGrade::EstimatedDevicePresentation,
                    device_latency_ms: 15.0,
                    loopback_wer: Some(0.0),
                },
            )
            .expect("append tts");

        store
            .append(
                "s1",
                "c1",
                Some("t1".into()),
                1,
                "trace-1",
                "isr-runtime",
                TapePayload::TurnClose {
                    outcome: TurnOutcome::Completed,
                    latencies: LatencyStats::default(),
                    tokens: 8,
                    tool_hops: 0,
                    segments: 1,
                },
            )
            .expect("append close");

        let check = store.verify_chain().expect("verify chain");
        assert!(check.valid);
        assert_eq!(check.total_events, 5);
        assert_eq!(check.head_seq, 5);

        // Rebuild SQLite index from scratch and verify projection still matches.
        let rebuilt = store.rebuild_index().expect("rebuild index");
        assert_eq!(rebuilt, 5);

        let tv = store.project_turn("t1").expect("project").expect("exists");
        assert_eq!(tv.asr_live_raw, "How is xbabe2?");
        assert_eq!(tv.spoken_text, "417 of 600 done.");
        assert_eq!(tv.outcome, Some(TurnOutcome::Completed));

        let st = store.state_at(2).expect("state_at");
        assert_eq!(st["fleet/xbabe2/run"]["completed"], 417);

        // Redact removes blob while preserving chain integrity.
        let removed = store.redact_turn("t1", "owner_request").expect("redact");
        assert_eq!(removed, 1);
        assert!(store.is_tombstoned("t1").expect("tombstoned"));
        assert!(store.get_blob(&blob).expect("blob gone").is_none());
        assert!(store.verify_chain().expect("chain still valid").valid);

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn conversation_hash_split_is_stable_and_bounded() {
        let s1 = conversation_split("conv-alpha-42");
        let s2 = conversation_split("conv-alpha-42");
        assert_eq!(s1, s2);
        assert!(matches!(s1, "train" | "dev" | "confirm"));
    }
}
