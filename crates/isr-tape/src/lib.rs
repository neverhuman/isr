//! The Tape (`isr.tape/v1`) — single-writer, hash-chained, 6-lane causal ledger,
//! content-addressed blob store, rebuildable SQLite WAL index, periodic state checkpoints,
//! zero-leak Private Mode, hydration queries, and atomic JSONL redaction.
//!
//! Jankurai boundary (`HLT-006` / `HLT-030`): `crates/isr-tape` is the SOLE owner of `rusqlite`
//! in the entire workspace.

mod clips;
mod history;
mod index;
mod sessions;
pub use sessions::SessionTurn;
pub mod training;

pub fn offline_transcript_path(root: &Path, turn_id: &str) -> PathBuf {
    root.join("dataset/offline-asr")
        .join(format!("{}.json", sha256_hex(turn_id.as_bytes())))
}

pub use history::HistoricalFact;
pub use index::{verify_card_evidence, HeardFactRow, MemoryCardRecord};

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use chrono::{DateTime, Utc};
use isr_core::{sha256_hex, DatasetEntry, TapeEvent, TapeLane, TapePayload, TurnView};
use rusqlite::{params, Connection};
use tokio::sync::broadcast;

const STATE_CHECKPOINT_INTERVAL: u64 = 512;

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
CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind, seq);

CREATE INDEX IF NOT EXISTS idx_gateway_terminal
  ON events(json_extract(raw_json, '$.payload.operation_id'))
  WHERE src='isr-gateway' AND kind='tool.result'
    AND json_extract(raw_json, '$.payload.outcome_unknown')=0;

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

/// Contention is recoverable. Initialization and data errors must remain visible.
#[derive(Debug)]
pub enum TapeOpenError {
    Busy { path: PathBuf, pid: Option<u32> },
    Failed(String),
}

impl From<String> for TapeOpenError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

impl std::fmt::Display for TapeOpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy { path, pid } => {
                write!(f, "Tape writer already active")?;
                if let Some(pid) = pid {
                    write!(f, " (PID {pid})")?;
                }
                write!(f, " at {}", path.display())
            }
            Self::Failed(message) => f.write_str(message),
        }
    }
}

/// Keep a stable guard inode across handoffs. The separate PID file remains
/// compatible with older ISR writers and is removed only by the lease holder.
pub struct WriterLease {
    lock_path: PathBuf,
    _guard: File,
}

impl WriterLease {
    pub fn acquire(tape_root: &Path) -> Result<Self, String> {
        Self::try_acquire(tape_root).map_err(|e| e.to_string())
    }

    fn try_acquire(tape_root: &Path) -> Result<Self, TapeOpenError> {
        fs::create_dir_all(tape_root)
            .map_err(|e| format!("create tape root {}: {e}", tape_root.display()))?;
        let lock_path = tape_root.join(".writer.lease");
        let busy = || TapeOpenError::Busy {
            pid: Self::owner(&lock_path),
            path: lock_path.clone(),
        };
        let guard = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(tape_root.join(".writer.guard"))
            .map_err(|e| format!("open Tape writer guard: {e}"))?;
        match guard.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => return Err(busy()),
            Err(std::fs::TryLockError::Error(e)) => {
                return Err(TapeOpenError::Failed(format!(
                    "lock Tape writer guard: {e}"
                )))
            }
        }
        let open_lease = || {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
        };
        let mut result = open_lease();
        if result
            .as_ref()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::AlreadyExists)
            && Self::reclaim_if_dead_pid(&lock_path)
        {
            result = open_lease();
        }
        let mut file = result.map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                busy()
            } else {
                TapeOpenError::Failed(format!("create Tape lease {}: {e}", lock_path.display()))
            }
        })?;
        let lease = Self {
            lock_path,
            _guard: guard,
        };
        writeln!(
            file,
            "pid={}\nacquired_utc={}",
            std::process::id(),
            Utc::now().to_rfc3339()
        )
        .and_then(|()| file.sync_data())
        .map_err(|e| format!("persist Tape writer PID: {e}"))?;
        Ok(lease)
    }

    fn owner(path: &Path) -> Option<u32> {
        fs::read_to_string(path)
            .ok()?
            .lines()
            .find_map(|l| l.strip_prefix("pid="))?
            .trim()
            .parse()
            .ok()
    }

    fn reclaim_if_dead_pid(lock_path: &Path) -> bool {
        let Some(pid) = Self::owner(lock_path) else {
            return false;
        };
        if pid == std::process::id() || pid == 0 {
            return false;
        }
        // A missing executable or a permission error is not proof the owner exited.
        #[cfg(unix)]
        let gone = std::process::Command::new("/bin/kill")
            .env("LC_ALL", "C")
            .args(["-0", &pid.to_string()])
            .output()
            .is_ok_and(|o| {
                !o.status.success()
                    && String::from_utf8_lossy(&o.stderr).contains("No such process")
            });
        #[cfg(not(unix))]
        let gone = false;
        gone && Self::owner(lock_path) == Some(pid) && fs::remove_file(lock_path).is_ok()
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
    private_mode: bool,
    state_deltas_since_ckpt: u64,
    state_cache: BTreeMap<String, serde_json::Value>,
    _lease: WriterLease,
}

/// Durable, hash-chained 6-lane Tape store with content-addressed blobs, rebuildable SQLite WAL
/// index, periodic state checkpoints, zero-leak Private Mode, and live broadcast bus.
#[derive(Clone)]
pub struct TapeStore {
    inner: Arc<Mutex<TapeInner>>,
    sessions: Arc<Mutex<sessions::SessionWindow>>,
    clip_mutations: Arc<Mutex<()>>,
    bus: broadcast::Sender<TapeEvent>,
    turn_revision: Arc<AtomicU64>,
    privacy_revision: Arc<AtomicU64>,
}

impl TapeStore {
    pub fn open(data_dir: &Path) -> Result<Self, String> {
        Self::try_open(data_dir).map_err(|e| e.to_string())
    }

    pub fn try_open(data_dir: &Path) -> Result<Self, TapeOpenError> {
        let tape_dir = data_dir.join("tape");
        let blobs_dir = data_dir.join("blobs").join("sha256");
        fs::create_dir_all(&tape_dir).map_err(|e| format!("create tape dir: {e}"))?;
        fs::create_dir_all(&blobs_dir).map_err(|e| format!("create blobs dir: {e}"))?;

        let lease = WriterLease::try_acquire(&tape_dir)?;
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
        conn.execute_batch(index::INDEX_SCHEMA)
            .map_err(|e| format!("init tape secondary index schema: {e}"))?;
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at_ms) VALUES (?1, ?2)",
            params![1_i64, Utc::now().timestamp_millis()],
        )
        .map_err(|e| format!("record schema migration: {e}"))?;

        conn.execute_batch(history::SCHEMA)
            .map_err(|e| format!("init history: {e}"))?;
        let (next_seq, last_sha256) = recover_head(&segment_path)?;
        // A previous binary may have written events without a history index.
        // Also recover a committed segment whose index update was interrupted.
        let indexed: bool = conn
            .query_row(
                "SELECT (SELECT count(*) FROM events)=?1 AND
             coalesce((SELECT entry_sha256 FROM events ORDER BY seq DESC LIMIT 1),'genesis')=?2
             AND EXISTS(SELECT 1 FROM schema_migrations WHERE version=2)",
                params![next_seq - 1, last_sha256],
                |r| r.get(0),
            )
            .map_err(|e| e.to_string())?;
        let (bus, _) = broadcast::channel(512);

        let store = Self {
            inner: Arc::new(Mutex::new(TapeInner {
                root: data_dir.to_path_buf(),
                segment_path,
                blobs_dir,
                conn,
                next_seq,
                last_sha256,
                started_at: Instant::now(),
                private_mode: false,
                state_deltas_since_ckpt: 0,
                state_cache: BTreeMap::new(),
                _lease: lease,
            })),
            bus,
            clip_mutations: Arc::default(),
            sessions: Arc::default(),
            turn_revision: Arc::default(),
            privacy_revision: Arc::default(),
        };
        if !indexed {
            store.rebuild_index()?;
        } else {
            let tape = store.inner.lock().map_err(|_| "tape lock".to_owned())?;
            store
                .sessions
                .lock()
                .map_err(|_| "session lock".to_owned())?
                .hydrate(&tape.conn)?;
        }
        if let Ok(initial_state) = store.state_at(u64::MAX) {
            if let Ok(mut guard) = store.inner.lock() {
                guard.state_cache = initial_state;
            }
        }
        Ok(store)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TapeEvent> {
        self.bus.subscribe()
    }

    pub fn set_private_mode(&self, enabled: bool) -> Result<(), String> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        if enabled != guard.private_mode {
            self.sessions
                .lock()
                .map_err(|_| "session lock")?
                .privacy(enabled);
            self.privacy_revision.fetch_add(1, Ordering::Release);
        }
        guard.private_mode = enabled;
        Ok(())
    }

    pub fn is_private_mode(&self) -> Result<bool, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        Ok(guard.private_mode)
    }

    /// Store an arbitrary payload in the content-addressed blob store and return its `sha256` hex.
    /// In Private Mode, no plaintext bytes are persisted to disk.
    pub fn put_blob(&self, bytes: &[u8]) -> Result<String, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        if guard.private_mode {
            return Ok(sha256_hex(b"[private]"));
        }
        put_blob_locked(&guard.blobs_dir, bytes)
    }

    pub fn get_blob(&self, digest: &str) -> Result<Option<Vec<u8>>, String> {
        // Get the root under the mutex and release it before reading removable media.
        clips::read(&self.data_dir()?, digest)
    }

    /// Append a hash-chained event durably to the segment JSONL and WAL SQLite index, then publish
    /// to live bus subscribers. Automatically emits periodic `StateSnapshot` checkpoints.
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
        let session_id = session_id.into();
        let conversation_id = conversation_id.into();
        let trace_id = trace_id.into();
        let src = src.into();

        let (event, ckpt_event) = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| "tape store mutex poisoned".to_owned())?;
            let sanitized_payload = if guard.private_mode {
                sanitize_payload(payload, "[private]")
            } else {
                payload
            };
            let batch = if let TapePayload::StateBatch { blob_sha256, .. } = &sanitized_payload {
                if guard.private_mode {
                    return Err("feed persistence disabled in private mode".into());
                }
                Some(read_batch(&guard.blobs_dir, blob_sha256)?)
            } else {
                None
            };
            let ev = append_locked(
                &mut guard,
                session_id.clone(),
                conversation_id.clone(),
                turn_id,
                generation_id,
                trace_id.clone(),
                src,
                sanitized_payload,
                batch.as_ref(),
            )?;

            // Track live state cache and auto-checkpoint every STATE_CHECKPOINT_INTERVAL deltas.
            if let Some(b) = batch {
                b.project(&mut guard.state_cache);
            }
            let mut ckpt = None;
            if let TapePayload::StateDelta {
                ref path,
                ref value,
                ..
            } = ev.payload
            {
                guard.state_cache.insert(path.clone(), value.clone());
                guard.state_deltas_since_ckpt += 1;
                if guard.state_deltas_since_ckpt >= STATE_CHECKPOINT_INTERVAL && !guard.private_mode
                {
                    let bytes =
                        serde_json::to_vec(&guard.state_cache).map_err(|e| e.to_string())?;
                    let sha = put_blob_locked(&guard.blobs_dir, &bytes)?;
                    let leaf_count = guard.state_cache.len();
                    guard.state_deltas_since_ckpt = 0;
                    let snap_ev = append_locked(
                        &mut guard,
                        session_id,
                        conversation_id,
                        None,
                        generation_id,
                        trace_id,
                        "isr-tape::checkpoint".to_owned(),
                        TapePayload::StateSnapshot {
                            leaf_count,
                            blob_sha256: sha,
                        },
                        None,
                    )?;
                    ckpt = Some(snap_ev);
                }
            }
            if matches!(
                &ev.payload,
                TapePayload::InputTyped { .. }
                    | TapePayload::AsrEndpoint { .. }
                    | TapePayload::TtsPlayed { .. }
                    | TapePayload::TurnClose { .. }
            ) {
                self.sessions
                    .lock()
                    .map_err(|_| "session lock")?
                    .observe(&ev);
            }
            (ev, ckpt)
        };

        if event.turn_id.is_some() {
            self.turn_revision.fetch_add(1, Ordering::Release);
        }
        let _ = self.bus.send(event.clone());
        if let Some(c) = ckpt_event {
            let _ = self.bus.send(c);
        }
        Ok(event)
    }

    /// Explicitly write a `StateSnapshot` checkpoint onto the Tape.
    pub fn write_state_snapshot(
        &self,
        session_id: impl Into<String>,
        conversation_id: impl Into<String>,
        map: &BTreeMap<String, serde_json::Value>,
    ) -> Result<TapeEvent, String> {
        let bytes = serde_json::to_vec(map).map_err(|e| format!("encode state snapshot: {e}"))?;
        let sha = self.put_blob(&bytes)?;
        let ev = self.append(
            session_id,
            conversation_id,
            None,
            0,
            "state-checkpoint",
            "isr-tape::checkpoint",
            TapePayload::StateSnapshot {
                leaf_count: map.len(),
                blob_sha256: sha,
            },
        )?;
        if let Ok(mut guard) = self.inner.lock() {
            guard.state_cache = map.clone();
            guard.state_deltas_since_ckpt = 0;
        }
        Ok(ev)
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
        let count = rebuild_index_locked(&guard)?;
        self.sessions
            .lock()
            .map_err(|_| "session lock")?
            .hydrate(&guard.conn)?;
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

    /// In-process invalidation for nonblocking views. Redactions can leave head_seq unchanged.
    pub fn turn_revisions(&self) -> (u64, u64) {
        (
            self.turn_revision.load(Ordering::Acquire),
            self.privacy_revision.load(Ordering::Acquire),
        )
    }

    /// Use the kind/seq index. Reviewing an older model turn must not reorder the queue.
    pub fn recent_model_ids(&self, limit: usize) -> Result<Vec<String>, String> {
        let guard = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
        if guard.private_mode {
            return Ok(vec![]);
        }
        let mut stmt = guard
            .conn
            .prepare(
                "SELECT turn_id FROM events e WHERE kind = 'llm.request' AND turn_id IS NOT NULL
             AND NOT EXISTS (SELECT 1 FROM tombstones WHERE target_id=e.turn_id)
             ORDER BY seq DESC LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit.min(512) as i64], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<_, _>>().map_err(|e| e.to_string())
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

    /// Reconstruct exact World State leaf map at sequence `at_seq` (`StateAt(seq)` projection),
    /// starting from the nearest `state.snapshot` checkpoint `<= at_seq` for O(<=512) replay.
    pub fn state_at(&self, at_seq: u64) -> Result<BTreeMap<String, serde_json::Value>, String> {
        let (snapshot_seq, mut state) = self.latest_snapshot_before(at_seq)?;
        let events = self.query_known_range(snapshot_seq, at_seq)?;
        for ev in events {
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
                TapePayload::StateBatch { blob_sha256, .. } => {
                    self.feed_batch(&blob_sha256)?.project(&mut state)
                }
                TapePayload::StateDelta { path, value, .. } => {
                    state.insert(path, value);
                }
                TapePayload::StateRemove { path, .. } => {
                    state.remove(&path);
                }
                TapePayload::SettingChange { key, new_value, .. } => {
                    state.insert(format!("settings/{key}"), new_value);
                }
                _ => {}
            }
        }
        Ok(state)
    }

    /// Hydrate startup state cleanly: returns the latest snapshot map (if any) plus all subsequent
    /// `Known`-lane events so `WorldStateTree` preserves leaf timestamps, priorities, and TTLs.
    #[allow(clippy::type_complexity)]
    pub fn hydrate_state_events(
        &self,
    ) -> Result<(Option<BTreeMap<String, serde_json::Value>>, Vec<TapeEvent>), String> {
        let (snap_seq, snap_map) = self.latest_snapshot_before(u64::MAX)?;
        let events = self.query_known_range(snap_seq, u64::MAX)?;
        let opt_map = if snap_seq > 0 { Some(snap_map) } else { None };
        Ok((opt_map, events))
    }

    /// List all `memory.transition` events in chronological order for startup `PromotionMemory` hydration.
    pub fn list_memory_transitions(&self) -> Result<Vec<TapeEvent>, String> {
        self.query_by_kind("memory.transition", usize::MAX, true)
    }

    /// Include pins in the same ordered read as transitions. Truncating this
    /// stream can resurrect a forgotten or quarantined fact after a restart.
    pub fn replay_memory(
        &self,
        mut apply: impl FnMut(TapeEvent) -> Result<(), String>,
    ) -> Result<(), String> {
        let guard = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
        let mut stmt = guard.conn.prepare(
            "SELECT raw_json FROM events WHERE kind IN ('memory.transition','memory.pin') ORDER BY seq ASC"
        ).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(|e| e.to_string())?;
        for row in rows {
            let raw = row.map_err(|e| e.to_string())?;
            apply(serde_json::from_str(&raw).map_err(|e| format!("decode memory event: {e}"))?)?;
        }
        Ok(())
    }

    /// List recent `critic.review` events (newest first).
    pub fn list_critic_reviews(&self, limit: usize) -> Result<Vec<TapeEvent>, String> {
        self.query_by_kind("critic.review", limit, false)
    }

    /// Flush outside the World State lock, before the transport acknowledges a cursor.
    pub fn sync_feed(&self, digest: &str) -> Result<(), String> {
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid feed digest".into());
        }
        let (blob, segment) = {
            let g = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
            (
                g.blobs_dir.join(&digest[..2]).join(digest),
                g.segment_path.clone(),
            )
        };
        for path in [blob, segment] {
            OpenOptions::new()
                .write(true)
                .open(path)
                .and_then(|f| f.sync_data())
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Replay only the gateway journal. An uncertain result never retires an intent.
    /// A redacted request keeps its deduplication ID but cannot authorize a lookup.
    pub fn unresolved_plugin_calls(&self) -> Result<Vec<TapeEvent>, String> {
        let guard = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
        let mut query = guard
            .conn
            .prepare(
                "SELECT raw_json FROM events WHERE src = 'isr-gateway'
             AND kind IN ('tool.call', 'tool.result') ORDER BY seq",
            )
            .map_err(|err| err.to_string())?;
        let rows = query
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(|e| e.to_string())?;
        let mut pending = BTreeMap::new();
        for row in rows {
            let event: TapeEvent = serde_json::from_str(&row.map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            match &event.payload {
                TapePayload::ToolCall {
                    operation_id,
                    codec,
                    args,
                    ..
                } if codec == "mcp"
                    && operation_id.len() == 64
                    && args.get("redacted").is_none() =>
                {
                    pending.insert(operation_id.clone(), event);
                }
                TapePayload::ToolResult {
                    operation_id,
                    outcome_unknown: false,
                    ..
                } => {
                    pending.remove(operation_id);
                }
                _ => {}
            }
        }
        Ok(pending.into_values().collect())
    }

    /// Terminal outcomes include owner rejections. A lost reply remains recoverable.
    pub fn gateway_resolved(&self, operation: &str) -> Result<bool, String> {
        let guard = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
        gateway_resolved(&guard.conn, operation)
    }

    pub fn dispatched_plugins(&self) -> Result<std::collections::BTreeSet<String>, String> {
        Ok(self
            .query_by_kind("tool.call", i64::MAX as usize, true)?
            .into_iter()
            .filter_map(|ev| match ev.payload {
                TapePayload::ToolCall {
                    operation_id,
                    codec,
                    ..
                } if codec == "mcp" && operation_id.len() == 64 => Some(operation_id),
                _ => None,
            })
            .collect())
    }

    pub fn feed_events(&self) -> Result<Vec<TapeEvent>, String> {
        self.query_by_kind("state.batch", i64::MAX as usize, true)
    }
    pub fn feed_batch(&self, digest: &str) -> Result<isr_core::feed::Batch, String> {
        let guard = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
        read_batch(&guard.blobs_dir, digest)
    }

    fn query_by_kind(
        &self,
        kind: &str,
        limit: usize,
        ascending: bool,
    ) -> Result<Vec<TapeEvent>, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let sql = if ascending {
            "SELECT raw_json FROM events WHERE kind = ?1 ORDER BY seq ASC LIMIT ?2"
        } else {
            "SELECT raw_json FROM events WHERE kind = ?1 ORDER BY seq DESC LIMIT ?2"
        };
        let mut stmt = guard
            .conn
            .prepare(sql)
            .map_err(|e| format!("prepare kind query: {e}"))?;
        let rows = stmt
            .query_map(
                params![kind, i64::try_from(limit.max(1)).unwrap_or(i64::MAX)],
                |r| r.get::<_, String>(0),
            )
            .map_err(|e| format!("exec kind query: {e}"))?;
        let mut out = Vec::new();
        for row in rows {
            let raw = row.map_err(|e| format!("row error: {e}"))?;
            let ev: TapeEvent =
                serde_json::from_str(&raw).map_err(|e| format!("decode kind event: {e}"))?;
            out.push(ev);
        }
        Ok(out)
    }

    fn latest_snapshot_before(
        &self,
        at_seq: u64,
    ) -> Result<(u64, BTreeMap<String, serde_json::Value>), String> {
        let at_i64 = at_seq.min(i64::MAX as u64) as i64;
        let maybe_ev: Option<TapeEvent> = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| "tape store mutex poisoned".to_owned())?;
            let mut stmt = guard
                .conn
                .prepare(
                    "SELECT raw_json FROM events WHERE kind = 'state.snapshot' AND seq <= ?1 \
                     ORDER BY seq DESC LIMIT 1",
                )
                .map_err(|e| format!("prepare snapshot lookup: {e}"))?;
            let mut rows = stmt
                .query_map(params![at_i64], |r| r.get::<_, String>(0))
                .map_err(|e| format!("query snapshot lookup: {e}"))?;
            if let Some(row) = rows.next() {
                let raw = row.map_err(|e| format!("snapshot row: {e}"))?;
                Some(serde_json::from_str(&raw).map_err(|e| format!("decode snapshot: {e}"))?)
            } else {
                None
            }
        };

        if let Some(ev) = maybe_ev {
            if let TapePayload::StateSnapshot { blob_sha256, .. } = ev.payload {
                if let Some(bytes) = self.get_blob(&blob_sha256)? {
                    if let Ok(map) =
                        serde_json::from_slice::<BTreeMap<String, serde_json::Value>>(&bytes)
                    {
                        return Ok((ev.seq, map));
                    }
                }
            }
        }
        Ok((0, BTreeMap::new()))
    }

    fn query_known_range(&self, after_seq: u64, at_seq: u64) -> Result<Vec<TapeEvent>, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "tape store mutex poisoned".to_owned())?;
        let at_i64 = at_seq.min(i64::MAX as u64) as i64;
        let mut stmt = guard
            .conn
            .prepare(
                "SELECT raw_json FROM events WHERE lane = 'known' AND seq > ?1 AND seq <= ?2 \
                 ORDER BY seq ASC",
            )
            .map_err(|e| format!("prepare known range: {e}"))?;
        let rows = stmt
            .query_map(params![after_seq as i64, at_i64], |r| r.get::<_, String>(0))
            .map_err(|e| format!("exec known range: {e}"))?;
        let mut out = Vec::new();
        for row in rows {
            let raw = row.map_err(|e| format!("known row: {e}"))?;
            let ev: TapeEvent =
                serde_json::from_str(&raw).map_err(|e| format!("decode known event: {e}"))?;
            out.push(ev);
        }
        Ok(out)
    }

    /// Tombstone a turn, delete its content-addressed blobs, AND atomically scrub plaintext from
    /// the segment JSONL while re-sealing the SHA-256 hash chain (`isr tape redact --turn <id>`).
    pub fn redact_turn(&self, turn_id: &str, reason: &str) -> Result<usize, String> {
        let _clips = self
            .clip_mutations
            .lock()
            .map_err(|_| "clip lock poisoned")?;
        let audio = clips::directory(&self.data_dir()?)?;
        let events = self.query_events(&TapeQuery {
            turn_id: Some(turn_id.to_owned()),
            limit: i64::MAX as usize,
            ..Default::default()
        })?;
        let mut blobs_to_delete = Vec::new();
        let mut recordings = Vec::new();
        for ev in &events {
            match &ev.payload {
                TapePayload::LlmRequest {
                    prompt_blob_sha256, ..
                } => blobs_to_delete.push(prompt_blob_sha256.clone()),
                TapePayload::AudioClipRef { sha256, .. } => {
                    blobs_to_delete.push(sha256.clone());
                    recordings.push(sha256);
                }
                TapePayload::TrainingReview { report_blob_sha256 } => {
                    blobs_to_delete.push(report_blob_sha256.clone())
                }
                TapePayload::CriticSignals { dossier_sha256, .. } => {
                    blobs_to_delete.push(dossier_sha256.clone())
                }
                TapePayload::LlmResponse {
                    raw_blob_sha256, ..
                } => blobs_to_delete.push(raw_blob_sha256.clone()),
                TapePayload::ToolResult {
                    result_blob_sha256, ..
                } => blobs_to_delete.push(result_blob_sha256.clone()),
                _ => {}
            }
        }
        let mut guard = self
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
        self.sessions
            .lock()
            .map_err(|_| "session lock")?
            .forget(turn_id);
        self.privacy_revision.fetch_add(1, Ordering::Release);
        blobs_to_delete.extend(sessions::dependent_blobs(&guard.conn, turn_id)?);
        match fs::remove_file(offline_transcript_path(&guard.root, turn_id)) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("remove offline transcript: {e}")),
        }
        index::cascade_redaction(&guard.conn, turn_id)?;

        let mut deleted = 0usize;
        for digest in recordings {
            if digest.len() == 64 && digest.bytes().all(|c| c.is_ascii_hexdigit()) {
                deleted += clips::remove(&audio.join(&digest[..2]).join(digest))?;
            }
        }
        for digest in blobs_to_delete {
            if digest.len() == 64 && digest.bytes().all(|c| c.is_ascii_hexdigit()) {
                let p = guard.blobs_dir.join(&digest[..2]).join(&digest);
                deleted += clips::remove(&p)?;
            }
        }

        // Atomically rewrite the segment JSONL scrubbing every event belonging to `turn_id`
        // and re-sealing the SHA-256 chain cleanly so `verify_chain()` stays valid.
        if guard.segment_path.is_file() {
            let tmp_path = guard.segment_path.with_extension("jsonl.redacting");
            let in_file =
                File::open(&guard.segment_path).map_err(|e| format!("open segment: {e}"))?;
            let mut out_file =
                File::create(&tmp_path).map_err(|e| format!("create redacting tmp: {e}"))?;

            let mut prev_sha = "genesis".to_owned();
            for line in BufReader::new(in_file).lines() {
                let line = line.map_err(|e| format!("read segment: {e}"))?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let ev: TapeEvent = serde_json::from_str(trimmed)
                    .map_err(|e| format!("parse segment event: {e}"))?;
                let new_payload = if ev.turn_id.as_deref() == Some(turn_id) {
                    sanitize_payload(ev.payload, "[redacted]")
                } else {
                    ev.payload
                };
                let resealed = TapeEvent::seal(
                    ev.seq,
                    prev_sha,
                    ev.t_mono_ns,
                    ev.t_wall,
                    ev.session_id,
                    ev.conversation_id,
                    ev.turn_id,
                    ev.generation_id,
                    ev.trace_id,
                    ev.src,
                    new_payload,
                )?;
                prev_sha = resealed.entry_sha256.clone();
                let encoded =
                    serde_json::to_string(&resealed).map_err(|e| format!("encode event: {e}"))?;
                writeln!(out_file, "{encoded}").map_err(|e| format!("write redacted: {e}"))?;
            }
            out_file
                .sync_all()
                .map_err(|e| format!("fsync redacted tmp: {e}"))?;
            drop(out_file);
            fs::rename(&tmp_path, &guard.segment_path)
                .map_err(|e| format!("atomic rename redacted segment: {e}"))?;
            guard.last_sha256 = prev_sha;
            let _ = rebuild_index_locked(&guard)?;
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

fn gateway_resolved(conn: &Connection, operation: &str) -> Result<bool, String> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM events WHERE src='isr-gateway' AND kind='tool.result'
         AND json_extract(raw_json, '$.payload.outcome_unknown')=0
         AND json_extract(raw_json, '$.payload.operation_id')=?1)",
        [operation],
        |r| r.get(0),
    )
    .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn append_locked(
    guard: &mut TapeInner,
    session_id: String,
    conversation_id: String,
    turn_id: Option<String>,
    generation_id: u64,
    trace_id: String,
    src: String,
    payload: TapePayload,
    batch: Option<&isr_core::feed::Batch>,
) -> Result<TapeEvent, String> {
    // Check and append under the same writer lock. Overlapping recovery
    // passes cannot journal conflicting terminal outcomes for one effect.
    if src == "isr-gateway" {
        if let TapePayload::ToolResult { operation_id, .. } = &payload {
            if operation_id.len() == 64 && gateway_resolved(&guard.conn, operation_id)? {
                return Err("operation already resolved".into());
            }
        }
    }
    let seq = guard.next_seq;
    let prev = guard.last_sha256.clone();
    let t_mono_ns = guard.started_at.elapsed().as_nanos() as u64;
    let t_wall = Utc::now();
    let ev = TapeEvent::seal(
        seq,
        prev,
        t_mono_ns,
        t_wall,
        session_id,
        conversation_id,
        turn_id,
        generation_id,
        trace_id,
        src,
        payload,
    )?;

    let line = serde_json::to_string(&ev).map_err(|e| format!("serialize event: {e}"))?;
    let projection = if let Some(batch) = batch {
        let tx = guard
            .conn
            .unchecked_transaction()
            .map_err(|e| e.to_string())?;
        history::project(&tx, &ev, batch)?;
        index_event(&tx, &ev, &line)?;
        Some(tx)
    } else {
        None
    };
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&guard.segment_path)
        .map_err(|e| format!("open segment: {e}"))?;
    writeln!(file, "{line}").map_err(|e| format!("write segment: {e}"))?;
    let force_sync = matches!(
        ev.payload,
        TapePayload::TurnClose { .. }
            | TapePayload::TrainingReview { .. }
            | TapePayload::HumanLabel { .. }
            | TapePayload::ToolCall { .. }
            | TapePayload::ToolResult { .. }
            | TapePayload::Consent { .. }
            | TapePayload::MemoryTransition { .. }
            | TapePayload::MemoryPin { .. }
            | TapePayload::StateSnapshot { .. }
    );
    if force_sync {
        file.sync_data()
            .map_err(|e| format!("fsync segment: {e}"))?;
    }

    guard.next_seq = seq + 1;
    guard.last_sha256 = ev.entry_sha256.clone();
    if let Some(projection) = projection {
        projection.commit().map_err(|e| e.to_string())?;
    } else {
        index_event(&guard.conn, &ev, &line)?;
    }
    Ok(ev)
}

fn put_blob_locked(blobs_dir: &Path, bytes: &[u8]) -> Result<String, String> {
    let digest = sha256_hex(bytes);
    let subdir = blobs_dir.join(&digest[..2]);
    fs::create_dir_all(&subdir).map_err(|e| format!("create blob subdir: {e}"))?;
    let path = subdir.join(&digest);
    if !path.exists() {
        let tmp = subdir.join(format!("{digest}.tmp"));
        let mut options = OpenOptions::new();
        options.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        options
            .open(&tmp)
            .and_then(|mut f| f.write_all(bytes))
            .map_err(|e| format!("write blob tmp: {e}"))?;
        fs::rename(&tmp, &path).map_err(|e| format!("rename blob: {e}"))?;
    }
    Ok(digest)
}

fn read_batch(dir: &Path, digest: &str) -> Result<isr_core::feed::Batch, String> {
    let bytes = get_blob_locked(dir, digest)?.ok_or("missing feed blob")?;
    if sha256_hex(&bytes) != digest {
        return Err("corrupt feed blob".into());
    }
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}
fn get_blob_locked(blobs_dir: &Path, digest: &str) -> Result<Option<Vec<u8>>, String> {
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid blob digest".into());
    }
    let path = blobs_dir.join(&digest[..2]).join(digest);
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("read blob {digest}: {e}")),
    }
}

fn rebuild_index_locked(guard: &TapeInner) -> Result<usize, String> {
    let tx = guard
        .conn
        .unchecked_transaction()
        .map_err(|e| e.to_string())?;
    tx.execute_batch(
        "DELETE FROM events; DELETE FROM history_observation; DELETE FROM history_batch;",
    )
    .map_err(|e| e.to_string())?;
    index::clear_secondary(&tx)?;
    tx.execute(
        "INSERT OR REPLACE INTO schema_migrations(version, applied_at_ms) VALUES (2,?1)",
        [Utc::now().timestamp_millis()],
    )
    .map_err(|e| e.to_string())?;
    if !guard.segment_path.is_file() {
        tx.commit().map_err(|e| e.to_string())?;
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
        if let TapePayload::StateBatch { blob_sha256, .. } = &ev.payload {
            let batch = read_batch(&guard.blobs_dir, blob_sha256)?;
            history::project(&tx, &ev, &batch)?;
        }
        index_event(&tx, &ev, trimmed)?;
        count += 1;
    }
    tx.commit().map_err(|e| e.to_string())?;
    Ok(count)
}

/// Scrub sensitive content from a payload for zero-leak Private Mode or turn redaction while
/// preserving timing, sequence, and structural skeleton fields.
fn sanitize_payload(payload: TapePayload, marker: &str) -> TapePayload {
    let m = marker.to_owned();
    match payload {
        TapePayload::TrainingReview { .. } => TapePayload::TrainingReview {
            report_blob_sha256: sha256_hex(marker.as_bytes()),
        },
        TapePayload::AsrPhones { .. } => TapePayload::AsrPhones {
            phones: m,
            sample_start: 0,
            sample_end: 0,
        },
        TapePayload::AudioClipRef { .. } => TapePayload::AudioClipRef {
            channel: m,
            relpath: String::new(),
            sha256: sha256_hex(marker.as_bytes()),
            sample_start: 0,
            sample_end: 0,
        },
        TapePayload::AsrPartial { mic_sample, .. } => TapePayload::AsrPartial {
            text: m,
            mic_sample,
        },
        TapePayload::AsrEndpoint {
            mic_sample_start,
            mic_sample_end,
            live_ms,
            hangover_ms,
            ..
        } => TapePayload::AsrEndpoint {
            raw_live_text: m,
            mic_sample_start,
            mic_sample_end,
            live_ms,
            hangover_ms,
        },
        TapePayload::AsrCommit { commit_ms, .. } => TapePayload::AsrCommit {
            text: m,
            words: Vec::new(),
            commit_ms,
        },
        TapePayload::InputTyped { .. } => TapePayload::InputTyped { text: m },
        TapePayload::HeardOverlap {
            class,
            duration_ms,
            mic_rms,
            ref_rms,
            ..
        } => TapePayload::HeardOverlap {
            class,
            text: m,
            duration_ms,
            mic_rms,
            ref_rms,
        },
        TapePayload::StateDelta {
            path,
            value,
            source,
            priority,
            ttl_ms,
        } => {
            if path.starts_with("ui/") || path.starts_with("isr/") {
                TapePayload::StateDelta {
                    path,
                    value,
                    source,
                    priority,
                    ttl_ms,
                }
            } else {
                TapePayload::StateDelta {
                    path,
                    value: serde_json::Value::String(m),
                    source,
                    priority,
                    ttl_ms,
                }
            }
        }
        TapePayload::StateDigest {
            state_rev,
            digest_sha256,
            omitted_count,
            ..
        } => TapePayload::StateDigest {
            state_rev,
            digest_sha256,
            shown_paths: Vec::new(),
            omitted_count,
        },
        TapePayload::LlmRequest {
            role,
            model_id,
            adapter_gen,
            prompt_format_id,
            catalog_sha256,
            digest_sha256,
            evidence_level,
            observed_through_seq,
            ..
        } => TapePayload::LlmRequest {
            role,
            model_id,
            adapter_gen,
            prompt_format_id,
            prompt_blob_sha256: sha256_hex(marker.as_bytes()),
            catalog_sha256,
            digest_sha256,
            state_digest_preview: m,
            evidence_level,
            observed_through_seq,
        },
        TapePayload::LlmResponse {
            tokens,
            cancelled,
            shadow,
            ..
        } => TapePayload::LlmResponse {
            raw_blob_sha256: sha256_hex(marker.as_bytes()),
            preview: m,
            tokens,
            cancelled,
            shadow,
        },
        TapePayload::ToolCall {
            call_id,
            operation_id,
            tool_name,
            codec,
            card_sha256,
            tainted,
            cited_utterance_seq,
            ..
        } => TapePayload::ToolCall {
            call_id,
            operation_id,
            tool_name,
            args: serde_json::json!({"redacted": marker}),
            codec,
            card_sha256,
            tainted,
            cited_utterance_seq,
        },
        TapePayload::ProgramTransition {
            program_id,
            from,
            to,
            reason,
            ..
        } => TapePayload::ProgramTransition {
            program_id,
            from,
            to,
            reason,
            evidence: serde_json::json!({"redacted": marker}),
        },
        TapePayload::ToolResult {
            call_id,
            operation_id,
            ok,
            outcome_unknown,
            latency_ms,
            state_writes,
            ..
        } => TapePayload::ToolResult {
            call_id,
            operation_id,
            ok,
            outcome_unknown,
            result_blob_sha256: sha256_hex(marker.as_bytes()),
            preview: m,
            latency_ms,
            state_writes,
        },
        TapePayload::TtsPlayed {
            spoken_text,
            played_samples,
            alignment,
            evidence_grade,
            device_latency_ms,
            loopback_wer,
            ..
        } => TapePayload::TtsPlayed {
            // Preserve empty delivery when no words were spoken.
            spoken_text: if spoken_text.is_empty() {
                String::new()
            } else {
                m
            },
            unspoken_text: String::new(),
            played_samples,
            alignment,
            evidence_grade,
            device_latency_ms,
            loopback_wer,
        },
        TapePayload::HumanLabel {
            target_turn_id,
            decision,
            blind_pair_choice,
            ..
        } => TapePayload::HumanLabel {
            target_turn_id,
            decision,
            edited_text: Some(m),
            blind_pair_choice,
        },
        TapePayload::MemoryTransition {
            item_id,
            state,
            evidence_turn_ids,
            proposer,
            ..
        } => TapePayload::MemoryTransition {
            item_id,
            text: m,
            state,
            evidence_turn_ids,
            proposer,
        },
        TapePayload::LegacyTurn { .. } => TapePayload::LegacyTurn {
            raw_json: serde_json::json!({"redacted": marker}),
        },
        other => other,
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
    index::project_event(conn, ev)?;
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
    fn tape_store_chains_verifies_rebuilds_and_redacts_jsonl() {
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

        let rebuilt = store.rebuild_index().expect("rebuild index");
        assert_eq!(rebuilt, 5);

        let tv = store.project_turn("t1").expect("project").expect("exists");
        assert_eq!(tv.asr_live_raw, "How is xbabe2?");
        assert_eq!(tv.spoken_text, "417 of 600 done.");
        assert_eq!(tv.outcome, Some(TurnOutcome::Completed));

        let st = store.state_at(2).expect("state_at");
        assert_eq!(st["fleet/xbabe2/run"]["completed"], 417);

        // Redact removes blob AND scrubs JSONL plaintext while preserving chain integrity.
        let removed = store.redact_turn("t1", "owner_request").expect("redact");
        assert_eq!(removed, 1);
        assert!(store.is_tombstoned("t1").expect("tombstoned"));
        assert!(store.get_blob(&blob).expect("blob gone").is_none());
        assert!(store.verify_chain().expect("chain still valid").valid);

        let raw_seg = fs::read_to_string(dir.join("tape/tape-000000.jsonl")).expect("read seg");
        assert!(!raw_seg.contains("How is xbabe2?"));
        assert!(!raw_seg.contains("417 of 600 done."));

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn private_mode_strips_plaintext_and_blocks_blob_writes() {
        let dir = std::env::temp_dir().join(format!("isr-tape-priv-{}", uuid::Uuid::new_v4()));
        let _ = fs::remove_dir_all(&dir);
        let store = TapeStore::open(&dir).expect("open tape");

        store.set_private_mode(true).expect("enable private");
        let blob = store.put_blob(b"my super secret ssn 123-45").expect("blob");
        assert!(store.get_blob(&blob).expect("read").is_none());

        store
            .append(
                "s1",
                "c1",
                Some("t_priv".into()),
                1,
                "trace-p",
                "user",
                TapePayload::InputTyped {
                    text: "top secret launch code".into(),
                },
            )
            .expect("append");

        let raw_seg = fs::read_to_string(dir.join("tape/tape-000000.jsonl")).expect("read seg");
        assert!(!raw_seg.contains("top secret launch code"));
        assert!(raw_seg.contains("[private]"));
        assert!(store.verify_chain().expect("verify").valid);

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn state_snapshot_checkpoint_accelerates_state_at() {
        let dir = std::env::temp_dir().join(format!("isr-tape-ckpt-{}", uuid::Uuid::new_v4()));
        let _ = fs::remove_dir_all(&dir);
        let store = TapeStore::open(&dir).expect("open tape");

        let mut snap = BTreeMap::new();
        snap.insert("ui/theme/preset".into(), serde_json::json!("paper"));
        store.write_state_snapshot("s1", "c1", &snap).expect("snap");
        store
            .append(
                "s1",
                "c1",
                None,
                1,
                "tr",
                "user",
                TapePayload::StateDelta {
                    path: "ui/theme/mode".into(),
                    value: serde_json::json!("light"),
                    source: "user".into(),
                    priority: AttentionLevel::Info,
                    ttl_ms: None,
                },
            )
            .expect("delta");

        let st = store.state_at(u64::MAX).expect("state_at");
        assert_eq!(st["ui/theme/preset"], "paper");
        assert_eq!(st["ui/theme/mode"], "light");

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
