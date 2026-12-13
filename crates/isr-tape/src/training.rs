//! Read-only ASR evidence. Each query returns owned data and releases its WAL snapshot.
use isr_core::TapeEvent;
use rusqlite::{Connection, OpenFlags};
use std::path::{Path, PathBuf};

pub struct TrainingReader {
    conn: Connection,
    root: PathBuf,
}

impl TrainingReader {
    pub fn open(data_dir: &Path) -> Result<Self, String> {
        let conn = Connection::open_with_flags(
            data_dir.join("index.sqlite"),
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| format!("Open existing Tape index: {e}"))?;
        Ok(Self {
            conn,
            root: data_dir.to_owned(),
        })
    }

    // RuntimeHandle records Consent after toggling the writer's in-memory mode.
    // A new runtime starts in normal mode. Never cache this across model work.
    fn check_consent(&self) -> Result<(), String> {
        let lease = self.root.join("tape/.writer.lease");
        if !lease.try_exists().map_err(|e| e.to_string())? {
            return Ok(());
        }
        let sql = "SELECT COALESCE((SELECT json_extract(raw_json, '$.payload.scope') IS 'normal'
                   FROM events WHERE kind='consent' AND seq > COALESCE(
                       (SELECT MAX(seq) FROM events WHERE kind='session.start'), 0)
                   ORDER BY seq DESC LIMIT 1), 1)";
        let normal: bool = self
            .conn
            .query_row(sql, [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        if !normal {
            return Err("Training unavailable while the active ISR writer is private".into());
        }
        Ok(())
    }

    fn query(&self, sql: &str, args: impl rusqlite::Params) -> Result<Vec<String>, String> {
        self.check_consent()?;
        let mut stmt = self.conn.prepare(sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(args, |row| row.get(0))
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<_, _>>().map_err(|e| e.to_string())
    }

    /// Do not mark a live recording as seen until it closes. The next scan of
    /// an ongoing batch can then pick it up alongside new arrivals.
    pub fn ids(&self) -> Result<Vec<String>, String> {
        self.query(
            "SELECT turn_id FROM events e INDEXED BY idx_events_kind
             WHERE kind='audio.clip_ref' AND turn_id IS NOT NULL
               AND json_extract(raw_json, '$.payload.channel') NOT IN ('[private]', '[redacted]')
               AND EXISTS (SELECT 1 FROM events t WHERE t.turn_id=e.turn_id AND t.kind='turn.close')
               AND NOT EXISTS (SELECT 1 FROM tombstones WHERE target_id=e.turn_id)
             GROUP BY turn_id ORDER BY MAX(seq) DESC",
            [],
        )
    }

    pub fn events(&self, turn: &str) -> Result<Vec<TapeEvent>, String> {
        self.query(
            "SELECT raw_json FROM events WHERE turn_id=?1 AND NOT EXISTS
             (SELECT 1 FROM tombstones WHERE target_id=?1) ORDER BY seq",
            [turn],
        )?
        .into_iter()
        .map(|row| serde_json::from_str(&row).map_err(|e| format!("Decode training event: {e}")))
        .collect()
    }

    pub fn blob(&self, sha: &str) -> Result<Option<Vec<u8>>, String> {
        self.check_consent()?;
        let bytes = super::clips::read(&self.root, sha)?;
        self.check_consent()?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TapeStore;
    use isr_core::{ConsentScope, TapePayload};

    #[test]
    fn reader_tracks_live_writer_consent_and_redaction_without_taking_lease() {
        let root = std::env::temp_dir().join(format!("isr-asr-{}", uuid::Uuid::new_v4()));
        assert!(TrainingReader::open(&root).is_err());
        assert!(!root.exists());
        let writer = TapeStore::open(&root).unwrap();
        let reader = TrainingReader::open(&root).unwrap();
        assert!(reader.ids().unwrap().is_empty());
        let push = |id, payload| {
            writer
                .append("s", "c", id, 0, "trace", "test", payload)
                .unwrap();
        };
        let clip = writer.put_blob(&[0, 1]).unwrap();
        let other = writer.put_blob(&[2, 3]).unwrap();
        for (turn, hash) in [("a", &other), ("b", &clip), ("b", &clip)] {
            push(
                Some(turn.into()),
                TapePayload::AudioClipRef {
                    channel: "mic-pcm16le-16000".into(),
                    relpath: "ignored".into(),
                    sha256: hash.clone(),
                    sample_start: 0,
                    sample_end: 1,
                },
            );
        }
        assert!(reader.ids().unwrap().is_empty());
        for id in ["a", "b"] {
            push(
                Some(id.into()),
                TapePayload::TurnClose {
                    outcome: isr_core::TurnOutcome::Completed,
                    latencies: Default::default(),
                    tokens: 0,
                    tool_hops: 0,
                    segments: 1,
                },
            );
        }
        assert_eq!(reader.ids().unwrap(), ["b", "a"]);
        let events = reader.events("b").unwrap();
        assert_eq!(events.len(), 3);
        assert!(events[0].seq < events[1].seq);
        assert_eq!(reader.blob(&clip).unwrap(), Some(vec![0, 1]));
        assert!(reader.blob("../index.sqlite").is_err());
        let consent = |scope| {
            writer
                .set_private_mode(scope == ConsentScope::Private)
                .unwrap();
            let actor = "test".into();
            push(None, TapePayload::Consent { scope, actor });
        };
        consent(ConsentScope::Private);
        assert!(reader.ids().is_err());
        assert!(reader.events("b").is_err());
        assert!(reader.blob(&clip).is_err());
        consent(ConsentScope::Normal);
        let blob = root.join("blobs/sha256").join(&clip[..2]).join(&clip);
        std::fs::write(blob, [7, 8]).unwrap();
        assert!(reader.blob(&clip).unwrap_err().contains("digest"));
        writer.redact_turn("b", "test").unwrap();
        assert_eq!(reader.ids().unwrap(), ["a"]);
        assert!(reader.events("b").unwrap().is_empty());
        assert!(reader.blob(&clip).unwrap().is_none());
        consent(ConsentScope::Private);
        drop(writer);
        assert_eq!(reader.ids().unwrap(), ["a"]);
        drop(reader);
        std::fs::remove_dir_all(root).unwrap();
    }
}
