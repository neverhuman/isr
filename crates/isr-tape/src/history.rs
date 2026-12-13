//! Local, source-scoped temporal index over immutable state batches. Each
//! observation starts an implicit half-open interval. The next visible change
//! for a path closes it. A later correction to the same instant wins only at
//! knowledge cuts that include it. A new coverage span never inherits values.
use crate::{TapeEvent, TapePayload, TapeStore};
use chrono::{DateTime, SecondsFormat, Utc};
use isr_core::feed::Batch;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::Value;

pub(super) const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS history_batch(
    seq INTEGER PRIMARY KEY, source TEXT NOT NULL, generation TEXT NOT NULL,
    cursor TEXT NOT NULL, received TEXT NOT NULL, span INTEGER NOT NULL,
    gap_after TEXT, digest TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS history_source ON history_batch(source,seq DESC);
CREATE INDEX IF NOT EXISTS history_span ON history_batch(source,seq DESC) WHERE gap_after IS NOT NULL;
CREATE INDEX IF NOT EXISTS history_cursor ON history_batch(source,cursor);
CREATE INDEX IF NOT EXISTS history_received ON history_batch(received);
CREATE TABLE IF NOT EXISTS history_observation(
    source TEXT NOT NULL, span INTEGER NOT NULL, path TEXT NOT NULL,
    observed TEXT NOT NULL, seq INTEGER NOT NULL, expires TEXT, value TEXT, summary TEXT,
    PRIMARY KEY(source,span,path,observed,seq)
) WITHOUT ROWID;
"#;

#[derive(Clone, Debug, PartialEq)]
pub struct HistoricalFact {
    pub summary: Option<String>,
    pub value: Value,
    pub observed_at: DateTime<Utc>,
    pub tape_seq: u64,
    pub cursor: String,
}

fn stamp(t: DateTime<Utc>) -> String {
    t.to_rfc3339_opts(SecondsFormat::Nanos, true)
}

impl TapeStore {
    /// Last feed observation known at a local wall-clock instant. Other Tape
    /// lanes cannot affect this cut. Receipts are monotone even on clock rollback.
    pub fn knowledge_cut(&self, at: DateTime<Utc>) -> Result<u64, String> {
        let guard = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
        guard
            .conn
            .query_row(
                "SELECT seq FROM history_batch WHERE received<=?1
             ORDER BY received DESC,seq DESC LIMIT 1",
                [stamp(at)],
                |row| row.get(0),
            )
            .optional()
            .map(|cut| cut.unwrap_or(0))
            .map_err(|e| e.to_string())
    }

    /// A Tape directory is one access partition. The caller supplies an
    /// authorized source and the exact path resolved at ingestion. This reports
    /// observation times only. No inference of earlier event times or causality.
    pub fn historical_fact(
        &self,
        source: &str,
        path: &str,
        at: DateTime<Utc>,
        known_through: u64,
    ) -> Result<Option<HistoricalFact>, String> {
        let guard = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
        if guard.private_mode {
            return Ok(None);
        }
        let cut = known_through.min(i64::MAX as u64);
        let instant = stamp(at);
        let gap = guard
            .conn
            .query_row(
                "SELECT gap_after FROM history_batch
             WHERE source=?1 AND seq<=?2 AND gap_after IS NOT NULL AND received>?3
             ORDER BY seq ASC LIMIT 1",
                params![source, cut, instant],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        if gap.is_some_and(|start| start < instant) {
            return Ok(None);
        }
        let span = guard
            .conn
            .query_row(
                "SELECT seq FROM history_batch
             WHERE source=?1 AND seq<=?2 AND gap_after IS NOT NULL AND received<=?3
             ORDER BY seq DESC LIMIT 1",
                params![source, cut, instant],
                |r| r.get::<_, u64>(0),
            )
            .optional()
            .map_err(|e| e.to_string())?
            .unwrap_or(0);
        // The PK makes (observed, seq) unique in this partition. Test expiry,
        // revocation and deletion *after* ranking so old values never resurface.
        let row = guard
            .conn
            .query_row(
                "SELECT f.summary,f.value,f.observed,f.seq,b.cursor FROM (
              SELECT * FROM history_observation WHERE source=?1 AND span=?2 AND path=?3
              AND observed<=?4 AND seq<=?5 ORDER BY observed DESC,seq DESC LIMIT 1
             ) f JOIN history_batch b ON f.seq=b.seq JOIN events e ON e.seq=b.seq
             WHERE f.value IS NOT NULL AND (f.expires IS NULL OR ?4<f.expires)
             AND NOT EXISTS (SELECT 1 FROM tombstones WHERE target_id=e.turn_id)",
                params![source, span, path, instant, cut],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get(3)?,
                        r.get(4)?,
                    ))
                },
            )
            .optional()
            .map_err(|e| e.to_string())?;
        row.map(|(summary, value, observed, tape_seq, cursor)| {
            Ok(HistoricalFact {
                summary,
                value: serde_json::from_str(&value).map_err(|e| e.to_string())?,
                observed_at: observed
                    .parse::<DateTime<Utc>>()
                    .map_err(|e| e.to_string())?,
                tape_seq,
                cursor,
            })
        })
        .transpose()
    }
}

/// Called within the event index transaction before committing a batch.
pub(super) fn project(conn: &Connection, event: &TapeEvent, batch: &Batch) -> Result<(), String> {
    let TapePayload::StateBatch {
        source,
        cursor,
        blob_sha256,
        ..
    } = &event.payload
    else {
        return Err("expected state batch".into());
    };
    if source != &batch.source || cursor != &format!("{}:{}", batch.generation, batch.seq) {
        return Err("feed identity mismatch".into());
    }
    let prev = conn
        .query_row(
            "SELECT cursor,received,span FROM history_batch
         WHERE source=?1 ORDER BY seq DESC LIMIT 1",
            [source],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, u64>(2)?,
                ))
            },
        )
        .optional()
        .map_err(|e| e.to_string())?;
    // A repeated snapshot can refresh timestamps without advancing its cursor.
    // A delta is an immutable, unique transition.
    if batch.projects.is_none() {
        let existing = conn
            .query_row(
                "SELECT digest FROM history_batch WHERE source=?1 AND cursor=?2 LIMIT 1",
                params![source, cursor],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        if let Some(digest) = existing {
            return if digest == *blob_sha256 {
                Ok(())
            } else {
                Err("conflicting delta identity".into())
            };
        }
    }
    let mut span = 0;
    let mut gap = None;
    if let Some((previous, receipt, prior_span)) = prev {
        let contiguous = batch
            .seq
            .checked_sub(1)
            .is_some_and(|n| previous == format!("{}:{n}", batch.generation));
        if previous != *cursor && !contiguous {
            span = event.seq;
            gap = Some(receipt);
        } else {
            span = prior_span;
        }
    }
    let received = stamp(event.t_wall);
    conn.execute("INSERT INTO history_batch(seq,source,generation,cursor,received,span,gap_after,digest)
                  VALUES (?1,?2,?3,?4,max(?5,coalesce((SELECT max(received) FROM history_batch),?5)),?6,?7,?8)",
        params![event.seq,source,batch.generation,cursor,received,span,gap,blob_sha256]).map_err(|e|e.to_string())?;
    let mut insert = conn
        .prepare_cached(
            "INSERT INTO history_observation(source,span,path,observed,seq,expires,value,summary)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
        )
        .map_err(|e| e.to_string())?;
    for (path, leaf) in &batch.puts {
        let expires = leaf.ttl_ms.map(|ms| {
            i64::try_from(ms)
                .ok()
                .and_then(chrono::Duration::try_milliseconds)
                .and_then(|duration| leaf.observed_at.checked_add_signed(duration))
                .map(stamp)
                .unwrap_or_else(|| stamp(leaf.observed_at))
        });
        let value = (!leaf.unknown && !leaf.value.is_null()).then(|| leaf.value.to_string());
        insert
            .execute(params![
                source,
                span,
                path,
                stamp(leaf.observed_at),
                event.seq,
                expires,
                value,
                leaf.summary
            ])
            .map_err(|e| e.to_string())?;
    }
    // Deletions have no producer timestamp. Use local receipt as the earliest
    // witnessed removal, never guess when the underlying state changed.
    for path in &batch.removed {
        insert
            .execute(params![
                source,
                span,
                path,
                received,
                event.seq,
                Option::<String>::None,
                Option::<String>::None,
                Option::<String>::None
            ])
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
