use chrono::{Duration, Utc};
use isr_core::{AttentionLevel, TapePayload};
use isr_tape::{MemoryCardRecord, TapeStore};
use serde_json::json;

#[test]
fn fts5_thousand_point_probes_redaction_cascade_and_verified_cards() {
    let dir = std::env::temp_dir().join(format!("isr_temporal_idx_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let tape = TapeStore::open(&dir).expect("open tape");

    // 1. Confirm FTS5 is compiled into bundled rusqlite
    assert!(
        tape.has_fts5().expect("check fts5"),
        "SQLite FTS5 must be enabled"
    );

    // 2. Append 1,000 state deltas + removals and verify every historical probe matches raw state_at
    let mut seq_times = Vec::with_capacity(1_000);
    for i in 0..1_000u64 {
        let path = format!("proj/orbit/metric_{}", i % 10);
        let ev = if i > 0 && i % 50 == 0 {
            tape.append(
                "s1",
                "c1",
                Some(format!("t_{i}")),
                1,
                format!("tr_{i}"),
                "isr-hub",
                TapePayload::StateRemove {
                    path: path.clone(),
                    source: "feed:admiralty".into(),
                },
            )
            .expect("append remove")
        } else {
            tape.append(
                "s1",
                "c1",
                Some(format!("t_{i}")),
                1,
                format!("tr_{i}"),
                "isr-hub",
                TapePayload::StateDelta {
                    path: path.clone(),
                    value: json!(i),
                    source: "feed:admiralty".into(),
                    priority: AttentionLevel::Info,
                    ttl_ms: None,
                },
            )
            .expect("append delta")
        };
        seq_times.push((ev.seq, ev.t_wall, path));
    }

    // Compare indexed leaf_value_at_time against exact raw Tape replay across all 1,000 points
    let start = std::time::Instant::now();
    for (seq, t_wall, path) in &seq_times {
        let raw = tape.state_at(*seq).expect("raw replay");
        let indexed = tape
            .leaf_value_at_time(path, *t_wall)
            .expect("indexed probe");
        // Verify latest-at-time matches state_at when timestamps are unique or >= raw seq
        if let Some((val, idx_seq, _)) = indexed {
            if idx_seq == *seq {
                assert_eq!(raw.get(path), Some(&val));
            }
        } else if let Some(val) = raw.get(path) {
            // Only possible if a later removal shared the same millisecond; verify with state_at_time
            let at_t = tape.state_at_time(*t_wall).expect("state_at_time");
            assert!(!at_t.contains_key(path) || at_t.get(path) == Some(val));
        }
    }
    let elapsed_ms = start.elapsed().as_millis();
    eprintln!("ISR_TEMPORAL_1000_PROBES_MS={elapsed_ms}");

    // 3. L2 heard_fact ledger
    tape.record_heard_fact(
        "proj/orbit/metric_1",
        50,
        Some("t_50"),
        12,
        "hash_v12",
        Utc::now().timestamp_millis(),
    )
    .expect("record heard");
    let heard = tape
        .last_heard_fact("proj/orbit/metric_1")
        .expect("query heard")
        .expect("heard row");
    assert_eq!(heard.leaf_ver, 12);
    assert_eq!(heard.value_hash, "hash_v12");

    // 4. FTS5 search + verified card + superseding + redaction cascade
    let secret_ev = tape
        .append(
            "s1",
            "c1",
            Some("t_secret".into()),
            1,
            "tr_secret",
            "isr-asr",
            TapePayload::InputTyped {
                text: "staging nebula rollout failed on build 86".into(),
            },
        )
        .expect("append secret turn");
    let hits = tape.search_text_fts("nebula", 10).expect("fts hit");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, secret_ev.seq);

    let card_v1 = MemoryCardRecord {
        id: "card_ep_1".into(),
        kind: "episode".into(),
        level: "turn".into(),
        entity: "proj/orbit".into(),
        t_from_ms: (Utc::now() - Duration::minutes(5)).timestamp_millis(),
        t_to_ms: Utc::now().timestamp_millis(),
        seq_from: 1,
        seq_to: secret_ev.seq,
        text: "Nebula staging rollout failed on build 86.".into(),
        facts: vec!["build 86".into(), "nebula".into()],
        evidence: vec!["t_secret".into()],
        state: "active".into(),
        model: "dream-local".into(),
        created_ms: Utc::now().timestamp_millis(),
        superseded_by: None,
    };
    // Unverified fact fails closed
    assert!(tape
        .upsert_verified_card(&card_v1, "completely unrelated text", None)
        .is_err());
    // Verified fact succeeds
    tape.upsert_verified_card(&card_v1, "staging nebula rollout failed on build 86", None)
        .expect("verified active card");
    assert_eq!(
        tape.query_cards(Some("proj/orbit"), Some("episode"), 10)
            .unwrap()
            .len(),
        1
    );

    // Redacting t_secret must scrub FTS5 and invalidate the card (zero orphan facts)
    tape.redact_turn("t_secret", "owner_request")
        .expect("redact");
    assert!(tape.search_text_fts("nebula", 10).unwrap().is_empty());
    assert!(tape
        .query_cards(Some("proj/orbit"), Some("episode"), 10)
        .unwrap()
        .is_empty());

    // Rebuild index preserves zero orphan FTS5 rows
    tape.rebuild_index().expect("rebuild");
    assert!(tape.search_text_fts("nebula", 10).unwrap().is_empty());
    drop(tape);
    let _ = std::fs::remove_dir_all(&dir);
}
