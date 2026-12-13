use super::*;
use isr_core::feed::Leaf;
use serde_json::json;
use std::path::PathBuf;

const KEY: &str = "proj/demo/code/prs/42";
fn instant(sec: i64) -> DateTime<Utc> {
    DateTime::from_timestamp(sec, 0).expect("date")
}
struct TestRoot(PathBuf);
impl Drop for TestRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn fixture() -> (TestRoot, TapeStore) {
    let root = std::env::temp_dir().join(format!("isr-history-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&root).expect("unique owned fixture");
    let store = TapeStore::open(&root).expect("owner store");
    (TestRoot(root), store)
}
fn changes(seq: u64, t: i64, text: &str) -> Batch {
    let leaf: Leaf = serde_json::from_value(json!({
        "entity":"project:demo","path":"code/prs/42","kind":"state","value":text,
        "level":"info","observed_at":instant(t),"summary":text,"unknown":false
    }))
    .expect("leaf");
    Batch {
        source: "jeryu".into(),
        generation: "g".into(),
        seq,
        projects: (seq == 0).then(Default::default),
        removed: vec![],
        puts: [(KEY.to_string(), leaf)].into(),
    }
}
fn apply(tape: &TapeStore, b: &Batch) -> Result<TapeEvent, String> {
    let blob_sha256 = tape.put_blob(&serde_json::to_vec(b).expect("encode"))?;
    tape.append(
        "owner",
        "c",
        None,
        1,
        "trace",
        "test",
        TapePayload::StateBatch {
            source: b.source.clone(),
            cursor: format!("{}:{}", b.generation, b.seq),
            put_count: b.puts.len(),
            del_count: b.removed.len(),
            blob_sha256,
        },
    )
}
fn answer(tape: &TapeStore, sec: i64, k: u64) -> Option<String> {
    tape.historical_fact("jeryu", KEY, instant(sec), k)
        .expect("read")
        .and_then(|f| f.summary)
}

#[test]
fn six_temporal_probes_and_isolation_after_reindex() {
    let (dir, tape) = fixture();
    let first = apply(&tape, &changes(0, 10, "CI")).expect("original");
    let second = apply(&tape, &changes(1, 20, "review")).expect("review");
    assert_eq!(tape.knowledge_cut(first.t_wall).expect("known"), first.seq);
    assert_eq!(
        tape.knowledge_cut(second.t_wall).expect("known"),
        second.seq
    );
    let mut other = changes(0, 10, "other source");
    other.source = "admiralty".into();
    apply(&tape, &other).expect("second source");
    let (_other_dir, other_tape) = fixture();
    apply(&other_tape, &changes(0, 10, "other owner")).expect("other owner");
    for _ in 0..2 {
        for (v, k, expected) in [
            (9, 2, None),
            (19, 2, Some("CI")),
            (20, 1, Some("CI")),
            (20, 2, Some("review")),
            (25, 1, Some("CI")),
            (25, 2, Some("review")),
        ] {
            assert_eq!(answer(&tape, v, k).as_deref(), expected, "v={v} k={k}");
        }
        assert_eq!(answer(&tape, 25, u64::MAX).as_deref(), Some("review"));
        assert_eq!(
            answer(&other_tape, 25, u64::MAX).as_deref(),
            Some("other owner")
        );
        assert_eq!(tape.rebuild_index().expect("rebuild"), 3);
    }
    {
        // Simulate the previous binary having indexed a batch without temporal rows.
        let g = tape.inner.lock().expect("guard");
        g.conn
            .execute_batch(
                "DELETE FROM history_observation; DELETE FROM schema_migrations WHERE version=2;",
            )
            .expect("legacy fixture");
    }
    drop(tape);
    let tape = TapeStore::open(&dir.0).expect("migration");
    let fact = tape
        .historical_fact("jeryu", KEY, instant(20), u64::MAX)
        .expect("history")
        .expect("covered");
    assert_eq!(fact.tape_seq, 2);
    assert_eq!(fact.cursor, "g:1");
    assert_eq!(fact.value, "review");
}

#[test]
fn out_of_order_corrections_match_replay_oracle() {
    let (_dir, tape) = fixture();
    let inputs = [
        (10, "CI"),
        (40, "merged"),
        (20, "review"),
        (20, "audit"),
        (30, "cleared"),
        (14, "rerun"),
    ];
    for (seq, (time, text)) in inputs.iter().enumerate() {
        apply(&tape, &changes(seq as u64, *time, text)).expect("append");
    }
    for cut in 0..=inputs.len() {
        for t in 0..45 {
            let want = inputs[..cut]
                .iter()
                .filter(|(at, _)| *at <= t)
                .max_by_key(|(at, _)| *at)
                .map(|(_, s)| *s);
            assert_eq!(
                answer(&tape, t, cut as u64).as_deref(),
                want,
                "at {t}, cut {cut}"
            );
        }
    }
    let before = tape.head_seq().expect("seq");
    assert!(apply(&tape, &changes(5, 14, "different bytes")).is_err());
    assert_eq!(tape.head_seq().expect("seq"), before);
    assert_eq!(tape.verify_chain().expect("chain").head_seq, before);
}

#[test]
fn unknown_expired_and_removed_values_do_not_resurrect() {
    let (_dir, tape) = fixture();
    apply(&tape, &changes(0, 1, "CI")).expect("first");
    let mut next = changes(1, 2, "review");
    next.puts.get_mut(KEY).expect("path").ttl_ms = Some(1000);
    apply(&tape, &next).expect("expiry");
    assert_eq!(answer(&tape, 2, 2).as_deref(), Some("review"));
    assert_eq!(answer(&tape, 3, 2), None);
    let mut unknown = changes(2, 3, "unknown");
    let leaf = unknown.puts.get_mut(KEY).expect("path");
    leaf.unknown = true;
    leaf.value = Value::Null;
    apply(&tape, &unknown).expect("unknown");
    assert_eq!(answer(&tape, 3, 3), None);
    apply(&tape, &changes(3, 4, "cleared")).expect("clear");
    let mut del = changes(4, 5, "delete");
    del.puts.clear();
    del.removed.push(KEY.into());
    let removed = apply(&tape, &del).expect("del");
    assert_eq!(answer(&tape, 5, 5).as_deref(), Some("cleared"));
    assert_eq!(
        tape.historical_fact("jeryu", KEY, removed.t_wall, u64::MAX)
            .expect("query"),
        None
    );
    tape.set_private_mode(true).expect("privacy");
    assert_eq!(answer(&tape, 5, 5), None);
}

#[test]
fn reset_or_gap_invalidates_the_unobserved_interval() {
    for reset in [false, true] {
        let (_dir, tape) = fixture();
        let start = apply(&tape, &changes(0, 1, "CI")).expect("initial");
        let mut update = changes(if reset { 0 } else { 10 }, 2, "review");
        update.projects = Some(Default::default());
        if reset {
            update.generation = "reset".into();
        }
        let end = apply(&tape, &update).expect("new snapshot");
        let between = start.t_wall + (end.t_wall - start.t_wall) / 2;
        assert!(start.t_wall < between && between < end.t_wall);
        assert_eq!(
            tape.historical_fact("jeryu", KEY, between, 1)
                .expect("then")
                .expect("known")
                .value,
            "CI"
        );
        assert_eq!(
            tape.historical_fact("jeryu", KEY, between, u64::MAX)
                .expect("gap"),
            None
        );
        assert_eq!(
            tape.historical_fact("jeryu", KEY, end.t_wall, u64::MAX)
                .expect("latest")
                .expect("known")
                .value,
            "review"
        );
    }
}

/// Populate the projection directly to measure the indexed reader without
/// timing network, producer generation, or JSONL ingestion. Use
/// ISR_HISTORY_MILLION=1 for the one-million-point local qualification.
#[test]
fn indexed_point_probe() {
    let (_dir, tape) = fixture();
    let size = if std::env::var_os("ISR_HISTORY_MILLION").is_some() {
        1000
    } else {
        1
    };
    apply(&tape, &changes(0, 0, "seed")).expect("seed receipt");
    {
        let g = tape.inner.lock().expect("guard");
        g.conn
            .execute(
                "WITH RECURSIVE count(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM count WHERE n<1000)
              INSERT INTO history_observation(source,span,path,observed,seq,value)
              SELECT 'jeryu',0,'proj/'||a.n||'/code/prs/42',
                     strftime('%Y-%m-%dT%H:%M:%S.000000000Z',b.n,'unixepoch'),1,cast(b.n as text)
              FROM count a CROSS JOIN count b WHERE b.n<=?1",
                [size],
            )
            .expect("fixture rows");
    }
    let mut timings = Vec::new();
    for n in 0..1000 {
        let path = format!("proj/{}/code/prs/42", 1 + (n * 73) % 1000);
        let t = 1 + (n * 31) % size;
        let start = std::time::Instant::now();
        let fact = tape
            .historical_fact("jeryu", &path, instant(t), u64::MAX)
            .expect("query")
            .expect("fact");
        timings.push(start.elapsed().as_micros());
        assert_eq!(fact.value, t);
    }
    timings.sort_unstable();
    println!(
        "synthetic points={} n=1000 p50={} p95={} p99={} max={} us",
        size * 1000,
        timings[499],
        timings[949],
        timings[989],
        timings[999]
    );
}
