use super::*;
use isr_tools::cards::{Decision, Status};

const QUESTION: &str = "What is your CPU usage?";
const CPU: &str = "host/power/cpu_pct";

fn turn(n: u64, path: &str, question: &str) -> Vec<TapeEvent> {
    let id = format!("turn-{n}");
    let start = n * 20 + 1;
    let preview =
        json!({"leaves":[{"path":path,"value":42.375,"ver":n+1,"source":"telemetry"}]}).to_string();
    let rows = [
        (
            "isr-cli",
            P::InputTyped {
                text: question.to_owned(),
            },
        ),
        (
            "isr-tools",
            P::ToolCall {
                call_id: format!("call-{n}"),
                operation_id: format!("op-{n}"),
                tool_name: "state.query".into(),
                args: json!({"prefix":path}),
                codec: "route_json".into(),
                card_sha256: query_hash().expect("state.query"),
                tainted: false,
                cited_utterance_seq: Some(start),
            },
        ),
        (
            "isr-tools",
            P::ToolResult {
                call_id: format!("call-{n}"),
                operation_id: format!("op-{n}"),
                ok: true,
                outcome_unknown: false,
                result_blob_sha256: sha256_hex(preview.as_bytes()),
                preview,
                latency_ms: 1.,
                state_writes: vec![],
            },
        ),
        (
            "isr-runtime",
            P::TurnClose {
                outcome: TurnOutcome::Completed,
                latencies: Default::default(),
                tokens: 6,
                tool_hops: 1,
                segments: 1,
            },
        ),
        (
            "isr-critic",
            P::LoopOutcome {
                turn_id: id.clone(),
                reward: 0.9,
                signals: vec![],
                verified: true,
            },
        ),
    ];
    rows.into_iter()
        .enumerate()
        .map(|(i, (src, payload))| {
            TapeEvent::seal(
                start + i as u64,
                String::new(),
                0,
                chrono::DateTime::UNIX_EPOCH,
                "session".into(),
                "conversation".into(),
                Some(id.clone()),
                0,
                "trace".into(),
                src.into(),
                payload,
            )
            .expect("seal")
        })
        .collect()
}

fn repeated() -> Vec<TapeEvent> {
    (0..3).flat_map(|n| turn(n, CPU, QUESTION)).collect()
}

#[test]
fn verified_turns_only_generate_dormant_live_queries() {
    let rows = repeated();
    assert!(mine_reflexes(&rows[..10]).is_empty());
    let mined = mine_reflexes(&rows);
    assert_eq!(mined, mine_reflexes(&rows));
    let [candidate] = mined.as_slice() else {
        panic!("expected one candidate")
    };
    assert_eq!(candidate.path, CPU);
    assert_eq!(candidate.evidence_turn_ids, ["turn-0", "turn-1", "turn-2"]);
    assert!(!candidate.toml.contains("42.375"));
    let mut catalog = Catalog::default();
    catalog
        .add_toml(&candidate.toml)
        .expect("proposal compiles");
    assert_eq!(catalog.status(&candidate.id), Some(Status::Shadow));
    for _ in 0..5 {
        assert!(
            matches!(catalog.route(QUESTION,|_|None,|_|Some((json!(35.5),0))),
            Decision::Assist{reason,..} if reason=="shadow")
        );
        assert!(catalog.feedback(&candidate.id, QUESTION, true));
    }
    let resolved = catalog.route(
        QUESTION,
        |_| None,
        |path| (path == CPU).then(|| (json!(15.9), 0)),
    );
    assert!(matches!(resolved,Decision::Assist{reason,..} if reason=="shadow"));
}

#[test]
fn rejects_unsafe_incomplete_unverified_and_replayed_reads() {
    let rows = repeated();
    let refused = |mut changed: Vec<TapeEvent>| {
        for e in &mut changed {
            e.entry_sha256 = e.compute_hash().expect("hash");
        }
        assert!(mine_reflexes(&changed).is_empty());
    };
    for i in 0..5 {
        let mut short = rows.clone();
        short.remove(i);
        refused(short);
        let mut replay = rows.clone();
        replay.insert(i, rows[i].clone());
        refused(replay);
    }
    for change in 0..12 {
        let mut bad = rows.clone();
        match (&mut bad[1].payload, change) {
            (P::ToolCall { tainted, .. }, 0) => *tainted = true,
            (P::ToolCall { tool_name, .. }, 1) => *tool_name = "state.put".into(),
            (P::ToolCall { card_sha256, .. }, 2) => card_sha256.clear(),
            (
                P::ToolCall {
                    cited_utterance_seq,
                    ..
                },
                3,
            ) => *cited_utterance_seq = Some(9),
            _ => {}
        }
        match (&mut bad[2].payload, change) {
            (
                P::ToolResult {
                    outcome_unknown, ..
                },
                4,
            ) => *outcome_unknown = true,
            (P::ToolResult { state_writes, .. }, 5) => state_writes.push(CPU.into()),
            (
                P::ToolResult {
                    result_blob_sha256, ..
                },
                6,
            ) => result_blob_sha256.clear(),
            (P::ToolResult { call_id, .. }, 7) => call_id.clear(),
            _ => {}
        }
        match (&mut bad[4].payload, change) {
            (P::LoopOutcome { verified, .. }, 8) => *verified = false,
            (P::LoopOutcome { signals, .. }, 9) => signals.push("repair_marker".into()),
            (_, 10) => bad[0].src = "plugin".into(),
            (_, 11) => {
                if let P::TurnClose { outcome, .. } = &mut bad[3].payload {
                    *outcome = TurnOutcome::Private
                }
            }
            _ => {}
        }
        refused(bad);
    }
}

#[test]
fn competing_targets_sensitive_text_and_prefix_results_abstain() {
    let mut rows = repeated();
    rows.extend(turn(3, "host/power/rss_mb", QUESTION));
    assert!(mine_reflexes(&rows).is_empty());
    for unsafe_query in [
        "What is sk-secret",
        "Read my password",
        "Please deploy it",
        "Show CPU and delete history",
    ] {
        let rows: Vec<_> = (0..3).flat_map(|n| turn(n, CPU, unsafe_query)).collect();
        assert!(mine_reflexes(&rows).is_empty());
    }
    for value in [Value::Null, json!({"unsafe":"free text"}), json!("stop")] {
        let raw =
            json!({"leaves":[{"path":CPU,"ver":1,"source":"telemetry","value":value}]}).to_string();
        assert!(scalar(&raw, &sha256_hex(raw.as_bytes()), CPU).is_none());
    }
    let raw = json!({"leaves":[{"path":CPU,"ver":1,"source":"telemetry","value":1}]}).to_string();
    assert!(scalar(&raw, &sha256_hex(raw.as_bytes()), "host/power").is_none());
}

#[test]
fn speech_needs_matching_refinement_and_rejection_retracts_evidence() {
    let mut rows = repeated();
    let mut voice = rows[0].clone();
    voice.payload = P::AsrEndpoint {
        raw_live_text: QUESTION.into(),
        mic_sample_start: 0,
        mic_sample_end: 1000,
        live_ms: 10.,
        hangover_ms: 2,
    };
    voice.entry_sha256 = voice.compute_hash().expect("seal endpoint");
    rows[0] = voice.clone();
    assert!(mine_reflexes(&rows).is_empty());
    voice.seq = 6;
    voice.payload = P::AsrCommit {
        text: QUESTION.into(),
        words: QUESTION
            .split_whitespace()
            .map(|s| isr_core::TapeWordConfidence {
                word: s.to_owned(),
                confidence: Some(0.98),
            })
            .collect(),
        commit_ms: 120.,
    };
    voice.entry_sha256 = voice.compute_hash().expect("seal refinement");
    rows.insert(5, voice);
    assert_eq!(mine_reflexes(&rows).len(), 1);
    if let P::AsrCommit { words, .. } = &mut rows[5].payload {
        words[0].confidence = None;
    }
    rows[5].entry_sha256 = rows[5].compute_hash().expect("seal");
    assert!(mine_reflexes(&rows).is_empty());
    let mut rows = repeated();
    let mut discard = rows[0].clone();
    discard.turn_id = None;
    discard.payload = P::HumanLabel {
        target_turn_id: "turn-2".into(),
        decision: "discarded".into(),
        edited_text: None,
        blind_pair_choice: None,
    };
    discard.entry_sha256 = discard.compute_hash().expect("seal label");
    rows.push(discard);
    assert!(mine_reflexes(&rows).is_empty());
}

#[test]
fn mined_answers_require_independent_comparisons_and_explicit_review() {
    let candidate = mine_reflexes(&repeated()).remove(0);
    let id = &candidate.id;
    let mut c = Catalog::default();
    assert!(c
        .add_toml(&candidate.toml.replace("candidate", "active"))
        .is_err());
    c.add_toml(&candidate.toml).expect("proposal");
    for i in 0..20 {
        let v = json!(20 + i % 3);
        c.route(QUESTION, |_| None, |_| Some((v.clone(), 0)));
        assert!(c.approve_mined(id).is_err());
        assert!(c.compare_shadow(id, QUESTION, &v, i != 0));
        assert!(!c.compare_shadow(id, QUESTION, &v, true));
    }
    assert_eq!(c.status(id), Some(Status::Shadow));
    let mut failed = c.clone();
    failed.route(QUESTION, |_| None, |_| Some((json!(9), 0)));
    assert!(failed.compare_shadow(id, QUESTION, &json!(9), false));
    assert!(failed.approve_mined(id).is_err());
    failed.route(QUESTION, |_| None, |_| Some((json!(9), 0)));
    assert!(!failed.compare_shadow(id, QUESTION, &json!(8), true));
    assert_eq!(failed.status(id), Some(Status::Quarantined));
    c.approve_mined(id).expect("95 percent and three values");
    assert!(
        matches!(c.route(QUESTION,|_|None,|_|Some((json!(27),0))),Decision::Hit{text,..} if text.contains("27"))
    );
}
