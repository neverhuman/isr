use super::*;
use isr_core::{DeliveryAlignment, InputEvidenceLevel, LatencyStats};
use serde_json::{json, Value};
use std::fs;

fn append(t: &TapeStore, id: &str, payload: TapePayload) {
    t.append(
        "test-session",
        "test-conversation",
        Some(id.into()),
        1,
        "test",
        "test",
        payload,
    )
    .unwrap();
}

fn fixture(t: &TapeStore, id: &str, clip_len: usize) {
    let messages = vec![
        ChatMessage::new(ChatRole::System,"You are River.\nRules:\n- Speak briefly.\n\nAvailable tools (test):\n- list\n\nStanding system state:\nOffice"),
        ChatMessage::new(ChatRole::User,"[system_state_data] noon [/system_state_data]\nhello"),
    ];
    let prompt_blob_sha256 = t.put_blob(&serde_json::to_vec(&messages).unwrap()).unwrap();
    if clip_len > 0 {
        append(
            t,
            id,
            TapePayload::AudioClipRef {
                channel: "mic-pcm16le-16000".into(),
                relpath: "unused".into(),
                sample_start: 12,
                sample_end: 16,
                sha256: t.put_blob(&vec![123; clip_len]).unwrap(),
            },
        );
    }
    append(
        t,
        id,
        TapePayload::AsrEndpoint {
            raw_live_text: "hello".into(),
            mic_sample_start: 12,
            mic_sample_end: 16,
            live_ms: 52.,
            hangover_ms: 320,
        },
    );
    append(
        t,
        id,
        TapePayload::ProfileBound {
            persona_sha256: "persona-at-turn".into(),
            mission_sha256: "mission-at-turn".into(),
            instant_table_sha256: None,
        },
    );
    append(
        t,
        id,
        TapePayload::LlmRequest {
            role: "fast".into(),
            model_id: "fixture".into(),
            adapter_gen: None,
            prompt_format_id: "v1".into(),
            prompt_blob_sha256,
            catalog_sha256: String::new(),
            digest_sha256: String::new(),
            state_digest_preview: "noon".into(),
            evidence_level: InputEvidenceLevel::IsrRequestExact,
            observed_through_seq: 0,
        },
    );
    append(
        t,
        id,
        TapePayload::TtsPlayed {
            spoken_text: "Good".into(),
            unspoken_text: "day!".into(),
            played_samples: 3200,
            alignment: DeliveryAlignment::Interp,
            evidence_grade: DeliveryEvidenceGrade::RenderedPcm,
            device_latency_ms: 0.,
            loopback_wer: None,
        },
    );
    append(
        t,
        id,
        TapePayload::TurnClose {
            outcome: TurnOutcome::Interrupted,
            latencies: LatencyStats {
                e2e_speech_to_audio_ms: 220.,
                ..Default::default()
            },
            tokens: 3,
            tool_hops: 0,
            segments: 1,
        },
    );
    append(
        t,
        id,
        TapePayload::AsrCommit {
            text: "Hello!".into(),
            words: vec![],
            commit_ms: 55.,
        },
    );
}

#[test]
#[cfg(unix)]
fn retained_audio_and_proposals_roundtrip_without_replacing_live_evidence() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let t = TapeStore::open(tmp.path()).unwrap();
    let ds = DatasetStore::open(tmp.path()).unwrap();
    fixture(&t, "first", 8);
    let out = tmp.path().join("handoff");
    export(&t, &ds, "first", &out).unwrap();
    assert!(export(&t, &ds, "first", &out).is_err());
    assert_eq!(fs::metadata(&out).unwrap().permissions().mode() & 0o077, 0);
    let wav = fs::read(out.join("clip.wav")).unwrap();
    assert_eq!(&wav[44..], &[123; 8]);
    assert_eq!(&wav[24..28], &16000u32.to_le_bytes());
    let record: Value =
        serde_json::from_slice(&fs::read(out.join("record.json")).unwrap()).unwrap();
    assert_eq!(record["mission_sha256"], "mission-at-turn");
    assert_eq!(record["goals"], "- Speak briefly.");
    assert_eq!(record["state"], "Office\nnoon");
    assert_eq!(record["generated"], "Good day!");
    assert_eq!(record["turn"]["spoken_text"], "Good");
    let file = out.join("review.json");
    let mut proposal: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    assert!(import(&t, &ds, &file).is_err());
    for (k, v) in [
        ("asr_model", "test-asr"),
        ("transcript", "Hello there"),
        ("reviewer", "test-judge"),
        ("critique", "Shorter"),
        ("target", "Hi!"),
    ] {
        proposal[k] = json!(v);
    }
    let mut wrong = proposal.clone();
    wrong["clip_sha256"] = json!("wrong");
    fs::write(&file, wrong.to_string()).unwrap();
    assert!(import(&t, &ds, &file).is_err());
    fs::write(&file, proposal.to_string()).unwrap();
    import(&t, &ds, &file).unwrap();
    drop(t);
    let t = TapeStore::open(tmp.path()).unwrap();
    let rows = load_rows(&t, &ds).unwrap();
    let r = &rows[0];
    assert!(r.interrupted);
    assert_eq!(r.latency_ms, Some(220.));
    assert_eq!(r.live, "hello");
    assert_eq!(r.refined, "Hello!");
    assert!(r.offline_asr.contains("Hello there"));
    assert_eq!(r.target, "Hi!");
    assert_eq!(r.label, None);
    assert!(ds.read_all().unwrap().is_empty());
    t.verify_chain().unwrap();
    let before = t.turn_revisions();
    t.redact_turn("first", "test").unwrap();
    assert_ne!(t.turn_revisions().1, before.1);
    assert!(load_rows(&t, &ds).unwrap().is_empty());
    assert!(import(&t, &ds, &file).is_err());
    assert!(t
        .get_blob(&sha256_hex(proposal.to_string().as_bytes()))
        .unwrap()
        .is_none());
}

#[test]
fn late_labels_do_not_reorder_records_or_restore_private_clips() {
    let tmp = tempfile::tempdir().unwrap();
    let t = TapeStore::open(tmp.path()).unwrap();
    let ds = DatasetStore::open(tmp.path()).unwrap();
    fixture(&t, "first", 8);
    fixture(&t, "second", 6);
    fixture(&t, "third", 0);
    t.set_private_mode(true).unwrap();
    fixture(&t, "private", 8);
    assert!(load_rows(&t, &ds).unwrap().is_empty());
    t.set_private_mode(false).unwrap();
    append(
        &t,
        "first",
        TapePayload::HumanLabel {
            target_turn_id: "first".into(),
            decision: "discarded".into(),
            edited_text: None,
            blind_pair_choice: None,
        },
    );
    let rows = load_rows(&t, &ds).unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].turn_id, "third");
    assert_eq!(rows[0].audio, "No ASR clip retained");
    assert_eq!(rows[1].audio, "Invalid ASR clip");
    assert_eq!(rows[2].label, Some(false));
    for id in ["first", "second", "third", "private"] {
        assert!(export(&t, &ds, id, &tmp.path().join("no-export")).is_err());
    }
}

#[test]
fn redaction_excludes_legacy_rows_even_after_review_and_early_commit() {
    let tmp = tempfile::tempdir().unwrap();
    let t = TapeStore::open(tmp.path()).unwrap();
    let ds = DatasetStore::open(tmp.path()).unwrap();
    fixture(&t, "id", 8);
    let ev = Evidence::read(&t, "id", Supplement::default())
        .unwrap()
        .unwrap();
    let record = isr_core::TurnRecord::new(
        "id".into(),
        "test-session".into(),
        "hello".into(),
        ev.messages,
        vec![],
        "fixture".into(),
        "Good day!".into(),
        "Good".into(),
        true,
        Some(200),
        None,
        LatencyStats::default(),
    );
    ds.append(&DatasetEntry::AsrCommitUpdate {
        turn_id: "id".into(),
        asr_commit: "Hello!".into(),
        asr_words: vec![],
        commit_ms: 32.,
    })
    .unwrap();
    ds.append(&DatasetEntry::Turn(Box::new(record))).unwrap();
    ds.append(&DatasetEntry::HumanOverride {
        turn_id: "id".into(),
        train_worthy: true,
        edited_ideal_response: Some("Hello back!".into()),
    })
    .unwrap();
    let out = tmp.path().join("export");
    assert_eq!(export_dataset(&t, &ds, &out).unwrap().sft_train_rows, 1);
    let path = out.join("sft/train.jsonl");
    let training = fs::read_to_string(&path).unwrap();
    assert!(training.contains("[system_state_data] noon [/system_state_data]\\nHello!"));
    assert!(training.contains("Hello back!"));
    t.redact_turn("id", "test").unwrap();
    assert_eq!(export_dataset(&t, &ds, &out).unwrap().sft_train_rows, 0);
    assert!(fs::read_to_string(&path).unwrap().is_empty());
    assert!(load_rows(&t, &ds).unwrap().is_empty());
}
