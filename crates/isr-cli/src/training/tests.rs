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
    open_fixture(t, id, clip_len);
    close_fixture(t, id);
}

fn open_fixture(t: &TapeStore, id: &str, clip_len: usize) {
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
}

fn close_fixture(t: &TapeStore, id: &str) {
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

#[test]
fn waveform_preserves_signed_extrema_and_falls_back_to_jsr_live_until_commit() {
    let tmp = tempfile::tempdir().unwrap();
    let tape = TapeStore::open(tmp.path()).unwrap();
    fixture(&tape, "voice", 8);
    let mut view = tape.project_turn("voice").unwrap().unwrap();
    view.asr_commit = None;
    let mut samples = vec![0i16; 4097];
    samples[..4].copy_from_slice(&[i16::MIN, i16::MAX, 600, 300]);
    samples[4096] = -100;
    let pcm: Vec<_> = samples.into_iter().flat_map(i16::to_le_bytes).collect();
    let live = Waveform::from_pcm(&pcm, &view);
    assert_eq!(live.duration_ms, 257);
    assert_eq!(live.peaks.len(), 2048);
    assert_eq!(live.peaks[0], (i16::MIN, i16::MAX));
    assert_eq!(live.peaks[1], (300, 600));
    assert_eq!(live.peaks[2047], (-100, 0));
    assert_eq!(live.source, "JSR live");
    assert_eq!(live.words[0].text, "hello");
    assert_eq!(live.words[0].confidence, None);

    view.asr_commit = Some("Hello there".into());
    view.asr_words = [("Hello", 0.75), ("there", 1.1)]
        .into_iter()
        .map(|(word, score)| isr_core::TapeWordConfidence {
            word: word.into(),
            confidence: Some(score),
        })
        .collect();
    let commit = Waveform::from_pcm(&pcm, &view);
    assert_eq!(commit.peaks, live.peaks);
    assert_eq!(commit.source, "JSR commit");
    assert_eq!(commit.words[0].confidence, Some(0.75));
    assert_eq!(commit.words[1].confidence, None);
    assert!(commit
        .words
        .iter()
        .all(|w| w.start_ms.is_none() && w.end_ms.is_none()));
}

fn decode_fixture(pcm: &[u8]) -> Result<(String, Vec<WaveWord>), String> {
    assert_eq!(pcm, &[123; 8]);
    Ok(("Hello there".into(), untimed("Hello there")))
}

#[test]
fn offline_asr_updates_display_once_without_approving_or_replacing_jsr() {
    let tmp = tempfile::tempdir().unwrap();
    let tape = TapeStore::open(tmp.path()).unwrap();
    let ds = DatasetStore::open(tmp.path()).unwrap();
    fixture(&tape, "skipped", 8);
    fixture(&tape, "invalid", 6);
    fixture(&tape, "missing", 0);
    fixture(&tape, "voice", 8);
    append(
        &tape,
        "skipped",
        TapePayload::HumanLabel {
            target_turn_id: "skipped".into(),
            decision: "discarded".into(),
            edited_text: None,
            blind_pair_choice: None,
        },
    );
    let head = tape.head_seq().unwrap();
    let before = load_rows(&tape, &ds).unwrap().remove(0);
    let jsr = before.waveform.unwrap();
    assert_eq!(jsr.source, "JSR commit");
    assert_eq!(jsr.words[0].text, "Hello!");
    let ran = offline::batch(tmp.path(), None, decode_fixture).unwrap();
    assert_eq!(
        (ran.decoded, ran.skipped, ran.cached, ran.failed),
        (1, 2, 0, 0)
    );
    let again = offline::batch(tmp.path(), None, |_| panic!("unexpected repeat decode")).unwrap();
    assert_eq!((again.decoded, again.skipped, again.cached), (0, 2, 1));
    let missing = offline::batch(tmp.path(), Some("missing"), |_| panic!("missing clip")).unwrap();
    assert_eq!(missing.skipped, 1);

    let row = load_rows(&tape, &ds).unwrap().remove(0);
    assert_eq!(row.live, "hello");
    assert_eq!(row.refined, "Hello!");
    assert!(row.offline_asr.contains("Hello there"));
    let wave = row.waveform.unwrap();
    assert_eq!(wave.peaks, jsr.peaks);
    assert_eq!(wave.source, "Whisper large-v3");
    assert_eq!(wave.words[1].text, "there");
    assert!(!row.offline_proposal);
    assert!(row.target.is_empty() && row.reviewer.is_empty());
    assert_eq!(row.label, None);
    assert_eq!(tape.head_seq().unwrap(), head);
    assert!(ds.read_all().unwrap().is_empty());
}

#[test]
fn stale_or_corrupt_offline_cache_reverts_to_jsr_and_can_be_recomputed() {
    let tmp = tempfile::tempdir().unwrap();
    let tape = TapeStore::open(tmp.path()).unwrap();
    let ds = DatasetStore::open(tmp.path()).unwrap();
    fixture(&tape, "voice", 8);
    let path = isr_tape::offline_transcript_path(tmp.path(), "voice");
    offline::batch(tmp.path(), None, decode_fixture).unwrap();
    let original: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let reject = |bytes: &[u8]| {
        fs::write(&path, bytes).unwrap();
        let row = load_rows(&tape, &ds).unwrap().remove(0);
        assert!(row.offline_asr.is_empty());
        assert_eq!(row.waveform.unwrap().source, "JSR commit");
    };
    for field in [
        "turn_id",
        "prompt_sha256",
        "clip_sha256",
        "model_sha256",
        "recipe",
    ] {
        let mut stale = original.clone();
        stale[field] = json!("stale");
        reject(&serde_json::to_vec(&stale).unwrap());
    }
    for (field, value) in [("confidence", json!(-0.1)), ("text", json!("different"))] {
        let mut corrupt = original.clone();
        corrupt["words"][0][field] = value;
        reject(&serde_json::to_vec(&corrupt).unwrap());
    }
    reject(b"{");
    let failed = offline::batch(tmp.path(), None, |_| Err("decode failed".into())).unwrap();
    assert_eq!((failed.decoded, failed.failed, failed.cached), (0, 1, 0));
    assert!(load_rows(&tape, &ds).unwrap()[0].offline_asr.is_empty());
    let repaired = offline::batch(tmp.path(), None, decode_fixture).unwrap();
    assert_eq!((repaired.decoded, repaired.cached), (1, 0));
    assert!(load_rows(&tape, &ds).unwrap()[0]
        .offline_asr
        .contains("Hello there"));
}

#[test]
fn redaction_prevents_or_purges_offline_results_even_during_recognition() {
    for during in [true, false] {
        let tmp = tempfile::tempdir().unwrap();
        let tape = TapeStore::open(tmp.path()).unwrap();
        fixture(&tape, "voice", 8);
        let path = isr_tape::offline_transcript_path(tmp.path(), "voice");
        let summary = offline::batch(tmp.path(), None, |pcm| {
            if during {
                tape.redact_turn("voice", "test").unwrap();
            }
            decode_fixture(pcm)
        })
        .unwrap();
        if !during {
            assert_eq!(summary.decoded, 1);
            assert!(path.is_file());
            tape.redact_turn("voice", "test").unwrap();
        } else {
            assert_eq!((summary.decoded, summary.skipped), (0, 1));
        }
        assert!(!path.exists());
        let next = offline::batch(tmp.path(), Some("voice"), |_| panic!("redacted turn")).unwrap();
        assert_eq!(next.skipped, 1);
    }
}

#[test]
fn whisper_confidence_uses_weakest_lexical_piece_and_bounds_word_times() {
    let segments = json!({"transcription": [
        {"text":" Evening!", "offsets":{"from":20,"to":260}, "tokens":[
            {"id":50257,"text":"[_BEG_]","p":0.01},
            {"id":123,"text":" Eve","p":0.85},
            {"id":99,"text":"n","p":0.62},
            {"id":63,"text":"ing","p":0.95},
            {"id":1,"text":"!","p":0.02}
        ]},
        {"text":" Nine", "offsets":{"from":280,"to":800}, "tokens":[
            {"id":8,"text":" Nine","p":1.1}
        ]},
        {"text":" ten", "offsets":{"from":900,"to":900}, "tokens":[]}
    ]});
    let (text, words) =
        offline::parse_output(&serde_json::to_vec(&segments).unwrap(), 450).unwrap();
    assert_eq!(text, "Evening! Nine ten");
    assert_eq!(words.len(), 3);
    assert_eq!(words[0].confidence, Some(0.62));
    assert_eq!((words[0].start_ms, words[0].end_ms), (Some(20), Some(260)));
    assert_eq!(words[1].confidence, None);
    assert_eq!((words[1].start_ms, words[1].end_ms), (Some(280), Some(450)));
    assert_eq!((words[2].start_ms, words[2].end_ms), (None, None));
}

#[test]
fn whisper_rejects_invalid_text_and_does_not_guess_alignment() {
    assert!(offline::parse_output(b"{", 500).is_err());
    assert!(offline::parse_output(br#"{"transcription":[]}"#, 500).is_err());
    let parse = |text: &str| {
        let json = json!({"transcription":[{
            "text": text, "offsets":{"from":0,"to":100},
            "tokens":[{"id":44,"text":" Hello","p":0.7}]
        }]});
        offline::parse_output(&serde_json::to_vec(&json).unwrap(), 500)
    };
    for text in [
        "",
        "   ",
        "[BLANK_AUDIO]",
        "[private]",
        "[redacted]",
        "Hi\x1b",
        &"x".repeat(32769),
    ] {
        assert!(parse(text).is_err());
    }
    let (text, words) = parse(" Hello  again").unwrap();
    assert_eq!(text, "Hello again");
    assert_eq!(words.len(), 2);
    assert!(words
        .iter()
        .all(|w| w.confidence.is_none() && w.start_ms.is_none() && w.end_ms.is_none()));
}

#[test]
fn whisper_reports_live_work_drains_new_arrivals_and_retries_failures() {
    let d = tempfile::tempdir().unwrap();
    let tape = TapeStore::open(d.path()).unwrap();
    fixture(&tape, "old", 8);
    fixture(&tape, "new", 8);
    open_fixture(&tape, "still-speaking", 8);
    let mut seen = Vec::new();
    let result = offline::batch(d.path(), None, |pcm| {
        let q = queue::snapshot(d.path()).queue;
        assert_eq!(q.stage, queue::Stage::Decoding);
        assert!(queue::lock(d.path()).is_err());
        seen.push((q.current.unwrap(), q.waiting));
        if seen.len() == 1 {
            close_fixture(&tape, "still-speaking");
            fixture(&tape, "arrival", 8);
            return Err("unusable audio".into());
        }
        decode_fixture(pcm)
    })
    .unwrap();
    assert_eq!((result.decoded, result.failed, result.skipped), (3, 1, 0));
    assert_eq!(
        seen,
        [
            (queue::key("new"), 1),
            (queue::key("old"), 0),
            (queue::key("arrival"), 1),
            (queue::key("still-speaking"), 0)
        ]
    );
    let done = queue::snapshot(d.path()).queue;
    assert!(!done.running());
    assert_eq!(done.failed, [queue::key("new")]);
    let retry = offline::batch(d.path(), None, decode_fixture).unwrap();
    assert_eq!((retry.decoded, retry.cached), (1, 3));
    assert!(queue::snapshot(d.path()).queue.failed.is_empty());
}
