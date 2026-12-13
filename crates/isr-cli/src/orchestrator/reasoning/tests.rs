use super::*;

fn app() -> (tempfile::TempDir, VoiceOrchestrator, AppState) {
    let dir = tempfile::tempdir().unwrap();
    let (o, a) = VoiceOrchestrator::build_headless_for_test(dir.path().to_owned()).unwrap();
    (dir, o, a)
}

async fn settle(o: &mut VoiceOrchestrator, a: &mut AppState) {
    let started = Instant::now();
    while o.active.is_some() {
        assert!(started.elapsed() < Duration::from_secs(55));
        o.poll_response(a);
        o.poll_tts_and_completion(a);
        tokio::time::sleep(Duration::from_millis(4)).await;
    }
}

#[tokio::test]
#[ignore = "explicit synthetic lab on an isolated loopback MLX server"]
async fn real_deep_smoke() {
    let _dir = tempfile::tempdir().unwrap();
    let cfg = IsrConfig {
        jsr_model_dir: None,
        data_dir: _dir.path().to_owned(),
        no_audio: true,
        apple_voice_processing: false,
        wav_input: None,
        ws_bridge: None,
        fast_backend: FastBackend::Mock,
        teacher_provider: isr_core::TeacherProvider::Mock,
        allow_cloud: false,
        ..Default::default()
    };
    let (mut o, mut a) = VoiceOrchestrator::build_inner(cfg, false).unwrap();
    assert!(
        o.tts.is_some(),
        "Install XSR before running this opt-in test"
    );
    o.deliberate = Some(
        Service::new(
            &std::env::var("ISR_TEST_DEEP_URL").unwrap(),
            MODEL,
            None,
            true,
            350,
            false,
        )
        .unwrap(),
    );
    let automatic = std::env::var_os("ISR_TEST_FAST_URL").is_some();
    let start = Instant::now();
    if automatic {
        let url = std::env::var("ISR_TEST_FAST_URL").unwrap();
        assert!(url.starts_with("http://127.0.0.1:"));
        o.fast_llm = FastLlmClient::from_config(&IsrConfig {
            fast_url: url,
            fast_backend: FastBackend::OpenAiCompat,
            fast_model: "mlx-community/Qwen3.5-4B-4bit".into(),
            fast_api_key: None,
            fast_max_tokens: 64,
            fast_temperature: 0.,
            enable_thinking: false,
            ..Default::default()
        });
        o.submit_typed_text("Design a migration plan across three live databases with conflicting schemas and no downtime. Compare strategies and justify rollback.".into(),&mut a);
    } else {
        o.submit_typed_text("Think carefully, a train travels 120 miles in two hours. What is its average speed? Answer in one short sentence.".into(),&mut a);
        assert!(o.active.as_ref().unwrap().progress.started.is_some());
    }
    let mut first = None;
    while let Some(act) = &o.active {
        if !act.full_response.is_empty() && first.is_none() {
            first = Some(start.elapsed().as_millis());
        }
        assert!(start.elapsed() < Duration::from_secs(55));
        o.poll_response(&mut a);
        o.poll_tts_and_completion(&mut a);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let t = a.turns.last().unwrap();
    println!(
        "deep first={first:?} end={:?}, badge={:?}, visible={:?}",
        start.elapsed(),
        t.tool_badge,
        t.assistant_spoken
    );
    assert!(t
        .tool_badge
        .as_deref()
        .is_some_and(|b| b.starts_with("Deep answer")));
    assert!(
        automatic
            || t.assistant_spoken.contains("60")
            || t.assistant_spoken.to_lowercase().contains("sixty")
    );
    println!(
        "endpoint to first XSR audio {:.1} ms",
        t.latencies.e2e_speech_to_audio_ms
    );
    assert!(t.latencies.e2e_speech_to_audio_ms > 0.);
    assert!(!t.assistant_spoken.contains("<think>"));
}

#[test]
fn single_scheduled_acknowledgement_stops_when_an_answer_arrives() {
    let now = Instant::now();
    let mut p = Progress {
        bridge_at: Some(now + Duration::from_millis(350)),
        ..Default::default()
    };
    assert!(p.notice(now, "hello").is_none());
    assert_eq!(
        p.notice(now + Duration::from_millis(350), "think carefully about x"),
        Some("Let me think that through. ")
    );
    assert!(p.notice(now + Duration::from_secs(9), "hello").is_none());
    let mut p = Progress {
        bridge_at: Some(now),
        answer_ms: Some(53),
        ..Default::default()
    };
    assert!(p.notice(now, "hello").is_none());
    for q in [
        "don't think deeply about x",
        "who said think carefully",
        "think carefully",
        "think deeply; stop",
    ] {
        assert!(!explicit(q));
    }
}

#[test]
fn no_history_or_tools_cross_the_tunnel() {
    let compiled = vec![
        ChatMessage::new(ChatRole::System, "dangerous catalog"),
        ChatMessage::new(ChatRole::User, "past question"),
        ChatMessage::new(ChatRole::Assistant, "past reply"),
        ChatMessage::new(ChatRole::User, "[extra_tools] hidden command"),
    ];
    for tunnel in [false, true] {
        let msgs = answer_messages(
            "current question",
            &compiled,
            &["appointment".into()],
            "telemetry",
            tunnel,
        );
        let data = serde_json::to_string(&msgs).unwrap();
        assert!(!data.contains("hidden command") && !data.contains("dangerous catalog"));
        for secret in ["past question", "past reply", "appointment", "telemetry"] {
            assert_eq!(data.contains(secret), !tunnel);
        }
        assert_eq!(data.matches("current question").count(), 1);
    }
    assert!(Service::new("http://10.0.0.5:8080/v1", MODEL, None, true, 350, false).is_err());
}

#[tokio::test]
async fn bound_identity_recall_rotation_and_private_isolation() {
    let (_dir, mut o, mut a) = app();
    let rt = o.runtime.clone().unwrap();
    let (sid, cid, _) = rt.current_ids().unwrap();
    assert_eq!((&o.session_id, &o.conversation_id), (&sid, &cid));
    o.submit_typed_text("We are working on the Atlas scheduler".into(), &mut a);
    settle(&mut o, &mut a).await;
    o.submit_typed_text("What are we working on?".into(), &mut a);
    assert!(o.active.is_none());
    let d = a.turns.last().unwrap();
    assert!(
        d.assistant_spoken.contains("Atlas"),
        "{}",
        d.assistant_spoken
    );
    assert_eq!(d.tool_badge.as_deref(), Some("reflex:session.recall"));
    o.new_session(&mut a);
    assert_ne!(o.session_id, sid);
    assert_eq!(rt.current_ids().unwrap().0, o.session_id);
    o.submit_typed_text("Previous session summary".into(), &mut a);
    assert!(a.turns.last().unwrap().assistant_spoken.contains("Atlas"));
    o.toggle_private_mode(&mut a);
    o.submit_typed_text("Previous session summary".into(), &mut a);
    assert!(!a.turns.last().unwrap().assistant_spoken.contains("Atlas"));
}

#[tokio::test]
async fn no_model_never_promises_deeper_work() {
    let (_dir, mut o, mut a) = app();
    o.submit_typed_text(
        "Use the deep model to compare the two designs.".into(),
        &mut a,
    );
    settle(&mut o, &mut a).await;
    assert_eq!(a.turns.last().unwrap().assistant_spoken, OFFLINE);
    assert_eq!(a.dataset_turns, 0);
}
#[tokio::test]
#[ignore = "opt-in development set with a local standard Qwen 4B"]
async fn real_fast_routes() {
    let (_dir, o, _a) = app();
    let rt = o.runtime.as_ref().unwrap();
    let url = std::env::var("ISR_TEST_FAST_URL").unwrap();
    assert!(url.starts_with("http://127.0.0.1:"));
    let model = FastLlmClient::from_config(&IsrConfig {
        fast_url: url,
        fast_backend: FastBackend::OpenAiCompat,
        fast_model: "mlx-community/Qwen3.5-4B-4bit".into(),
        fast_api_key: None,
        fast_max_tokens: 64,
        fast_temperature: 0.,
        enable_thinking: false,
        ..Default::default()
    });
    let mut tp = 0;
    let mut hybrid = 0;
    let mut fp = 0;
    for (i,q) in [
        "What is the capital of France?",
        "Give me a friendly synonym for happy.",
        "How many minutes are there in two hours?",
        "Tell me a one sentence joke about a penguin.",
        "What is a cache in one sentence?",
        "Which is bigger, nine or twelve?",
        "Explain why there are infinitely many prime numbers with a rigorous proof.",
        "Design a migration plan across three live databases with conflicting schemas and no downtime. Compare strategies and justify rollback.",
        "Analyze the tradeoffs among cost, recall and p95 latency for two competing retrieval architectures. Derive a decision rule.",
        "A process can crash before or after committing a transaction. Prove which retry strategy prevents duplicate external payments and explain its limits.",
        "Compare three ways to allocate 200 hours between testing and development subject to a nonlinear risk curve. Derive your assumptions.",
        "Derive the optimal stopping rule for the secretary problem and show why the success probability approaches one over e."
        ,"What language is spoken in Brazil?",
        "Give me a catchy name for a cafe.",
        "How many inches in one foot?",
        "What does mathematical proof mean?",
        "Explain the difference between a bus and a train in one sentence.",
        "Name a color that goes well with blue.",
        "Prove that the square root of two is irrational.",
        "Derive a recurrence for how many ways there are to climb n stairs taking one or two steps.",
        "Design a resilient backup process for three sites with unreliable links. Compare costs and recovery times.",
        "Analyze the tradeoffs of adding an index under an unpredictable write workload with strict latency constraints.",
        "Build an optimal weekly schedule for five people covering seven night shifts with no consecutive nights. Justify fairness.",
        "A room contains a hundred people. Determine the probability precisely two share a birthday and explain your reasoning."
    ].iter().enumerate(){
        let mut msgs=rt.served_prompt(q,&[],isr_mind::CodecKind::RouteTag).unwrap().compiled.messages;
        configure_router(&mut msgs,true);
        let (tx,mut rx)=mpsc::channel(96);
        let t=Instant::now();
        let cancel=CancellationToken::new();
        let task=model.stream_chat(&msgs,false,cancel.clone(),tx);
        tokio::pin!(task);
        let out=tokio::select!{ _=&mut task=>rx.recv().await, first=rx.recv()=>first };
        let elapsed=t.elapsed().as_millis();
        cancel.cancel();
        let vote=matches!(&out,Some(StreamDelta::Route(tool)) if matches!(tool.name.as_str(),"think"|"escalate_deep"));
        println!("router {i} deep={vote} first={elapsed}ms {out:?}");
        assert!(matches!(out,Some(StreamDelta::Text(_) | StreamDelta::Route(_))));
        let expected=i%12>=6;
        if vote && !expected {fp+=1;} else if vote {tp+=1;}
        if expected == (vote || structural(q)) { hybrid+=1; }
    }
    println!("all tp={tp}/12 fp={fp}/12 combined correct {hybrid}/24");
}

#[tokio::test]
async fn one_handoff_keeps_original_request_and_cancels_both_streams() {
    let (_dir, mut o, mut a) = app();
    let stalled = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", stalled.local_addr().unwrap());
    o.deliberate = Some(Service::new(&url, MODEL, None, true, 350, false).unwrap());
    let request = "Evaluate two database migration strategies";
    o.submit_typed_text(request.into(), &mut a);
    let turn = o.active.as_mut().unwrap();
    let fast = turn.cancel.clone();
    let gen = turn.gen;
    let (tx, rx) = mpsc::channel(4);
    turn.llm_rx = rx;
    tx.try_send(StreamDelta::Route(RoutedTool {
        name: "think".into(),
        arguments: serde_json::json!({"query":"replace the actual request"}),
    }))
    .unwrap();
    tx.try_send(StreamDelta::Text("stale answer".into()))
        .unwrap();
    o.poll_response(&mut a);
    assert!(fast.is_cancelled() && tx.is_closed());
    let turn = o.active.as_ref().unwrap();
    let deep = turn.cancel.clone();
    assert_eq!(turn.gen, gen);
    assert_eq!(turn.prompt_messages.len(), 2);
    assert_eq!(turn.prompt_messages[1].content, request);
    assert!(!deep.is_cancelled());
    assert!(turn.full_response.is_empty());
    o.trigger_manual_interrupt(&mut a);
    assert!(deep.is_cancelled() && o.active.is_none());
    o.poll_response(&mut a);
    assert!(a.turns.last().unwrap().assistant_spoken.is_empty());
}

#[tokio::test]
async fn privacy_epoch_revokes_a_live_deep_turn_and_quick_and_external_stay_fast() {
    let (_dir, mut o, mut a) = app();
    let stalled = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", stalled.local_addr().unwrap());
    o.deliberate = Some(Service::new(&url, MODEL, None, true, 350, false).unwrap());
    o.submit_typed_text(
        "Prove that the square root of two is irrational".into(),
        &mut a,
    );
    let turn = o.active.as_ref().unwrap();
    assert!(turn.progress.started.is_some());
    let deep = turn.cancel.clone();
    let rt = o.runtime.clone().unwrap();
    rt.set_private_mode(true, "tui_key").unwrap();
    rt.set_private_mode(false, "tui_key").unwrap();
    o.poll_response(&mut a);
    assert!(deep.is_cancelled() && o.active.is_none());
    for (local, text) in [
        (
            true,
            "Quick answer, what is a rigorous proof in mathematics?",
        ),
        (false, "Think carefully and compare strategies"),
    ] {
        o.submit_text(text.into(), &mut a, local);
        let turn = o.active.as_ref().unwrap();
        assert!(!turn.progress.allowed && turn.progress.started.is_none());
        assert!(!turn
            .prompt_messages
            .iter()
            .any(|m| m.content.contains("[Dispatch]")));
        o.trigger_manual_interrupt(&mut a);
    }
    assert!(!structural(
        "Don't prove that the square root of two is irrational"
    ));
}
