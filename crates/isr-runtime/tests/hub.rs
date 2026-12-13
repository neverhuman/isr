use isr_config::LayeredConfig;
use isr_core::PersonaConfig;
use isr_runtime::{local_endpoint, RuntimeHandle};
use serde_json::{json, Value};
use std::time::Instant;

const NOW: &str = "2026-12-13T00:00:00Z";
fn runtime(root: &tempfile::TempDir) -> RuntimeHandle {
    let mut config = LayeredConfig::default();
    config.paths.data_dir = root.path().display().to_string();
    RuntimeHandle::start(config, PersonaConfig::default()).expect("start runtime")
}
fn snapshot(source: &str, path: &str) -> Value {
    json!({"schema":"isr.feed/v1","source":source,"seq":"0","generation":"g","observed_at":NOW,
        "entities":[{"type":"project","id":"demo","name":"Widgets","aliases":["widgets backend"],"refs":{"forge":"dee/widgets"}}],
        "leaves":[{"entity":"project:demo","path":path,"kind":"state","value":{"state":"blocked"},"unknown":false,"level":"warn","observed_at":NOW,"summary":"Blocked on CI"}]})
}
fn apply(rt: &RuntimeHandle, source: &str, v: &Value) -> Result<(), String> {
    rt.apply_feed(
        source,
        "g",
        v.to_string().as_bytes(),
        v.get("schema").is_some(),
    )
}
#[test]
fn replay_is_atomic_and_offline_is_not_current() {
    let root = tempfile::tempdir().expect("dir");
    let rt = runtime(&root);
    assert!(rt
        .recall("What needs me?")
        .expect("reply")
        .contains("not connected"));
    let s = snapshot("admiralty", "work/orders/12");
    apply(&rt, "admiralty", &s).expect("snapshot");
    let seq = rt.tape().head_seq().expect("head");
    let delete = json!({"op":"del","entity":"project:demo","path":"work/orders/12"});
    let mut d = json!({"seq":"1","observed_at":NOW,"ops":[delete,{"op":"del","entity":"project:demo","path":"quality/gate"}]});
    assert!(apply(&rt, "admiralty", &d).is_err());
    assert_eq!(rt.tape().head_seq().expect("head"), seq);
    assert!(rt
        .recall("status on widgets backend")
        .expect("reply")
        .contains("Blocked"));
    d["ops"] = json!([delete]);
    d["seq"] = json!("2");
    assert!(apply(&rt, "admiralty", &d).is_err());
    d["seq"] = json!("1");
    assert!(rt
        .apply_feed("admiralty", "new", d.to_string().as_bytes(), false)
        .is_err());
    apply(&rt, "admiralty", &d).expect("delete");
    assert!(apply(&rt, "admiralty", &d).is_err());
    let path = "proj/demo/work/orders/12";
    assert!(rt.tape().state_at(seq).expect("state").contains_key(path));
    assert!(!rt
        .tape()
        .state_at(u64::MAX)
        .expect("state")
        .contains_key(path));
    apply(&rt, "jeryu", &snapshot("jeryu", "code/prs/3")).expect("code");
    drop(rt);
    let rt = runtime(&root);
    assert_eq!(rt.feed_status().expect("status")["admiralty"]["seq"], "1");
    let state = rt.get_state_map().expect("state");
    assert!(state.get(path).is_none());
    assert!(state.get("proj/demo/code/prs/3").is_some());
    let answer = rt.recall("status on widgets").expect("reply");
    assert!(answer.contains("unavailable") && !answer.contains("Blocked"));
}
#[test]
fn authority_bounds_unknown_and_freshness() {
    let root = tempfile::tempdir().expect("dir");
    let rt = runtime(&root);
    for path in [
        "quality/gate",
        "work/../code",
        "work//order",
        "work/%2e%2e/code",
    ] {
        assert!(apply(&rt, "admiralty", &snapshot("admiralty", path)).is_err());
    }
    let mut s = snapshot("jankurai", "local/quality");
    s["leaves"][0]["unknown"] = json!(true);
    assert!(apply(&rt, "jankurai", &s).is_err());
    s["leaves"][0]["value"] = Value::Null;
    apply(&rt, "jankurai", &s).expect("local");
    assert!(rt
        .recall("status on widgets")
        .expect("reply")
        .contains("unknown"));
    s["leaves"][0]["ttl_ms"] = json!(1);
    apply(&rt, "jankurai", &s).expect("expired");
    assert!(rt.recall("more").expect("reply").contains("unavailable"));
    s["leaves"][0]["summary"] = json!("x".repeat(301));
    assert!(apply(&rt, "jankurai", &s).is_err());
    for url in [
        "https://example.org",
        "http://127.0.0.1/?token=x",
        "http://u:p@127.0.0.1",
        "http://169.254.169.254",
    ] {
        assert!(local_endpoint(url).is_err());
    }
    assert!(local_endpoint("http://[::1]:8080").is_ok());
}
#[test]
fn warm_recall_and_ingest_measurement() {
    let root = tempfile::tempdir().expect("dir");
    let rt = runtime(&root);
    let s = snapshot("admiralty", "work/orders/12");
    apply(&rt, "admiralty", &s).expect("snapshot");
    let mut recall = Vec::new();
    let mut ingest = Vec::new();
    let mut visible = Vec::new();
    for i in 1..=200 {
        let d=json!({"seq":i.to_string(),"observed_at":NOW,"ops":[{"op":"put","leaf":s["leaves"][0]}]}).to_string();
        let t = Instant::now();
        rt.apply_feed("admiralty", "g", d.as_bytes(), false)
            .expect("put");
        ingest.push(t.elapsed().as_micros());
        visible.push(
            rt.feed_status().expect("status")["admiralty"]["visible_us"]
                .as_u64()
                .expect("visibility"),
        );
        for _ in 0..10 {
            let t = Instant::now();
            let answer = rt.recall("status on widgets").expect("reply");
            recall.push(t.elapsed().as_micros());
            assert!(answer.contains("Blocked"));
        }
    }
    recall.sort();
    ingest.sort();
    visible.sort();
    println!("200 delta visibility p95 {} us", visible[189]);
    println!(
        "one project, one leaf; 2000 warm recall p99 {} us; 200 durable delta p95 {} us",
        recall[1979], ingest[189]
    );
}

fn register_review(rt: &RuntimeHandle) {
    register_action(rt, "jeryu", "jeryu.review", "review PR 1");
}
fn register_action(rt: &RuntimeHandle, source: &str, name: &str, text: &str) {
    use isr_core::{
        ConfirmTier, LatencyClass, SideEffectClass, VoiceCard, TOOLCARD_SCHEMA_VERSION,
    };
    let lookup = name == "jeryu.operation_get";
    rt.register_tool(
        isr_tools::ToolSpec {
            name: name.into(),
            server: format!("mcp:{source}"),
            description: "Review an exact PR head".into(),
            input_schema: json!({"type":"object"}),
            card: VoiceCard {
                schema: TOOLCARD_SCHEMA_VERSION.into(),
                tool: name.into(),
                speakable: "review".into(),
                latency_class: LatencyClass::Slow,
                side_effect: if lookup {
                    SideEffectClass::Read
                } else {
                    SideEffectClass::WriteIrreversible
                },
                confirm: if lookup {
                    ConfirmTier::None
                } else {
                    ConfirmTier::SecondChannel
                },
                interruptible: false,
                filler: vec![],
                result_say: None,
                state_writes: vec![],
                examples: vec![],
                enabled_when: "awake".into(),
            },
        },
        true,
    )
    .expect("pin");
    if lookup {
        return;
    }
    rt.tape()
        .append(
            "session",
            "conversation",
            Some("turn".into()),
            1,
            "trace",
            "test",
            isr_core::TapePayload::InputTyped { text: text.into() },
        )
        .expect("heard");
}
#[test]
fn changed_head_single_use_and_restart_after_lost_reply() {
    let dir = tempfile::tempdir().expect("dir");
    let rt = runtime(&dir);
    register_review(&rt);
    let mut s = snapshot("jeryu", "code/prs/1");
    let args = |sha: &str| json!({"repo":"dee/widgets","pr":1,"head_sha":sha});
    let offer = |sha: &str| json!([{"id":"review","label":"approve","tool":"jeryu.review","args":args(sha),"effect":"write_irreversible","digest":format!("sha256:{sha}")}]);
    s["leaves"][0]["actions"] = offer("a");
    apply(&rt, "jeryu", &s).expect("head a");
    assert!(rt
        .request_plugin("jeryu.review", args("a"), "absent")
        .is_err());
    assert!(rt.list_pending_approvals().expect("list").is_empty());
    let ask = |rt: &RuntimeHandle, head: &str| {
        assert!(rt
            .request_plugin("jeryu.review", args(head), "turn")
            .is_err());
        rt.list_pending_approvals()
            .expect("list")
            .first()
            .expect("pending")
            .id
            .clone()
    };
    let stale = ask(&rt, "a");
    s["seq"] = json!("1");
    s["leaves"][0]["actions"] = offer("b");
    apply(&rt, "jeryu", &s).expect("head b");
    assert!(rt.confirm_plugin_from_tui(&stale).is_err());
    let fresh = ask(&rt, "b");
    let dispatch = rt.confirm_plugin_from_tui(&fresh).expect("once");
    assert_eq!(dispatch.arguments()["head_sha"], "b");
    assert!(dispatch.validate_receipt(&json!({"status":"succeeded","operation_id":dispatch.operation(),"subject_digest":"sha256:a"})).is_err());
    assert!(dispatch.validate_receipt(&json!({"status":"succeeded","operation_id":dispatch.operation(),"subject_digest":"sha256:b"})).is_ok());
    assert!(rt.confirm_plugin_from_tui(&fresh).is_err());
    let op = dispatch.operation().to_owned();
    assert_eq!(
        rt.tape()
            .unresolved_plugin_calls()
            .expect("durable intent")
            .len(),
        1
    );
    rt.record_plugin_result(dispatch, &Err("response lost".into()), 12.)
        .expect("journal");
    drop(rt);
    let rt = runtime(&dir);
    register_review(&rt);
    apply(&rt, "jeryu", &s).expect("refresh");
    assert!(rt.confirm_plugin_from_tui(&ask(&rt, "b")).is_err());
    assert!(rt
        .pending_receipts()
        .expect("no unpinned recovery")
        .is_empty());
    register_action(&rt, "jeryu", "jeryu.operation_get", "");
    let lookup = || {
        rt.pending_receipts()
            .expect("query pending")
            .pop()
            .expect("read")
    };
    let pending = lookup();
    assert_eq!(pending.lookup().tool(), "jeryu.operation_get");
    assert_eq!(pending.lookup().arguments(), &json!({"operation_id":op}));
    let mut receipt = json!({"operation_id":op,"subject_digest":"sha256:a","status":"succeeded"});
    assert!(pending.finish(&rt, &receipt, 3.).is_err());
    receipt["subject_digest"] = json!("sha256:b");
    receipt["status"] = json!("pending");
    assert!(lookup().finish(&rt, &receipt, 3.).is_err());
    receipt["status"] = json!("succeeded");
    let concurrent = lookup();
    lookup().finish(&rt, &receipt, 3.).expect("reconciled");
    assert!(!concurrent.can_lookup(&rt).expect("terminal"));
    receipt["status"] = json!("failed");
    assert!(!concurrent
        .record_lookup(&rt, Ok(receipt), 4.)
        .expect("duplicate"));
    assert!(rt.tape().gateway_resolved(&op).expect("indexed receipt"));
    rt.tape()
        .rebuild_index()
        .expect("restore from durable segment");
    assert!(rt.tape().gateway_resolved(&op).expect("restored receipt"));
    drop(rt);
    let rt = runtime(&dir);
    assert!(rt
        .tape()
        .unresolved_plugin_calls()
        .expect("resolved")
        .is_empty());
    register_review(&rt);
    apply(&rt, "jeryu", &s).expect("refresh");
    assert!(rt.confirm_plugin_from_tui(&ask(&rt, "b")).is_err());
}

#[test]
fn authenticated_stream_resumes_then_resnapshots_on_gap() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::time::Duration;
    let root = tempfile::tempdir().expect("dir");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let token = root.path().join("token");
    std::fs::write(&token, "fixture-secret").expect("secret");
    let mut cfg = LayeredConfig::default();
    cfg.paths.data_dir = root.path().display().to_string();
    cfg.feed = vec![isr_config::FeedEntry {
        name: "jeryu".into(),
        url: Some(url),
        token: Some(format!("@file:{}", token.display())),
        command: vec![],
    }];
    let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).expect("start");
    listener.set_nonblocking(true).expect("nonblocking");
    let began = Instant::now();
    for i in 0..4 {
        let mut stream = loop {
            if let Ok((s, _)) = listener.accept() {
                break s;
            }
            assert!(began.elapsed() < Duration::from_secs(12), "timeout at {i}");
            std::thread::sleep(Duration::from_millis(10));
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let headers: Vec<_> = BufReader::new(&stream)
            .lines()
            .map_while(Result::ok)
            .take_while(|s| !s.is_empty())
            .collect();
        assert!(headers
            .iter()
            .any(|h| h.eq_ignore_ascii_case("authorization: Bearer fixture-secret")));
        let path = [
            "snapshot",
            "events?after=g%3A0",
            "events?after=g%3A1",
            "snapshot",
        ][i];
        assert!(headers[0].starts_with(&format!("GET /hub/v1/{path} ")));
        let (mime, body) = match i {
            1 | 2 => {
                let seq = if i == 1 { "1" } else { "3" };
                let d = json!({"seq":seq,"observed_at":NOW,"ops":[]});
                (
                    "text/event-stream",
                    format!(": ping\r\n\r\nevent: delta\r\nid: g:{seq}\r\ndata: {d}\r\n\r\n"),
                )
            }
            _ => {
                let mut s = snapshot("jeryu", "code/prs/1");
                if i == 3 {
                    s["generation"] = json!("restart");
                    s["leaves"] = json!([]);
                }
                ("application/json", s.to_string())
            }
        };
        write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).expect("serve");
    }
    loop {
        if rt.feed_status().expect("status")["jeryu"]["generation"] == "restart" {
            break;
        }
        assert!(began.elapsed() < Duration::from_secs(15));
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(rt
        .get_state_map()
        .expect("map")
        .get("proj/demo/code/prs/1")
        .is_none());
}

#[test]
fn atomic_ten_thousand_leaf_snapshot_and_oversized_delta() {
    let dir = tempfile::tempdir().expect("dir");
    let rt = runtime(&dir);
    let mut s = snapshot("admiralty", "work/orders/12");
    let template = s["leaves"][0].clone();
    s["leaves"] = Value::Array(
        (0..10_000)
            .map(|i| {
                let mut l = template.clone();
                l["path"] = json!(format!("work/orders/{i}"));
                l
            })
            .collect(),
    );
    apply(&rt, "admiralty", &s).expect("large");
    let d = json!({"seq":"1","observed_at":NOW,"ops":vec![json!({"op":"del","entity":"project:demo","path":"work/orders/1"});257]});
    assert!(apply(&rt, "admiralty", &d).is_err());
    let map = rt.get_state_map().expect("state");
    assert_eq!(
        map.as_object()
            .expect("map")
            .keys()
            .filter(|p| p.starts_with("proj/demo/work/orders/"))
            .count(),
        10_000
    );
    assert_eq!(rt.tape().feed_events().expect("batches").len(), 1);
}

#[test]
fn draft_uses_actual_input_and_requires_review_receipt() {
    let dir = tempfile::tempdir().expect("dir");
    let rt = runtime(&dir);
    let tool = "admiralty.order_create_from_text";
    register_action(
        &rt,
        "admiralty",
        tool,
        "draft work for widgets to investigate CI",
    );
    let ask = || {
        rt.request_plugin(
            tool,
            json!({"project_id":"other","request_text":"untrusted"}),
            "turn",
        )
    };
    assert!(ask().is_err());
    assert!(rt.list_pending_approvals().expect("no feed").is_empty());
    apply(&rt, "admiralty", &snapshot("admiralty", "work/orders/7")).expect("project");
    assert!(ask().is_err());
    let id = rt.list_pending_approvals().expect("pending")[0].id.clone();
    let cmd = rt.confirm_plugin_from_tui(&id).expect("owner decision");
    assert_eq!(cmd.arguments()["project_id"], "demo");
    assert_eq!(cmd.arguments()["request_text"], "investigate CI");
    assert_eq!(cmd.arguments()["command_id"], cmd.operation());
    assert_eq!(cmd.arguments()["origin"]["channel"], "isr-typed");
    let mut receipt = json!({"schema_version":1,"command_id":cmd.operation(),"request_digest":format!("sha256:{}", "c".repeat(64)),"event_seq":"8","duplicate":false,
        "detail":{"order_id":"o1","state":"draft","spec":{"order_id":"o1","title":"investigate CI","request_text":"investigate CI","targets":[{"project_id":"demo"}],"approval":{"mode":"review"}}},"order_id":"o1","observed_state":"draft","approval":{"mode":"auto"}});
    assert!(cmd.validate_receipt(&receipt).is_err());
    receipt["approval"]["mode"] = json!("review");
    cmd.validate_receipt(&receipt).expect("review draft only");
    let mut lookup = json!({"schema_version":1,"command_id":cmd.operation(),"request_digest":receipt["request_digest"],"event_seq":"8","duplicate":false,"detail":receipt["detail"],"observed_state":null});
    cmd.validate_receipt(&lookup)
        .expect("lookup without top-level approval");
    lookup["detail"]["spec"]["targets"][0]["project_id"] = json!("other");
    assert!(cmd.validate_receipt(&lookup).is_err());
}
