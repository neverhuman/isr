//! Real loopback HTTP and SSE, no production service or credentials.
use isr_config::{LayeredConfig, McpServerEntry};
use isr_core::{sha256_hex, PersonaConfig, TapePayload};
use isr_mcp::McpClientHub;
use isr_runtime::RuntimeHandle;
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    time::Duration,
};

#[tokio::test]
async fn lost_review_response_reconciles_with_one_read_and_no_second_write() {
    exercise_recovery(false).await;
}

#[tokio::test]
async fn restart_reconciles_once_after_a_lost_write_reply_and_unavailable_lookup() {
    exercise_recovery(true).await;
}

async fn exercise_recovery(restart: bool) {
    let catalog = json!({"tools":[{"name":"jeryu.review","inputSchema":{"type":"object"}},{"name":"operation_get","inputSchema":{"type":"object"}}]});
    let pin = sha256_hex(catalog.to_string().as_bytes());
    let server = TcpListener::bind("127.0.0.1:0").expect("bind test service");
    let url = format!("http://{}/mcp", server.local_addr().expect("port"));
    let service = std::thread::spawn(move || {
        let mut operation = Value::Null;
        for step in 0..if restart { 9 } else { 5 } {
            let (mut client, _) = server.accept().expect("loopback");
            client
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set timeout");
            let mut reader = BufReader::new(&client);
            let headers: Vec<_> = reader
                .by_ref()
                .lines()
                .map_while(Result::ok)
                .take_while(|l| !l.is_empty())
                .map(|s| s.to_lowercase())
                .collect();
            assert!(headers
                .iter()
                .any(|h| h == "authorization: bearer test-only"));
            if !matches!(step, 0 | 5) {
                assert!(headers.iter().any(|h| h == "mcp-session-id: test-session"));
            }
            let size = headers
                .iter()
                .find_map(|l| l.strip_prefix("content-length: "))
                .expect("length")
                .parse::<usize>()
                .expect("size");
            let mut buf = vec![0; size];
            reader.read_exact(&mut buf).expect("read request");
            let req: Value = serde_json::from_slice(&buf).expect("parse JSON");
            let result = match step {
                0 | 5 => {
                    assert_eq!(req["method"], "initialize");
                    json!({"protocolVersion":"2025-11-25","capabilities":{"tools":{}}})
                }
                1 | 6 => {
                    assert_eq!(req["method"], "notifications/initialized");
                    write!(client, "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
                        .expect("notify");
                    continue;
                }
                2 | 7 => {
                    assert_eq!(req["method"], "tools/list");
                    catalog.clone()
                }
                3 => {
                    assert_eq!(req["params"]["name"], "jeryu.review");
                    assert_eq!(req["params"]["arguments"]["head_sha"], "revision-b");
                    operation = req["params"]["arguments"]["operation_id"].clone();
                    assert!(operation.is_string());
                    continue; // Server accepted the review but disconnected before returning a receipt.
                }
                _ => {
                    assert_eq!(req["params"]["name"], "operation_get");
                    assert_eq!(req["params"]["arguments"]["operation_id"], operation);
                    if restart && step == 4 {
                        // No receipt available until the client is restarted.
                        continue;
                    }
                    json!({"structuredContent":{"status":"succeeded","subject_digest":"review-v2","operation_id":operation}})
                }
            };
            let reply = json!({"jsonrpc":"2.0","id":req["id"],"result":result});
            let body = format!("event: message\r\ndata: {reply}\r\n\r\n");
            write!(client,"HTTP/1.1 200 OK\r\nMcp-Session-Id: test-session\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).expect("reply");
        }
    });
    let root = tempfile::tempdir().expect("dir");
    let secret = root.path().join("token");
    std::fs::write(&secret, "test-only").expect("write fixture token");
    let mut cfg = LayeredConfig::default();
    cfg.paths.data_dir = root.path().display().to_string();
    let rt = RuntimeHandle::start(cfg.clone(), PersonaConfig::default()).expect("runtime");
    let hub = McpClientHub::new();
    let entry = McpServerEntry {
        name: "jeryu".into(),
        command: vec![],
        env: Default::default(),
        state: vec![],
        events: vec![],
        allow: vec![],
        allow_page: false,
        url: Some(url),
        token: Some(format!("@file:{}", secret.display())),
        pin_sha256: Some(pin),
        trusted_reads: vec!["operation_get".into()],
    };
    hub.attach_server(&entry, &rt).expect("discover catalog");
    let args = json!({"head_sha":"revision-a","pr":1,"repo":"dee/widgets"});
    let now = "2026-12-13T00:00:00Z";
    let mut snapshot = json!({"schema":"isr.feed/v1","source":"jeryu","generation":"a","seq":"1","observed_at":now,
        "entities":[{"type":"project","id":"widgets","name":"Widgets"}],
        "leaves":[{"entity":"project:widgets","kind":"state","path":"code/prs/1","observed_at":now,"value":"waiting","level":"warn","unknown":false,
        "actions":[{"id":"review","label":"Review","tool":"jeryu.review","args":args,"effect":"write_irreversible","digest":"review-v1"}]}]});
    let producer = |source: &str, path: &str, description: &str, value: Value| {
        json!({"schema":"isr.feed/v1","source":source,"generation":"a","seq":"1","observed_at":now,
        "entities":[{"type":"project","id":"widgets","name":"Widgets"}],
        "leaves":[{"entity":"project:widgets","kind":"state","path":path,"observed_at":now,"value":value,"level":"warn","unknown":false,"summary":description}]})
    };
    let load = |rt: &RuntimeHandle, s: &Value| {
        rt.apply_feed(
            s["source"].as_str().expect("source"),
            "a",
            s.to_string().as_bytes(),
            true,
        )
        .expect("ingest")
    };
    load(
        &rt,
        &producer(
            "admiralty",
            "work/orders/7",
            "Order seven blocked on PR one",
            json!({"state":"blocked"}),
        ),
    );
    snapshot["leaves"][0]["summary"] = json!("PR one checks failed");
    rt.apply_feed("jeryu", "a", snapshot.to_string().as_bytes(), true)
        .expect("snapshot");
    let brief = rt.recall("status on widgets").expect("drilldown");
    assert!(brief.contains("blocked") && brief.contains("checks failed"));
    rt.tape()
        .append(
            "s",
            "c",
            Some("t".into()),
            1,
            "trace",
            "input",
            TapePayload::InputTyped {
                text: "approve PR 1".into(),
            },
        )
        .expect("heard");
    assert!(rt.request_plugin("jeryu.review", args, "t").is_err());
    let id = rt.list_pending_approvals().expect("list")[0].id.clone();
    snapshot["seq"] = json!("2");
    let fresh = json!({"head_sha":"revision-b","pr":1,"repo":"dee/widgets"});
    snapshot["leaves"][0]["actions"][0]["args"] = fresh.clone();
    snapshot["leaves"][0]["actions"][0]["digest"] = json!("review-v2");
    snapshot["leaves"][0]["summary"] = json!("New head ready for review");
    load(&rt, &snapshot);
    assert!(rt.confirm_plugin_from_tui(&id).is_err());
    assert!(rt.request_plugin("jeryu.review", fresh, "t").is_err());
    let id = rt.list_pending_approvals().expect("pending")[0].id.clone();
    let d = rt.confirm_plugin_from_tui(&id).expect("local confirmation");
    let result = hub.call_namespaced_async(&rt, d, 4000).await;
    let rt = if restart {
        assert!(result.is_err());
        assert_eq!(
            rt.tape().unresolved_plugin_calls().expect("intent").len(),
            1
        );
        drop(hub);
        drop(rt);
        let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).expect("restart");
        rt.tape().rebuild_index().expect("rebuild from journal");
        let hub = McpClientHub::new();
        assert_eq!(hub.reconcile_pending(&rt).await.expect("untrusted"), 0);
        hub.attach_server(&entry, &rt).expect("verify pins again");
        assert_eq!(hub.reconcile_pending(&rt).await.expect("recover"), 1);
        assert_eq!(hub.reconcile_pending(&rt).await.expect("duplicate"), 0);
        rt
    } else {
        assert_eq!(result.expect("reconciled")["status"], "succeeded");
        rt
    };
    assert!(rt
        .tape()
        .unresolved_plugin_calls()
        .expect("journal")
        .is_empty());
    assert!(rt.confirm_plugin_from_tui(&id).is_err());
    load(
        &rt,
        &producer(
            "jankurai",
            "local/audit",
            "Obsolete score 99",
            json!({"score_freshness":"stale"}),
        ),
    );
    let mut delivery = producer(
        "jeryu",
        "code/prs/1",
        "PR one merged",
        json!({"state":"merged"}),
    );
    delivery["seq"] = json!("3");
    delivery["leaves"].as_array_mut().expect("leaves").push(
        producer(
            "jeryu",
            "code/deploy/staging",
            "Staging failed",
            json!({"state":"failed"}),
        )["leaves"][0]
            .clone(),
    );
    delivery["leaves"].as_array_mut().expect("leaves").push(
        producer(
            "jeryu",
            "code/deploy/production",
            "Production unchanged",
            json!({"state":"unchanged"}),
        )["leaves"][0]
            .clone(),
    );
    load(&rt, &delivery);
    if restart {
        assert!(rt
            .recall("go deeper")
            .expect("no active project")
            .contains("Which project"));
        rt.recall("status on widgets").expect("select project");
    }
    let facts = rt.recall("go deeper").expect("facts");
    assert!(
        facts.contains("merged")
            && facts.contains("Staging failed")
            && facts.contains("Production unchanged")
            && facts.contains("stale")
            && !facts.contains("99"),
        "{facts}"
    );
    service.join().expect("fixture assertions");
}
