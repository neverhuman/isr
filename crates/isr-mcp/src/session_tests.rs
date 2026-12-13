use super::*;
use isr_config::LayeredConfig;
use isr_core::PersonaConfig;

const SESSION: &str = "ssssssssssssssssssssssssssssssss";
const EDITOR: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
const MCP: &str = "mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmm";

#[test]
fn independent_owner_credentials_are_required() {
    let owner = || Some(EDITOR.to_owned());
    let token = || Some(SESSION.to_owned());
    assert_eq!(
        owner_tokens(true, owner(), token(), Some(MCP)),
        (owner(), token())
    );
    assert_eq!(owner_tokens(false, owner(), token(), None), (None, None));
    assert_eq!(owner_tokens(true, token(), token(), None), (None, None));
    assert_eq!(
        owner_tokens(true, owner(), token(), Some(SESSION)),
        (owner(), None)
    );
    assert_eq!(
        owner_tokens(true, owner(), Some("short".into()), None),
        (owner(), None)
    );
    assert_eq!(owner_tokens(true, None, None, None), (None, None));
}

#[tokio::test]
async fn session_api_reads_the_live_profile_without_dispatching() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = LayeredConfig::default();
    cfg.paths.data_dir = dir.path().display().to_string();
    let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).unwrap();
    let first = rt.current_ids().unwrap().0;
    rt.process_text_turn(
        "We are working on the Atlas scheduler.",
        "I understand.",
        "mock",
        "user_typed",
    )
    .unwrap();
    let (current, _, _) = rt.rotate_session().unwrap();
    rt.process_text_turn(
        "We decided to use the green cable.",
        "I understand.",
        "mock",
        "user_typed",
    )
    .unwrap();
    let before = rt.tape().head_seq().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = McpServer::new(rt.clone(), "mcp:http");
    let runtime = rt.clone();
    let worker = tokio::spawn(async move {
        let mut disabled = true;
        while let Ok((socket, _)) = listener.accept().await {
            let _ = handle_http_conn(
                socket,
                server.clone(),
                runtime.clone(),
                Some(MCP),
                Some(EDITOR),
                (!disabled).then_some(SESSION),
            )
            .await;
            disabled = false;
        }
    });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(3))
        .build()
        .unwrap();
    let url = format!("{base}/owner/session");
    let post = |token: &str| client.post(&url).bearer_auth(token);
    let request = |q: &str| post(SESSION).json(&json!({"query":q}));
    let summary = || request("last session summary");
    assert_eq!(summary().send().await.unwrap().status(), 404);
    for token in [EDITOR, MCP] {
        assert_eq!(
            post(token)
                .json(&json!({"query":"recap"}))
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
    }
    assert_eq!(
        summary()
            .header("Origin", "http://localhost")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        summary()
            .header("Host", "localhost")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        client
            .get(&url)
            .bearer_auth(SESSION)
            .send()
            .await
            .unwrap()
            .status(),
        400
    );
    for req in [
        post(SESSION).json(&json!({"query":"recap","role":"owner"})),
        post(SESSION).json(&json!(["session summary"])),
        request("stop the current task"),
        request("recap\n"),
        request(&"x".repeat(257)),
        request(&"x".repeat(1124)),
    ] {
        let reply = req.send().await.unwrap();
        assert_eq!(reply.status(), 400);
        assert!(!reply.text().await.unwrap().contains("Atlas"));
    }

    let prior = summary().send().await.unwrap();
    assert_eq!(prior.headers()["cache-control"], "no-store");
    assert!(!prior.headers().contains_key("access-control-allow-origin"));
    let prior = prior.json::<Value>().await.unwrap();
    assert_eq!(prior["session_id"], first);
    assert!(prior["spoken"]
        .as_str()
        .unwrap()
        .contains("Atlas scheduler"));
    assert_eq!(prior["source_seqs"].as_array().unwrap().len(), 1);
    let decision = request("what did we decide")
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(decision["session_id"], current);
    assert_eq!(decision["kind"], "decisions");
    assert!(decision["spoken"].as_str().unwrap().contains("green cable"));

    let rpc = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"isr_do","arguments":{"utterance":"last session summary"}}});
    let mcp = || client.post(format!("{base}/mcp")).json(&rpc);
    assert_eq!(
        mcp().bearer_auth(SESSION).send().await.unwrap().status(),
        401
    );
    let result = mcp()
        .bearer_auth(MCP)
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(result["result"]["isError"], true);
    assert!(!result.to_string().contains("Atlas"));
    assert_eq!(rt.tape().head_seq().unwrap(), before);
    rt.set_private_mode(true, "user").unwrap();
    let private = summary().send().await.unwrap();
    assert_eq!(private.status(), 403);
    assert_eq!(
        private.json::<Value>().await.unwrap(),
        json!({"error":"private"})
    );
    worker.abort();
}
