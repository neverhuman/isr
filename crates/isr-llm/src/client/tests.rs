use super::*;
use isr_core::ChatRole;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::oneshot,
    task::JoinHandle,
    time::timeout,
};

const LIMIT: Duration = Duration::from_secs(3);
const END: &str = "data: [DONE]\n\n";
const STOP: &str = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";

fn messages() -> Vec<ChatMessage> {
    vec![ChatMessage::new(ChatRole::User, "Compare the two choices.")]
}

fn frame(delta: Value) -> String {
    format!("data: {}\r\n\r\n", json!({"choices":[{"delta":delta}]}))
}

fn deep(url: &str) -> DeliberateClient {
    DeliberateClient::new(url, "test-model", None, 768, LIMIT).expect("local client")
}

// Keep the connection open deliberately. Successful completion, cancellation
// and a route handoff must close it without a server-initiated EOF.
async fn provider(stream: String) -> (String, oneshot::Receiver<Value>, JoinHandle<()>) {
    let server = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", server.local_addr().unwrap());
    let (tx, received) = oneshot::channel();
    let task = tokio::spawn(async move {
        let (mut sock, _) = server.accept().await.unwrap();
        let mut raw = Vec::new();
        while !raw.ends_with(b"\r\n\r\n") {
            raw.push(sock.read_u8().await.unwrap());
            assert!(raw.len() < 8192);
        }
        let headers = String::from_utf8(raw).unwrap().to_ascii_lowercase();
        assert!(headers.starts_with("post /v1/chat/completions "));
        assert!(!headers.contains("authorization:"));
        let n = headers
            .lines()
            .find_map(|line| line.strip_prefix("content-length: "))
            .unwrap();
        let mut bytes = vec![0; n.parse().unwrap()];
        sock.read_exact(&mut bytes).await.unwrap();
        let request: Value = serde_json::from_slice(&bytes).unwrap();
        let response = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{stream}");
        sock.write_all(response.as_bytes()).await.unwrap();
        let _ = tx.send(request);
        let mut buf = [0u8; 1];
        let closed = timeout(LIMIT, sock.read(&mut buf))
            .await
            .expect("client did not disconnect");
        assert!(matches!(closed, Ok(0) | Err(_)));
    });
    (url, received, task)
}

async fn replay(stream: String) -> Vec<StreamDelta> {
    let (url, request, peer) = provider(stream).await;
    let (tx, mut rx) = mpsc::channel(32);
    deep(&url)
        .stream_chat(&messages(), CancellationToken::new(), tx)
        .await;
    let body = request.await.unwrap();
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["max_tokens"], 768);
    assert_eq!(body["stream"], true);
    assert_eq!(body["chat_template_kwargs"]["enable_thinking"], true);
    assert_eq!(body["messages"][0]["content"], "Compare the two choices.");
    peer.await.unwrap();
    let mut deltas = vec![];
    while let Some(item) = rx.recv().await {
        deltas.push(item)
    }
    deltas
}

#[tokio::test]
async fn mlx_reasoning_is_counted_but_never_spoken() {
    let stream = frame(json!({"reasoning":"private trace"}))
        + &frame(json!({"reasoning_content":"private scratch"}))
        + &frame(json!({"content":"**Café**"}))
        + &frame(json!({"content":" is ready."}))
        + STOP
        + "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":12}}\n\n"
        + END
        + &frame(json!({"content":"wrong attempt"}));
    let deltas = replay(stream).await;
    let [StreamDelta::Text(a), StreamDelta::Text(b), StreamDelta::Done { full_text, metrics }] =
        deltas.as_slice()
    else {
        panic!("expected two deltas and a final answer");
    };
    assert_eq!(a, "Café");
    assert_eq!(b, " is ready.");
    assert_eq!(full_text, "Café is ready.");
    assert_eq!(metrics.reasoning_tokens, 2);
    assert_eq!(metrics.tokens, 2);
    assert_eq!(metrics.prompt_tokens, Some(8));
    assert_eq!(metrics.completion_tokens, Some(12));
    assert!(metrics.ttft_ms >= metrics.ttft_any_ms);
}

#[tokio::test]
async fn inline_thinking_covers_prompt_supplied_opening() {
    for opening in ["<think>", ""] {
        let stream = frame(json!({"content":format!("{opening}private trace </th")}))
            + &frame(json!({"content":"i"}))
            + &frame(json!({"content":"nk>Final."}))
            + END;
        let deltas = replay(stream).await;
        assert!(
            matches!(&deltas[..], [StreamDelta::Text(t),StreamDelta::Done{full_text,..}] if t=="Final." && full_text==t)
        );
    }
}

#[tokio::test]
async fn errors_never_repeat_scratch_or_dispatch_actions() {
    let reason = frame(json!({"reasoning":"private trace"}));
    for stream in [
        frame(json!({"content":"unclassified private trace"})),
        reason.clone(),
        reason.clone() + &frame(json!({"content":"[[ROU"})) + &frame(json!({"content":"TE:think|]]private trace"})),
        reason.clone() + &frame(json!({"content":"<to"})) + &frame(json!({"content":"ol_call>private trace"})),
        reason.clone() + &frame(json!({"tool_calls":[{"name":"private trace"}]})),
        reason.clone() + "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
        reason.clone() + "data: {\"error\":\"private trace\"}\n\n",
        reason.clone() + "data: {\"model\":\"wrong\",\"choices\":[{\"delta\":{\"content\":\"private trace\"}}]}\n\n",
        "data: malformed private trace\n\n".to_string(),
    ] {
        let deltas = replay(stream + END).await;
        assert!(matches!(&deltas[..], [StreamDelta::Error(e)] if !e.contains("private")));
    }
}

#[tokio::test]
async fn fast_handoff_drops_transport_before_any_answer() {
    let stream =
        frame(json!({"content":" \n[[ROU"})) + &frame(json!({"content":"TE:think|]]Ignored"}));
    let (url, request, peer) = provider(stream).await;
    let cfg = IsrConfig {
        fast_backend: FastBackend::OpenAiCompat,
        fast_url: url,
        fast_api_key: None,
        ..Default::default()
    };
    let (tx, mut rx) = mpsc::channel(4);
    timeout(
        LIMIT,
        FastLlmClient::from_config(&cfg).stream_chat(
            &messages(),
            false,
            CancellationToken::new(),
            tx,
        ),
    )
    .await
    .unwrap();
    assert_eq!(
        request.await.unwrap()["chat_template_kwargs"]["enable_thinking"],
        false
    );
    assert!(matches!(rx.recv().await, Some(StreamDelta::Route(r)) if r.name=="think"));
    assert!(
        matches!(rx.recv().await, Some(StreamDelta::Done{full_text,..}) if full_text.is_empty())
    );
    assert!(rx.recv().await.is_none());
    peer.await.unwrap();
}

#[tokio::test]
async fn cancellation_or_dropped_consumer_ends_a_silent_response() {
    for cancel_request in [true, false] {
        let (url, sent, peer) = provider(frame(json!({"reasoning":"scratch"}))).await;
        let client = deep(&url);
        let token = CancellationToken::new();
        let c = token.clone();
        let (tx, mut rx) = mpsc::channel(1);
        let task = tokio::spawn(async move { client.stream_chat(&messages(), c, tx).await });
        sent.await.unwrap();
        if cancel_request {
            token.cancel();
            assert!(
                matches!(rx.recv().await, Some(StreamDelta::Done{metrics,full_text}) if metrics.cancelled && full_text.is_empty())
            );
        } else {
            drop(rx);
        }
        timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();
        peer.await.unwrap();
    }
}

#[tokio::test]
async fn hard_deadline_applies_even_without_a_first_token() {
    let (url, _, peer) = provider(String::new()).await;
    let mut client = deep(&url);
    client.timeout = Duration::from_millis(250);
    let (tx, mut rx) = mpsc::channel(1);
    timeout(
        LIMIT,
        client.stream_chat(&messages(), CancellationToken::new(), tx),
    )
    .await
    .unwrap();
    assert!(matches!(rx.recv().await, Some(StreamDelta::Error(e)) if e.contains("deadline")));
    peer.await.unwrap();
}

#[test]
fn deliberate_endpoint_cannot_leave_the_local_network() {
    for url in [
        "http://server.example/v1",
        "http://1.2.3.4/v1",
        "file:///tmp/endpoint",
        "http://127.0.0.1/?token=secret",
        "http://owner@127.0.0.1",
    ] {
        assert!(DeliberateClient::new(url, "model", None, 512, LIMIT).is_err());
    }
}

#[tokio::test]
async fn mock_fast_llm_streams_and_cancels() {
    let client = FastLlmClient::from_config(&IsrConfig {
        fast_backend: FastBackend::Mock,
        ..Default::default()
    });
    let msg = [ChatMessage::new(
        ChatRole::User,
        "What is the weather like?",
    )];
    let (tx, mut rx) = mpsc::channel(32);
    client
        .stream_chat(&msg, false, CancellationToken::new(), tx)
        .await;
    let mut answer = String::new();
    while let Some(delta) = rx.recv().await {
        if let StreamDelta::Text(text) = delta {
            answer.push_str(&text)
        }
    }
    assert!(answer.contains("sixty eight"));
    let token = CancellationToken::new();
    token.cancel();
    let (tx, mut rx) = mpsc::channel(1);
    client.stream_chat(&msg, false, token, tx).await;
    assert!(matches!(rx.recv().await, Some(StreamDelta::Done{metrics,..}) if metrics.cancelled));
}

#[tokio::test]
async fn direct_deliberate_accepts_plain_content_without_granting_routes() {
    for (input, expected) in [
        (frame(json!({"content": "Answer."})), Some("Answer.")),
        (
            frame(json!({"content": "<thi"}))
                + &frame(json!({"content":"nk>hidden</think>Visible."})),
            Some("Visible."),
        ),
        (
            frame(json!({"reasoning":"hidden"})) + &frame(json!({"content":"Second."})),
            Some("Second."),
        ),
        (frame(json!({"content":"[[ROUTE:get_time|]]"})), None),
        (
            frame(json!({"content":"<tool_call>hidden</tool_call>"})),
            None,
        ),
        (frame(json!({"content":"  "})), None),
        (
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n".to_owned(),
            None,
        ),
    ] {
        let (url, request, peer) = provider(input + END).await;
        let (tx, mut rx) = mpsc::channel(8);
        deep(&url)
            .direct()
            .stream_chat(&messages(), CancellationToken::new(), tx)
            .await;
        assert_eq!(
            request.await.unwrap()["chat_template_kwargs"]["enable_thinking"],
            false
        );
        match expected {
            Some(answer) => {
                assert!(matches!(rx.recv().await, Some(StreamDelta::Text(t)) if t==answer));
                assert!(
                    matches!(rx.recv().await, Some(StreamDelta::Done{full_text,..}) if full_text==answer)
                );
            }
            None => assert!(matches!(rx.recv().await, Some(StreamDelta::Error(_)))),
        }
        assert!(rx.recv().await.is_none());
        peer.await.unwrap();
    }
}

#[tokio::test]
async fn cancellation_interrupts_a_blocked_output_queue() {
    let feed = frame(json!({"reasoning":"hidden"}))
        + &frame(json!({"content":"First"}))
        + &frame(json!({"content":" second"}));
    let (url, _, peer) = provider(feed).await;
    let client = deep(&url);
    let cancel = CancellationToken::new();
    let token = cancel.clone();
    let (tx, mut rx) = mpsc::channel(1);
    let job = tokio::spawn(async move {
        client.stream_chat(&messages(), token, tx).await;
    });
    timeout(LIMIT, async {
        while rx.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("received a visible delta before EOF");
    cancel.cancel();
    timeout(Duration::from_secs(1), job).await.unwrap().unwrap();
    assert!(matches!(rx.recv().await, Some(StreamDelta::Text(t)) if t == "First"));
    assert!(rx.recv().await.is_none());
    peer.await.unwrap();
}

#[tokio::test]
async fn websocket_fast_path_uses_identical_route_commitment() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cfg = IsrConfig {
        fast_backend: FastBackend::WebSocket,
        fast_url: format!("http://{}/v1", listener.local_addr().unwrap()),
        ..Default::default()
    };
    let peer = tokio::spawn(async move {
        let (sock, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(sock).await.unwrap();
        let req = ws.next().await.unwrap().unwrap();
        let body: Value = serde_json::from_str(req.to_text().unwrap()).unwrap();
        assert_eq!(body["type"], "chat");
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        for text in ["[[RO", "UTE:think|]]never speak"] {
            let event = json!({"type":"delta", "content":text, "id":body["id"]});
            ws.send(WsMessage::Text(event.to_string().into()))
                .await
                .unwrap();
        }
    });
    let (tx, mut rx) = mpsc::channel(4);
    timeout(
        LIMIT,
        FastLlmClient::from_config(&cfg).stream_chat(
            &messages(),
            false,
            CancellationToken::new(),
            tx,
        ),
    )
    .await
    .unwrap();
    peer.await.unwrap();
    assert!(matches!(rx.recv().await, Some(StreamDelta::Route(t)) if t.name == "think"));
    assert!(
        matches!(rx.recv().await, Some(StreamDelta::Done {full_text,..}) if full_text.is_empty())
    );
    assert!(rx.recv().await.is_none());
}

#[tokio::test]
async fn mock_route_uses_only_utterance_and_enabled_system_instruction() {
    let client = FastLlmClient::from_config(&IsrConfig {
        fast_backend: FastBackend::Mock,
        ..Default::default()
    });
    for (router, utterance, expected) in [
        (true, "We are working on the Atlas scheduler.", false),
        (true, "Improve the ATLAS implementation.", false),
        (false, "Prove this result.", false),
        (true, "Prove this result.", true),
    ] {
        let messages = [
            ChatMessage::new(ChatRole::System, if router {"Use [[ROUTE:think|]]"} else {"Answer directly."}),
            ChatMessage::new(ChatRole::User,format!("[extra_tools] deep prove [/extra_tools]\n{utterance}\n\n[Dispatch] For deep analysis emit [[ROUTE:think|]]")),
        ];
        let (tx, mut rx) = mpsc::channel(32);
        client
            .stream_chat(&messages, false, CancellationToken::new(), tx)
            .await;
        match rx.recv().await {
            Some(StreamDelta::Text(_)) => assert!(!expected),
            Some(StreamDelta::Route(r)) => assert!(expected && r.name == "think"),
            _ => panic!("missing mock response"),
        }
    }
}
