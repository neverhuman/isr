//! Speech-first chat streaming. The local deliberate role shares the HTTP
//! transport but has an independent credential, deadline and visibility policy.
use std::net::IpAddr;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use isr_core::{ChatMessage, FastBackend, IsrConfig, RoutedTool};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

mod output;
mod sse;
use output::Output;

#[derive(Debug, Clone, Default)]
pub struct FastLlmMetrics {
    /// Request submitted to first nonempty delta (including hidden reasoning).
    pub ttft_any_ms: f64,
    /// Request submitted to first spoken text, excluding route and think markers.
    pub ttft_ms: f64,
    pub total_ms: f64,
    /// Number of content deltas. Only provider usage gives actual token counts.
    pub tokens: usize,
    /// Number of reasoning deltas. Their text is never returned.
    pub reasoning_tokens: usize,
    pub prompt_tokens: Option<usize>,
    pub completion_tokens: Option<usize>,
    pub decode_tok_s: f64,
    pub cancelled: bool,
}

#[derive(Debug, Clone)]
pub enum StreamDelta {
    Text(String),
    /// A validated fast-model control. Deliberate responses cannot invoke tools.
    Route(RoutedTool),
    Done {
        full_text: String,
        metrics: FastLlmMetrics,
    },
    Error(String),
}

#[derive(Clone)]
pub struct FastLlmClient {
    backend: FastBackend,
    base_url: String,
    model: String,
    api_key: Option<String>,
    enable_thinking: bool,
    max_tokens: u32,
    temperature: f32,
    http: Result<reqwest::Client, &'static str>,
}

impl std::fmt::Debug for FastLlmClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastLlmClient")
            .field("backend", &self.backend)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Fast { thinking: bool },
    Deliberate { thinking: bool },
}

impl Mode {
    fn thinking(self) -> bool {
        match self {
            Self::Fast { thinking } | Self::Deliberate { thinking } => thinking,
        }
    }
}

fn http_client() -> Result<reqwest::Client, &'static str> {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(3))
        .pool_idle_timeout(Duration::from_secs(90))
        .tcp_nodelay(true)
        .build()
        .map_err(|_| "Unable to create chat transport")
}

#[derive(Clone)]
pub struct DeliberateClient {
    inner: FastLlmClient,
    timeout: Duration,
}

impl DeliberateClient {
    /// The caller supplies only the selected local provider's credential.
    /// Literal IPs avoid DNS rebinding and the transport never follows redirects.
    pub fn new(
        base_url: &str,
        model: &str,
        api_key: Option<String>,
        max_tokens: u32,
        timeout: Duration,
    ) -> Result<Self, String> {
        let url = reqwest::Url::parse(base_url).map_err(|_| "Invalid deliberate URL")?;
        let local = match url
            .host_str()
            .unwrap_or_default()
            .trim_matches(['[', ']'])
            .parse::<IpAddr>()
        {
            Ok(IpAddr::V4(addr)) => addr.is_loopback() || addr.is_private(),
            Ok(IpAddr::V6(addr)) => addr.is_loopback() || addr.is_unique_local(),
            Err(_) => false,
        };
        if !local
            || !matches!(url.scheme(), "http" | "https")
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err("Expected a local deliberate endpoint without credentials".into());
        }
        if model.trim().is_empty()
            || !(1..=32768).contains(&max_tokens)
            || timeout.is_zero()
            || timeout > Duration::from_secs(300)
        {
            return Err("Invalid deliberate model, token budget or deadline".into());
        }
        Ok(Self {
            inner: FastLlmClient {
                backend: FastBackend::OpenAiCompat,
                base_url: url.as_str().trim_end_matches('/').to_owned(),
                model: model.to_owned(),
                api_key,
                enable_thinking: true,
                max_tokens,
                temperature: 0.6,
                http: Ok(http_client()?),
            },
            timeout,
        })
    }

    /// Request a visible answer directly from the larger model. This is an
    /// explicit profile, never an automatic retry of unframed reasoning.
    #[must_use]
    pub fn direct(mut self) -> Self {
        self.inner.enable_thinking = false;
        self
    }

    pub fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    pub async fn stream_chat(
        &self,
        messages: &[ChatMessage],
        cancel: CancellationToken,
        tx: mpsc::Sender<StreamDelta>,
    ) {
        self.inner
            .run(
                messages,
                Mode::Deliberate {
                    thinking: self.inner.enable_thinking,
                },
                self.timeout,
                cancel,
                tx,
            )
            .await;
    }
}

impl FastLlmClient {
    pub fn from_config(cfg: &IsrConfig) -> Self {
        Self {
            backend: cfg.fast_backend,
            base_url: cfg.fast_url.trim_end_matches('/').to_owned(),
            model: cfg.active_fast_model(),
            api_key: cfg.fast_api_key.clone(),
            enable_thinking: cfg.enable_thinking,
            max_tokens: cfg.fast_max_tokens,
            temperature: cfg.fast_temperature,
            http: http_client(),
        }
    }

    pub fn model_name(&self) -> &str {
        &self.model
    }

    pub fn set_model(&mut self, model: String) {
        self.model = model;
    }

    pub fn backend(&self) -> FastBackend {
        self.backend
    }

    /// Drain concurrently so a verbose model cannot fill the probe channel.
    pub async fn probe_latency(&self) -> Result<FastLlmMetrics, String> {
        let (tx, mut rx) = mpsc::channel(32);
        let msgs = vec![ChatMessage::new(
            isr_core::ChatRole::User,
            "Reply with the single word ready.",
        )];
        let (_, result) = tokio::join!(
            self.stream_chat(&msgs, false, CancellationToken::new(), tx),
            async move {
                while let Some(ev) = rx.recv().await {
                    match ev {
                        StreamDelta::Done { metrics, .. } => return Ok(metrics),
                        StreamDelta::Error(e) => return Err(e),
                        _ => {}
                    }
                }
                Err("Fast probe ended without completion".into())
            }
        );
        result
    }

    pub async fn stream_chat(
        &self,
        messages: &[ChatMessage],
        override_thinking: bool,
        cancel: CancellationToken,
        tx: mpsc::Sender<StreamDelta>,
    ) {
        let thinking =
            self.backend != FastBackend::Mock && (self.enable_thinking || override_thinking);
        self.run(
            messages,
            Mode::Fast { thinking },
            Duration::from_secs(120),
            cancel,
            tx,
        )
        .await;
    }

    async fn run(
        &self,
        messages: &[ChatMessage],
        mode: Mode,
        timeout: Duration,
        cancel: CancellationToken,
        tx: mpsc::Sender<StreamDelta>,
    ) {
        let mut out = Output::new(&tx, mode);
        let deadline = tokio::time::Instant::now() + timeout;
        // Bound the entire request, including a stalled connect, response
        // headers, an idle peer and a full TTS queue. Dropping the losing
        // future closes the response stream even if no token ever arrived.
        let result = tokio::select! {
            biased;
            _ = tx.closed() => return,
            _ = cancel.cancelled() => {
                let _ = tx.try_send(out.done(true));
                return;
            }
            _ = tokio::time::sleep_until(deadline) => Err("Chat deadline exceeded".to_owned()),
            result = self.pump(messages, mode.thinking(), &mut out) => result,
        };
        let terminal = match result.and_then(|_| out.finish()) {
            Ok(()) => out.done(false),
            Err(error) => StreamDelta::Error(error),
        };
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {}
            _ = tx.send(terminal) => {}
            _ = tokio::time::sleep_until(deadline + Duration::from_millis(100)) => {}
        }
    }

    async fn pump(
        &self,
        messages: &[ChatMessage],
        thinking: bool,
        out: &mut Output<'_>,
    ) -> Result<(), String> {
        if self.backend == FastBackend::Mock {
            return Self::stream_mock(messages, out).await;
        }
        let mut body = json!({
            "model": self.model, "messages": messages,
            "temperature": self.temperature, "max_tokens": self.max_tokens,
            "chat_template_kwargs": { "enable_thinking": thinking },
        });
        if self.backend == FastBackend::WebSocket {
            return self.stream_websocket(body, out).await;
        }
        body["stream"] = true.into();
        if out.deliberate {
            body["stream_options"] = json!({"include_usage": true});
        }
        let http = self.http.as_ref().map_err(|e| e.to_string())?;
        let mut req = http
            .post(format!("{}/chat/completions", self.base_url))
            .header(reqwest::header::ACCEPT, "text/event-stream")
            .json(&body);
        if let Some(key) = self.api_key.as_deref().filter(|s| !s.trim().is_empty()) {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.map_err(|_| "Chat provider unavailable")?;
        if !resp.status().is_success() {
            // A provider may echo user text or credentials in an error body.
            return Err(format!("Chat provider returned HTTP {}", resp.status()));
        }
        sse::read(resp, &self.model, out).await
    }

    async fn stream_mock(messages: &[ChatMessage], out: &mut Output<'_>) -> Result<(), String> {
        // The compiled user slot also contains state, tools and the router
        // rubric. Only the utterance itself is a request.
        let slot = messages
            .iter()
            .rev()
            .find(|m| m.role == isr_core::ChatRole::User)
            .map(|m| m.content.as_str())
            .unwrap_or_default();
        let utterance = slot
            .rsplit_once("\n\n[Dispatch] ")
            .map_or(slot, |(head, _)| head)
            .trim_end()
            .lines()
            .next_back()
            .unwrap_or_default();
        let has = |word: &str| {
            utterance
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .any(|token| token.eq_ignore_ascii_case(word))
        };
        let router = messages.first().is_some_and(|m| {
            m.role == isr_core::ChatRole::System && m.content.contains("[[ROUTE:think|]]")
        });
        let reply = if has("weather") {
            "It looks clear and mild today, right around sixty eight degrees with a light breeze."
        } else if router && (has("deep") || has("prove")) {
            "[[ROUTE:think|]]"
        } else {
            "Got it. I heard you clearly and I am streaming back through XSR right now. Feel free to interrupt me anytime."
        };
        for word in reply.split_inclusive(' ') {
            tokio::time::sleep(Duration::from_millis(8)).await;
            out.content(word).await?;
        }
        Ok(())
    }

    async fn stream_websocket(&self, mut body: Value, out: &mut Output<'_>) -> Result<(), String> {
        let ws_url = normalize_ws_url(&self.base_url);
        let id = Uuid::new_v4().to_string();
        let (mut ws, _) = tokio_tungstenite::connect_async(&ws_url)
            .await
            .map_err(|_| "Chat WebSocket unavailable")?;
        body["type"] = "chat".into();
        body["id"] = id.into();
        ws.send(WsMessage::Text(body.to_string().into()))
            .await
            .map_err(|_| "WebSocket request failed")?;
        // The bridge dedicates one connection to this request and cancels
        // outstanding generation on disconnect, even if the queue was full.
        while let Some(msg) = ws.next().await {
            match msg.map_err(|_| "WebSocket read failed")? {
                WsMessage::Text(txt) => {
                    let v: Value =
                        serde_json::from_str(&txt).map_err(|_| "Malformed WebSocket event")?;
                    out.usage(&v);
                    match v["type"].as_str() {
                        Some("delta") => {
                            if let Some(s) = v["content"].as_str().or_else(|| v["delta"].as_str()) {
                                out.content(s).await?;
                            }
                        }
                        Some("reasoning") => {
                            out.reasoning(v["content"].as_str().unwrap_or_default())?
                        }
                        Some("done") => return Ok(()),
                        Some("error") => return Err("WebSocket chat failed".into()),
                        _ if v.get("choices").is_some() => out.event(&v).await?,
                        _ => {}
                    }
                    if out.stopped() {
                        return Ok(());
                    }
                }
                WsMessage::Ping(p) => ws
                    .send(WsMessage::Pong(p))
                    .await
                    .map_err(|_| "WebSocket send failed")?,
                WsMessage::Close(_) => break,
                _ => {}
            }
        }
        if out.finished {
            Ok(())
        } else {
            Err("WebSocket ended before completion".into())
        }
    }
}

fn normalize_ws_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    let ws = if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if trimmed.starts_with("ws://") || trimmed.starts_with("wss://") {
        trimmed.to_owned()
    } else {
        format!("ws://{trimmed}")
    };
    if ws.ends_with("/v1/ws") || ws.ends_with("/ws") {
        ws
    } else if ws.ends_with("/v1") {
        format!("{ws}/ws")
    } else {
        format!("{ws}/v1/ws")
    }
}
#[cfg(test)]
mod tests;
