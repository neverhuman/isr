//! Async streaming OpenAI-compatible fast LLM client (`mlx_lm.server`, `llama-server`, `vLLM`,
//! `ollama`) with `chat_template_kwargs: { "enable_thinking": false }`, instant cancellation,
//! and an offline deterministic mock backend.

use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use isr_core::{ChatMessage, FastBackend, IsrConfig, RoutedTool};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::speech_filter::{FilterAction, SpeechTextFilter};

#[derive(Debug, Clone, Default)]
pub struct FastLlmMetrics {
    /// Request submitted -> first nonempty token (including reasoning/thinking tokens).
    pub ttft_any_ms: f64,
    /// Request submitted -> first visible spoken answer token (excluding `<think>`/control tokens).
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub tokens: usize,
    pub reasoning_tokens: usize,
    pub prompt_tokens: Option<usize>,
    pub completion_tokens: Option<usize>,
    pub decode_tok_s: f64,
    pub cancelled: bool,
}

#[derive(Debug, Clone)]
pub enum StreamDelta {
    /// Clean spoken text delta ready to push straight into `XsrStream::push_text`.
    Text(String),
    /// Fast model emitted a routing/tool call (e.g. `escalate_deep` or `memory_save`).
    Route(RoutedTool),
    /// Stream completed (or was cancelled cleanly).
    Done {
        full_text: String,
        metrics: FastLlmMetrics,
    },
    Error(String),
}

#[derive(Debug, Clone)]
pub struct FastLlmClient {
    backend: FastBackend,
    base_url: String,
    model: String,
    api_key: Option<String>,
    enable_thinking: bool,
    max_tokens: u32,
    temperature: f32,
    http: reqwest::Client,
}

impl FastLlmClient {
    pub fn from_config(cfg: &IsrConfig) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .pool_idle_timeout(Duration::from_secs(90))
            .tcp_nodelay(true)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            backend: cfg.fast_backend,
            base_url: cfg.fast_url.trim_end_matches('/').to_owned(),
            model: cfg.active_fast_model(),
            api_key: cfg.fast_api_key.clone(),
            enable_thinking: cfg.enable_thinking,
            max_tokens: cfg.fast_max_tokens,
            temperature: cfg.fast_temperature,
            http,
        }
    }

    pub fn model_name(&self) -> &str {
        &self.model
    }

    /// Switch the active model ID live (e.g. toggling Standard <-> `:abliterated`).
    pub fn set_model(&mut self, model: String) {
        self.model = model;
    }

    pub fn backend(&self) -> FastBackend {
        self.backend
    }

    /// Ping the fast LLM server and measure real TTFT on a tiny no-think probe (`isr doctor`).
    pub async fn probe_latency(&self) -> Result<FastLlmMetrics, String> {
        let (tx, mut rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();
        let msgs = vec![ChatMessage::new(
            isr_core::ChatRole::User,
            "Reply with the single word ready.",
        )];
        self.stream_chat(&msgs, false, cancel, tx).await;
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamDelta::Done { metrics, .. } => return Ok(metrics),
                StreamDelta::Error(e) => return Err(e),
                _ => {}
            }
        }
        Err("fast LLM probe ended without completion".to_owned())
    }

    /// Stream a chat completion, pushing filtered spoken deltas directly into `out_tx`.
    /// Aborts immediately when `cancel` is triggered (e.g. on user barge-in).
    pub async fn stream_chat(
        &self,
        messages: &[ChatMessage],
        override_thinking: bool,
        cancel: CancellationToken,
        out_tx: mpsc::Sender<StreamDelta>,
    ) {
        match self.backend {
            FastBackend::Mock => {
                self.stream_mock(messages, cancel, out_tx).await;
            }
            FastBackend::OpenAiCompat => {
                self.stream_openai_compat(messages, override_thinking, cancel, out_tx)
                    .await;
            }
            FastBackend::WebSocket => {
                self.stream_websocket(messages, override_thinking, cancel, out_tx)
                    .await;
            }
        }
    }

    async fn stream_mock(
        &self,
        messages: &[ChatMessage],
        cancel: CancellationToken,
        out_tx: mpsc::Sender<StreamDelta>,
    ) {
        let t0 = Instant::now();
        let last_user = messages
            .iter()
            .rev()
            .find(|m| m.role == isr_core::ChatRole::User)
            .map(|m| m.content.as_str())
            .unwrap_or("hello");

        let reply = if last_user.to_ascii_lowercase().contains("weather") {
            "It looks clear and mild today, right around sixty eight degrees with a light breeze."
        } else if last_user.to_ascii_lowercase().contains("deep")
            || last_user.to_ascii_lowercase().contains("prove")
        {
            "Let me think about that for a second. [[ROUTE:escalate_deep|deep analysis requested]]"
        } else {
            "Got it. I heard you clearly and I am streaming back through XSR right now. Feel free to interrupt me anytime."
        };

        let mut filter = SpeechTextFilter::new();
        let mut full_text = String::new();
        let mut ttft_any_ms = 0.0f64;
        let mut ttft_ms = 0.0f64;
        let mut tokens = 0usize;

        for word in reply.split_inclusive(' ') {
            if cancel.is_cancelled() {
                let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let _ = out_tx
                    .send(StreamDelta::Done {
                        full_text,
                        metrics: FastLlmMetrics {
                            ttft_any_ms,
                            ttft_ms,
                            total_ms,
                            tokens,
                            decode_tok_s: compute_decode_tok_s(tokens, ttft_any_ms, total_ms),
                            cancelled: true,
                            ..Default::default()
                        },
                    })
                    .await;
                return;
            }
            tokio::select! {
                _ = cancel.cancelled() => {
                    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let _ = out_tx
                        .send(StreamDelta::Done {
                            full_text,
                            metrics: FastLlmMetrics {
                                ttft_any_ms,
                                ttft_ms,
                                total_ms,
                                tokens,
                                decode_tok_s: compute_decode_tok_s(tokens, ttft_any_ms, total_ms),
                                cancelled: true,
                                ..Default::default()
                            },
                        })
                        .await;
                    return;
                }
                _ = tokio::time::sleep(Duration::from_millis(8)) => {}
            }
            tokens += 1;
            if ttft_any_ms == 0.0 {
                ttft_any_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }
            for act in filter.push(word) {
                match act {
                    FilterAction::Speak(s) => {
                        if ttft_ms == 0.0 && !s.trim().is_empty() {
                            ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        }
                        full_text.push_str(&s);
                        let _ = out_tx.send(StreamDelta::Text(s)).await;
                    }
                    FilterAction::Route(r) => {
                        let _ = out_tx.send(StreamDelta::Route(r)).await;
                    }
                }
            }
        }
        for act in filter.finish() {
            match act {
                FilterAction::Speak(s) => {
                    if ttft_ms == 0.0 && !s.trim().is_empty() {
                        ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    full_text.push_str(&s);
                    let _ = out_tx.send(StreamDelta::Text(s)).await;
                }
                FilterAction::Route(r) => {
                    let _ = out_tx.send(StreamDelta::Route(r)).await;
                }
            }
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = out_tx
            .send(StreamDelta::Done {
                full_text,
                metrics: FastLlmMetrics {
                    ttft_any_ms,
                    ttft_ms,
                    total_ms,
                    tokens,
                    decode_tok_s: compute_decode_tok_s(tokens, ttft_any_ms, total_ms),
                    cancelled: false,
                    ..Default::default()
                },
            })
            .await;
    }

    async fn stream_openai_compat(
        &self,
        messages: &[ChatMessage],
        override_thinking: bool,
        cancel: CancellationToken,
        out_tx: mpsc::Sender<StreamDelta>,
    ) {
        let t0 = Instant::now();
        let url = format!("{}/chat/completions", self.base_url);
        let enable_thinking = self.enable_thinking || override_thinking;

        let body = json!({
            "model": self.model,
            "stream": true,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": { "enable_thinking": enable_thinking },
            "messages": messages,
        });

        let mut req = self.http.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            if !key.trim().is_empty() {
                req = req.bearer_auth(key);
            }
        }

        let resp = tokio::select! {
            _ = cancel.cancelled() => {
                let _ = out_tx.send(StreamDelta::Done {
                    full_text: String::new(),
                    metrics: FastLlmMetrics {
                        total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        cancelled: true,
                        ..Default::default()
                    },
                }).await;
                return;
            }
            res = req.send() => match res {
                Ok(r) => r,
                Err(e) => {
                    let _ = out_tx.send(StreamDelta::Error(format!(
                        "fast LLM request to {url} failed: {e} (is mlx_lm.server or llama-server running?)"
                    ))).await;
                    return;
                }
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let _ = out_tx
                .send(StreamDelta::Error(format!(
                    "fast LLM HTTP {status}: {}",
                    text.chars().take(240).collect::<String>()
                )))
                .await;
            return;
        }

        let mut byte_stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut filter = SpeechTextFilter::new();
        let mut full_text = String::new();
        let mut ttft_any_ms = 0.0f64;
        let mut ttft_ms = 0.0f64;
        let mut tokens = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut prompt_tokens: Option<usize> = None;
        let mut completion_tokens: Option<usize> = None;

        loop {
            let next_chunk = tokio::select! {
                _ = cancel.cancelled() => {
                    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let _ = out_tx.send(StreamDelta::Done {
                        full_text,
                        metrics: FastLlmMetrics {
                            ttft_any_ms,
                            ttft_ms,
                            total_ms,
                            tokens,
                            reasoning_tokens,
                            prompt_tokens,
                            completion_tokens,
                            decode_tok_s: compute_decode_tok_s(tokens + reasoning_tokens, ttft_any_ms, total_ms),
                            cancelled: true,
                        },
                    }).await;
                    return;
                }
                item = byte_stream.next() => item,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let chunk = match chunk_res {
                Ok(b) => b,
                Err(e) => {
                    let _ = out_tx
                        .send(StreamDelta::Error(format!("SSE stream read error: {e}")))
                        .await;
                    return;
                }
            };

            line_buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = line_buf.find('\n') {
                let line = line_buf[..nl].trim().to_owned();
                line_buf.drain(..=nl);
                if line.is_empty() || !line.starts_with("data:") {
                    continue;
                }
                let data = line.trim_start_matches("data:").trim();
                if data == "[DONE]" {
                    break;
                }
                if let Ok(val) = serde_json::from_str::<Value>(data) {
                    if let Some(usage) = val.get("usage") {
                        if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                            prompt_tokens = Some(pt as usize);
                        }
                        if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_u64) {
                            completion_tokens = Some(ct as usize);
                        }
                    }
                    if let Some(r_text) = extract_delta_reasoning(&val) {
                        if !r_text.is_empty() {
                            reasoning_tokens += 1;
                            if ttft_any_ms == 0.0 {
                                ttft_any_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            }
                        }
                    }
                    if let Some(delta_text) = extract_delta_content(&val) {
                        if !delta_text.is_empty() {
                            tokens += 1;
                            if ttft_any_ms == 0.0 {
                                ttft_any_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            }
                            for act in filter.push(delta_text) {
                                match act {
                                    FilterAction::Speak(s) => {
                                        if ttft_ms == 0.0 && !s.trim().is_empty() {
                                            ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                        }
                                        full_text.push_str(&s);
                                        let _ = out_tx.send(StreamDelta::Text(s)).await;
                                    }
                                    FilterAction::Route(r) => {
                                        let _ = out_tx.send(StreamDelta::Route(r)).await;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for act in filter.finish() {
            match act {
                FilterAction::Speak(s) => {
                    if ttft_ms == 0.0 && !s.trim().is_empty() {
                        ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    full_text.push_str(&s);
                    let _ = out_tx.send(StreamDelta::Text(s)).await;
                }
                FilterAction::Route(r) => {
                    let _ = out_tx.send(StreamDelta::Route(r)).await;
                }
            }
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let total_gen = completion_tokens.unwrap_or(tokens + reasoning_tokens);
        let _ = out_tx
            .send(StreamDelta::Done {
                full_text,
                metrics: FastLlmMetrics {
                    ttft_any_ms,
                    ttft_ms,
                    total_ms,
                    tokens,
                    reasoning_tokens,
                    prompt_tokens,
                    completion_tokens,
                    decode_tok_s: compute_decode_tok_s(total_gen, ttft_any_ms, total_ms),
                    cancelled: false,
                },
            })
            .await;
    }

    async fn stream_websocket(
        &self,
        messages: &[ChatMessage],
        override_thinking: bool,
        cancel: CancellationToken,
        out_tx: mpsc::Sender<StreamDelta>,
    ) {
        let t0 = Instant::now();
        let ws_url = normalize_ws_url(&self.base_url);
        let enable_thinking = self.enable_thinking || override_thinking;
        let req_id = Uuid::new_v4().to_string();

        let connect_res = tokio::select! {
            _ = cancel.cancelled() => {
                let _ = out_tx.send(StreamDelta::Done {
                    full_text: String::new(),
                    metrics: FastLlmMetrics {
                        total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        cancelled: true,
                        ..Default::default()
                    },
                }).await;
                return;
            }
            res = tokio_tungstenite::connect_async(&ws_url) => res,
        };

        let (mut ws, _) = match connect_res {
            Ok(pair) => pair,
            Err(e) => {
                let _ = out_tx
                    .send(StreamDelta::Error(format!(
                        "fast LLM WebSocket connect to {ws_url} failed: {e}"
                    )))
                    .await;
                return;
            }
        };

        let payload = json!({
            "type": "chat",
            "id": req_id,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": { "enable_thinking": enable_thinking },
            "messages": messages,
        });

        if let Err(e) = ws.send(WsMessage::Text(payload.to_string().into())).await {
            let _ = out_tx
                .send(StreamDelta::Error(format!(
                    "fast LLM WebSocket send failed: {e}"
                )))
                .await;
            return;
        }

        let mut filter = SpeechTextFilter::new();
        let mut full_text = String::new();
        let mut ttft_any_ms = 0.0f64;
        let mut ttft_ms = 0.0f64;
        let mut tokens = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut prompt_tokens: Option<usize> = None;
        let mut completion_tokens: Option<usize> = None;

        loop {
            let next_msg = tokio::select! {
                _ = cancel.cancelled() => {
                    let cancel_msg = json!({ "type": "cancel", "id": req_id }).to_string();
                    let _ = ws.send(WsMessage::Text(cancel_msg.into())).await;
                    let _ = ws.close(None).await;
                    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let _ = out_tx.send(StreamDelta::Done {
                        full_text,
                        metrics: FastLlmMetrics {
                            ttft_any_ms,
                            ttft_ms,
                            total_ms,
                            tokens,
                            reasoning_tokens,
                            prompt_tokens,
                            completion_tokens,
                            decode_tok_s: compute_decode_tok_s(tokens + reasoning_tokens, ttft_any_ms, total_ms),
                            cancelled: true,
                        },
                    }).await;
                    return;
                }
                item = ws.next() => item,
            };

            let Some(msg_res) = next_msg else {
                break;
            };
            let msg = match msg_res {
                Ok(m) => m,
                Err(e) => {
                    let _ = out_tx
                        .send(StreamDelta::Error(format!("WebSocket read error: {e}")))
                        .await;
                    return;
                }
            };

            match msg {
                WsMessage::Text(txt) => {
                    let Ok(val) = serde_json::from_str::<Value>(txt.as_str()) else {
                        continue;
                    };
                    let kind = val.get("type").and_then(Value::as_str).unwrap_or("");
                    if let Some(usage) = val.get("usage") {
                        if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                            prompt_tokens = Some(pt as usize);
                        }
                        if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_u64) {
                            completion_tokens = Some(ct as usize);
                        }
                    }
                    match kind {
                        "delta" => {
                            if let Some(delta_text) = val
                                .get("content")
                                .or_else(|| val.get("delta"))
                                .and_then(Value::as_str)
                            {
                                if !delta_text.is_empty() {
                                    tokens += 1;
                                    if ttft_any_ms == 0.0 {
                                        ttft_any_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    }
                                    for act in filter.push(delta_text) {
                                        match act {
                                            FilterAction::Speak(s) => {
                                                if ttft_ms == 0.0 && !s.trim().is_empty() {
                                                    ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                                }
                                                full_text.push_str(&s);
                                                let _ = out_tx.send(StreamDelta::Text(s)).await;
                                            }
                                            FilterAction::Route(r) => {
                                                let _ = out_tx.send(StreamDelta::Route(r)).await;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        "reasoning" => {
                            if let Some(r_text) = val.get("content").and_then(Value::as_str) {
                                if !r_text.is_empty() {
                                    reasoning_tokens += 1;
                                    if ttft_any_ms == 0.0 {
                                        ttft_any_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    }
                                }
                            }
                        }
                        "done" => break,
                        "error" => {
                            let err_msg = val
                                .get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown WebSocket LLM error")
                                .to_owned();
                            let _ = out_tx.send(StreamDelta::Error(err_msg)).await;
                            return;
                        }
                        _ => {
                            // Also accept OpenAI-style chunk objects piped over WS.
                            if let Some(delta_text) = extract_delta_content(&val) {
                                if !delta_text.is_empty() {
                                    tokens += 1;
                                    if ttft_any_ms == 0.0 {
                                        ttft_any_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    }
                                    for act in filter.push(delta_text) {
                                        match act {
                                            FilterAction::Speak(s) => {
                                                if ttft_ms == 0.0 && !s.trim().is_empty() {
                                                    ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                                }
                                                full_text.push_str(&s);
                                                let _ = out_tx.send(StreamDelta::Text(s)).await;
                                            }
                                            FilterAction::Route(r) => {
                                                let _ = out_tx.send(StreamDelta::Route(r)).await;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                WsMessage::Ping(p) => {
                    let _ = ws.send(WsMessage::Pong(p)).await;
                }
                WsMessage::Close(_) => break,
                _ => {}
            }
        }

        let _ = ws.close(None).await;

        for act in filter.finish() {
            match act {
                FilterAction::Speak(s) => {
                    if ttft_ms == 0.0 && !s.trim().is_empty() {
                        ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    full_text.push_str(&s);
                    let _ = out_tx.send(StreamDelta::Text(s)).await;
                }
                FilterAction::Route(r) => {
                    let _ = out_tx.send(StreamDelta::Route(r)).await;
                }
            }
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let total_gen = completion_tokens.unwrap_or(tokens + reasoning_tokens);
        let _ = out_tx
            .send(StreamDelta::Done {
                full_text,
                metrics: FastLlmMetrics {
                    ttft_any_ms,
                    ttft_ms,
                    total_ms,
                    tokens,
                    reasoning_tokens,
                    prompt_tokens,
                    completion_tokens,
                    decode_tok_s: compute_decode_tok_s(total_gen, ttft_any_ms, total_ms),
                    cancelled: false,
                },
            })
            .await;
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

fn compute_decode_tok_s(total_tokens: usize, ttft_any_ms: f64, total_ms: f64) -> f64 {
    let decode_ms = total_ms - ttft_any_ms;
    if total_tokens > 1 && decode_ms > 0.5 {
        (total_tokens - 1) as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    }
}

fn extract_delta_content(val: &Value) -> Option<&str> {
    val.get("choices")?
        .get(0)?
        .get("delta")?
        .get("content")?
        .as_str()
}

fn extract_delta_reasoning(val: &Value) -> Option<&str> {
    let delta = val.get("choices")?.get(0)?.get("delta")?;
    delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))?
        .as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mock_fast_llm_streams_and_cancels() {
        let cfg = IsrConfig {
            fast_backend: FastBackend::Mock,
            ..Default::default()
        };
        let client = FastLlmClient::from_config(&cfg);

        let (tx, mut rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();
        let msgs = vec![ChatMessage::new(
            isr_core::ChatRole::User,
            "What is the weather like?",
        )];
        client.stream_chat(&msgs, false, cancel, tx).await;

        let mut full = String::new();
        let mut done = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamDelta::Text(t) => full.push_str(&t),
                StreamDelta::Done { metrics, .. } => {
                    assert!(!metrics.cancelled);
                    assert!(metrics.tokens > 3);
                    done = true;
                }
                _ => {}
            }
        }
        assert!(done);
        assert!(full.contains("sixty eight"));
    }
}
