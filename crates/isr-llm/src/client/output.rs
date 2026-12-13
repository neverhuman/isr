//! Shared presentation policy for HTTP, WebSocket and the deterministic mock.
use super::{mpsc, FastLlmMetrics, Mode, StreamDelta, Value};
use crate::speech_filter::{partial_suffix, FilterAction, SpeechTextFilter};
use std::time::Instant;

pub(super) struct Output<'a> {
    tx: &'a mpsc::Sender<StreamDelta>,
    pub(super) deliberate: bool,
    pub(super) finished: bool,
    pub(super) filter: SpeechTextFilter,
    started: Instant,
    metrics: FastLlmMetrics,
    full_text: String,
    /// While waiting for a trusted answer channel, discard all content
    /// except a suffix of the inline closing marker split across deltas.
    waiting: bool,
    saw_unframed_content: bool,
    tail: String,
}

impl<'a> Output<'a> {
    pub(super) fn new(tx: &'a mpsc::Sender<StreamDelta>, mode: Mode) -> Self {
        let deliberate = matches!(mode, Mode::Deliberate { .. });
        Self {
            tx,
            deliberate,
            finished: false,
            started: Instant::now(),
            filter: if deliberate {
                SpeechTextFilter::answer_only()
            } else {
                SpeechTextFilter::new()
            },
            metrics: FastLlmMetrics::default(),
            full_text: String::new(),
            waiting: mode.thinking(),
            saw_unframed_content: false,
            tail: String::new(),
        }
    }

    pub(super) fn stopped(&self) -> bool {
        self.filter.stopped()
    }

    pub(super) fn usage(&mut self, v: &Value) {
        if let Some(usage) = v.get("usage") {
            if let Some(p) = usage["prompt_tokens"].as_u64() {
                self.metrics.prompt_tokens = Some(p as usize);
            }
            if let Some(c) = usage["completion_tokens"].as_u64() {
                self.metrics.completion_tokens = Some(c as usize);
            }
        }
    }

    pub(super) async fn event(&mut self, v: &Value) -> Result<(), String> {
        if !v["error"].is_null() {
            return Err("Chat provider signaled an error".into());
        }
        self.usage(v);
        let choices = v["choices"]
            .as_array()
            .ok_or("Missing completion choices")?;
        if choices.is_empty() && v["usage"].is_object() {
            return Ok(());
        }
        if choices.len() != 1 || self.finished {
            return Err("Unexpected chat completion sequence".into());
        }
        let choice = &choices[0];
        let delta = &choice["delta"];
        if (!delta["tool_calls"].is_null()
            && delta["tool_calls"].as_array().is_none_or(|v| !v.is_empty()))
            || !delta["function_call"].is_null()
        {
            return Err("Unexpected native tool call".into());
        }
        if self.deliberate
            && (choice["index"].as_u64().is_some_and(|i| i != 0)
                || ["reasoning", "reasoning_content", "content"]
                    .iter()
                    .any(|key| !delta[*key].is_null() && !delta[*key].is_string()))
        {
            return Err("Malformed deliberate delta".into());
        }
        match choice["finish_reason"].as_str() {
            Some("length") if self.deliberate => {
                return Err("Deliberate token budget exhausted".into())
            }
            Some("stop" | "length") => self.finished = true,
            Some(_) => return Err("Unsupported completion finish reason".into()),
            None => {}
        }
        if let Some(raw) = delta["reasoning_content"]
            .as_str()
            .filter(|r| !r.is_empty())
            .or_else(|| delta["reasoning"].as_str())
        {
            self.reasoning(raw)?;
        }
        if let Some(text) = delta["content"].as_str() {
            self.content(text).await?;
        }
        Ok(())
    }

    fn first_delta(&mut self) {
        if self.metrics.ttft_any_ms == 0.0 {
            self.metrics.ttft_any_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        }
    }

    pub(super) fn reasoning(&mut self, text: &str) -> Result<(), String> {
        if !text.is_empty() {
            self.first_delta();
            self.metrics.reasoning_tokens += 1;
            // MLX emits reasoning deltas followed by visible content. Reject
            // mixed protocols rather than reclassifying raw hidden bytes.
            if self.deliberate && (self.saw_unframed_content || !self.full_text.is_empty()) {
                return Err("Inconsistent answer channel".into());
            }
            self.waiting = false;
        }
        Ok(())
    }

    pub(super) async fn content(&mut self, text: &str) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        self.first_delta();
        let visible = if self.waiting {
            // Some templates put the opening <think> in the prompt itself.
            // Never assume the first delta is visible, even at EOF.
            const END: &str = "</think>";
            self.saw_unframed_content |= !text.trim().is_empty();
            let mut buf = std::mem::take(&mut self.tail);
            buf.push_str(text);
            let Some(i) = buf.find(END) else {
                self.metrics.reasoning_tokens += 1;
                self.tail
                    .push_str(&buf[buf.len() - partial_suffix(&buf, &[END])..]);
                return Ok(());
            };
            self.waiting = false;
            self.tail = buf.split_off(i + END.len());
            &self.tail
        } else {
            text
        };
        self.metrics.tokens += 1;
        let actions = self.filter.push(visible);
        if self.filter.malformed() {
            return Err("Unexpected chat control frame".into());
        }
        for action in actions {
            let event = match action {
                FilterAction::Speak(s) => {
                    if self.full_text.len() + s.len() > 1024 * 1024 {
                        return Err("Chat response exceeds limit".into());
                    }
                    if self.metrics.ttft_ms == 0.0 && !s.trim().is_empty() {
                        self.metrics.ttft_ms = self.started.elapsed().as_secs_f64() * 1000.0;
                    }
                    self.full_text.push_str(&s);
                    StreamDelta::Text(s)
                }
                FilterAction::Route(r) => StreamDelta::Route(r),
            };
            self.tx
                .send(event)
                .await
                .map_err(|_| "Chat receiver closed")?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<(), String> {
        self.filter.finish();
        if self.filter.malformed() {
            return Err("Incomplete chat control frame".into());
        }
        if self.deliberate && (self.waiting || self.full_text.trim().is_empty()) {
            return Err("No verified deliberate answer".into());
        }
        Ok(())
    }

    pub(super) fn done(mut self, cancelled: bool) -> StreamDelta {
        let m = &mut self.metrics;
        m.cancelled = cancelled;
        m.total_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        let count = m.completion_tokens.unwrap_or(m.tokens + m.reasoning_tokens);
        let elapsed = m.total_ms - m.ttft_any_ms;
        if count > 1 && elapsed > 0.5 {
            m.decode_tok_s = (count - 1) as f64 / (elapsed / 1000.0);
        }
        StreamDelta::Done {
            full_text: self.full_text,
            metrics: self.metrics,
        }
    }
}
