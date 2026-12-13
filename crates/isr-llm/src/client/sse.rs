//! SSE is a sequence of lines, not a sequence of HTTP chunks. Decode UTF-8
//! only after a complete data event, including any continuation lines.
use super::output::Output;
use futures_util::StreamExt;
use serde_json::Value;
use std::time::Duration;
use tokio::time::{timeout_at, Instant};

const MAX_EVENT: usize = 128 * 1024;
const MAX_STREAM: usize = 32 * 1024 * 1024;

#[derive(Default)]
struct Frames {
    line: Vec<u8>,
    data: Vec<u8>,
    after_cr: bool,
}

impl Frames {
    fn push(&mut self, b: u8) -> Result<Option<Vec<u8>>, &'static str> {
        let previous_cr = self.after_cr;
        self.after_cr = b == b'\r';
        if previous_cr && b == b'\n' {
            return Ok(None);
        }
        if !matches!(b, b'\r' | b'\n') {
            if self.line.len() + self.data.len() >= MAX_EVENT {
                return Err("Chat event exceeds limit");
            }
            self.line.push(b);
        } else if self.line.is_empty() {
            if !self.data.is_empty() {
                return Ok(Some(std::mem::take(&mut self.data)));
            }
        } else {
            if let Some(field) = self.line.strip_prefix(b"data:") {
                if !self.data.is_empty() {
                    self.data.push(b'\n');
                }
                self.data
                    .extend_from_slice(field.strip_prefix(b" ").unwrap_or(field));
            }
            self.line.clear();
        }
        Ok(None)
    }
}

pub(super) async fn read(
    resp: reqwest::Response,
    model: &str,
    out: &mut Output<'_>,
) -> Result<(), String> {
    let mut chunks = resp.bytes_stream();
    let mut frames = Frames::default();
    let mut received = 0;
    let mut route_deadline = None;
    loop {
        // A partial control must not suppress speech indefinitely.
        let next = match route_deadline {
            Some(at) => timeout_at(at, chunks.next())
                .await
                .map_err(|_| "Route control timed out")?,
            None => chunks.next().await,
        };
        let Some(chunk) = next else {
            if out.finished && frames.line.is_empty() && frames.data.is_empty() {
                return Ok(());
            }
            return Err("Chat stream ended before completion".into());
        };
        let chunk = chunk.map_err(|_| "Chat stream read failed")?;
        received += chunk.len();
        if received > MAX_STREAM {
            return Err("Chat stream exceeds limit".into());
        }
        for &b in &chunk {
            let Some(data) = frames.push(b)? else {
                continue;
            };
            let bytes = data.trim_ascii();
            if bytes == b"[DONE]" {
                return Ok(());
            }
            let val: Value = serde_json::from_slice(bytes).map_err(|_| "Malformed chat event")?;
            if out.deliberate && val["model"].as_str().is_some_and(|id| id != model) {
                return Err("Unexpected deliberate model".into());
            }
            out.event(&val).await?;
            if out.stopped() {
                return Ok(());
            }
            if out.filter.awaiting_route() {
                route_deadline.get_or_insert_with(|| Instant::now() + Duration::from_secs(3));
            } else {
                route_deadline = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_bytes_only_after_multiline_frame() {
        let source = ":ping\r\nevent: delta\r\ndata: {\"text\":\r\ndata: \"東京 🚀\"}\r\n\r\n";
        let mut f = Frames::default();
        let mut data = vec![];
        for &b in source.as_bytes() {
            if let Some(d) = f.push(b).expect("bounded frame") {
                data.push(d);
            }
        }
        assert_eq!(data.len(), 1);
        let decoded: Value = serde_json::from_slice(&data[0]).expect("valid JSON");
        assert_eq!(decoded["text"], "東京 🚀");
    }
}
