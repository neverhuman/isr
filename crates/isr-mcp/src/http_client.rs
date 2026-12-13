//! Bounded Streamable HTTP transport. Session headers never cross endpoints.
use crate::MCP_PROTOCOL_COMPAT;
use serde_json::Value;
use std::time::Duration;

pub(super) struct Http {
    url: reqwest::Url,
    secret: String,
    session: Option<String>,
}
impl Http {
    pub fn new(raw: &str, token: Option<&str>) -> Result<Self, String> {
        let url = isr_runtime::local_endpoint(raw)?;
        let secret = token
            .ok_or("HTTP MCP requires a token reference")?
            .to_owned();
        if isr_config::resolve_secret_ref(&secret)?.trim().is_empty() {
            return Err("empty MCP token".into());
        }
        Ok(Self {
            url,
            secret,
            session: None,
        })
    }
    pub fn rpc(&mut self, req: &Value) -> Result<Value, String> {
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| e.to_string())?
                        .block_on(self.post(req))
                })
                .join()
                .map_err(|_| "MCP transport stopped")?
        })
    }
    async fn post(&mut self, req: &Value) -> Result<Value, String> {
        let token = isr_config::resolve_secret_ref(&self.secret)?;
        if token.trim().is_empty() {
            return Err("empty MCP token".into());
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(Duration::from_secs(4))
            .build()
            .map_err(|e| e.to_string())?;
        let mut q = client
            .post(self.url.clone())
            .bearer_auth(token)
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", MCP_PROTOCOL_COMPAT)
            .json(req);
        if let Some(id) = &self.session {
            q = q.header("Mcp-Session-Id", id);
        }
        let mut r = q.send().await.map_err(|e| e.to_string())?;
        if !r.status().is_success() {
            return Err(format!("MCP HTTP {}", r.status()));
        }
        if req["method"] == "initialize" {
            self.session = r
                .headers()
                .get("Mcp-Session-Id")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
        }
        if req.get("id").is_none() {
            return Ok(Value::Null);
        }
        let sse = r
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s.starts_with("text/event-stream"));
        let mut bytes = Vec::new();
        let mut total = 0;
        while let Some(chunk) = r.chunk().await.map_err(|e| e.to_string())? {
            total += chunk.len();
            if total > 4 * 1024 * 1024 {
                return Err("MCP reply too large".into());
            }
            for byte in chunk {
                if sse && byte == b'\r' {
                    continue;
                }
                bytes.push(byte);
                if sse && bytes.ends_with(b"\n\n") {
                    let data = std::str::from_utf8(&bytes)
                        .map_err(|e| e.to_string())?
                        .lines()
                        .filter_map(|l| l.strip_prefix("data:"))
                        .collect::<Vec<_>>()
                        .join("\n");
                    bytes.clear();
                    if data.is_empty() {
                        continue;
                    }
                    let v: Value = serde_json::from_str(&data).map_err(|e| e.to_string())?;
                    if v["id"] == req["id"] {
                        return result(v, req);
                    }
                }
            }
        }
        result(
            serde_json::from_slice(&bytes).map_err(|e| e.to_string())?,
            req,
        )
    }
}
fn result(v: Value, req: &Value) -> Result<Value, String> {
    if v["id"] != req["id"] || v["jsonrpc"] != "2.0" || v.get("error").is_some() {
        return Err("MCP response mismatch or remote error".into());
    }
    v.get("result")
        .cloned()
        .ok_or_else(|| "missing RPC result".into())
}
