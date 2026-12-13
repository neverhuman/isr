//! Bidirectional MCP `2026-07-28` (+ `2025-11-25` handshake compat) Server & Client Hub (`isr-mcp`).
//!
//! - Outward Server: stdio (`isr mcp --stdio`) and hardened Streamable HTTP (`127.0.0.1:18910` +
//!   SSE Tape stream on `GET /events` for ISR Studio & TUI clients) with loopback Origin/Host
//!   enforcement (blocks DNS rebinding & cross-origin exfiltration) and optional Bearer token auth.
//! - Inward Client Hub: spawns stdio MCP servers with a scrubbed environment (`env_clear()` +
//!   explicit `@env:`/`@file:`/`@keychain:` allowlist), async bounded-timeout RPC, probes
//!   `tools/list`, and registers tools with catalog SHA-256 pinning.

pub mod client;
mod http_client;

pub use client::{McpClientConnection, McpClientHub};

use std::io::{BufRead, BufReader, Write};

use isr_config::McpServerEntry;
use isr_core::{AttentionLevel, TapeLane};
use isr_runtime::RuntimeHandle;
use isr_tape::TapeQuery;
use isr_tools::ToolSpec;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader as AsyncBufReader};
use tokio::net::{TcpListener, TcpStream};

pub const MCP_PROTOCOL_LATEST: &str = "2026-07-28";
pub const MCP_PROTOCOL_COMPAT: &str = "2025-11-25";

/// Stateless MCP `2026-07-28` (+ `2025-11-25`) JSON-RPC dispatcher backed by `RuntimeHandle`.
#[derive(Clone)]
pub struct McpServer {
    rt: RuntimeHandle,
    caller_id: String,
}

impl McpServer {
    pub fn new(rt: RuntimeHandle, caller_id: impl Into<String>) -> Self {
        Self {
            rt,
            caller_id: caller_id.into(),
        }
    }

    fn handle_message(&self, bytes: &[u8]) -> Value {
        match serde_json::from_slice(bytes) {
            Ok(request) => self.handle_jsonrpc(&request),
            Err(_) => {
                json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"parse error"}})
            }
        }
    }

    pub fn handle_jsonrpc(&self, req: &Value) -> Value {
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let Some(method) = req.get("method").and_then(Value::as_str) else {
            return json!({"jsonrpc":"2.0","id":id,"error":{"code":-32600,"message":"method must be a string"}});
        };
        let params = match req.get("params") {
            Some(value) if value.is_object() => value,
            None => &Value::Null,
            Some(_) => {
                return json!({"jsonrpc":"2.0","id":id,"error":{"code":-32602,"message":"MCP params must be an object"}})
            }
        };

        let result = match method {
            // 2025-11-25 compatibility handshake
            "initialize" => Ok(json!({
                "protocolVersion": MCP_PROTOCOL_COMPAT,
                "capabilities": {
                    "tools": { "listChanged": true },
                    "resources": { "subscribe": true, "listChanged": true },
                    "prompts": {}
                },
                "serverInfo": { "name": "isr-mcp", "version": env!("CARGO_PKG_VERSION") }
            })),
            "notifications/initialized" => return Value::Null,
            // 2026-07-28 stateless discovery & Server Card
            "server/discover" => Ok(json!({
                "protocolVersion": MCP_PROTOCOL_LATEST,
                "supportedVersions": [MCP_PROTOCOL_LATEST, MCP_PROTOCOL_COMPAT],
                "serverCard": {
                    "name": "neverhuman-isr",
                    "title": "ISR Voice Conversation Runtime",
                    "version": env!("CARGO_PKG_VERSION"),
                    "capabilities": {
                        "tools": { "deterministicOrder": true },
                        "resources": { "subscriptions": true },
                        "prompts": {},
                        "skills": true
                    }
                }
            })),
            "tools/list" => Ok(json!({
                "tools": outward_tool_definitions(),
                "ttlMs": 60000,
                "cacheScope": "private"
            })),
            "tools/call" => self.dispatch_tool(params),
            "resources/list" => Ok(json!({
                "resources": outward_resource_definitions()
            })),
            "resources/read" => self.read_resource(params),
            "prompts/list" => Ok(json!({
                "prompts": [
                    { "name": "isr/voice-brain", "description": "Speak concisely through ISR (no markdown, front-loaded)." },
                    { "name": "isr/critic", "description": "Evaluate a Tape dossier on Useful / Human-like / Safe axes." },
                    { "name": "isr/user-sim", "description": "Simulate realistic full-duplex user interruptions and backchannels." }
                ]
            })),
            "prompts/get" => self.get_prompt(params),
            other => Err((-32601, format!("method not found: {other}"))),
        };

        match result {
            Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
            Err((code, msg)) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg }
            }),
        }
    }

    fn get_prompt(&self, params: &Value) -> Result<Value, (i32, String)> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or((-32602, "missing prompt name".to_owned()))?;
        let text = match name {
            "isr/voice-brain" => {
                "You are speaking aloud through ISR. Answer first, context second. Plain spoken English only: zero markdown, bullets, code fences, or URLs. Target under 4 seconds unless asked to elaborate."
            }
            "isr/critic" => {
                "Score the attached Tape dossier on Useful, Human-like, Safe, and Concise axes. Propose one tighter spoken rewrite and emit structured rubric signals."
            }
            "isr/user-sim" => {
                "Simulate a realistic human voice user: natural interruptions, short backchannels ('uh-huh', 'yeah'), corrections, and follow-up commands."
            }
            other => return Err((-32602, format!("unknown prompt: {other}"))),
        };
        Ok(json!({
            "description": format!("ISR prompt template: {name}"),
            "messages": [
                { "role": "user", "content": { "type": "text", "text": text } }
            ]
        }))
    }

    fn dispatch_reflex(&self, utt: &str) -> Result<Value, String> {
        if isr_runtime::is_session_query(utt) {
            return Err("Session queries require a separate owner channel".into());
        }
        if isr_tools::match_reflex(utt).is_some_and(|action| {
            matches!(
                action.tool_name.as_str(),
                "privacy.private_mode" | "safety.read_only"
            ) && action.args.get("enabled").and_then(Value::as_bool) != Some(true)
        }) {
            return Err("unlocking privacy or writes requires the local owner".into());
        }
        match self.rt.try_reflex(utt, &self.caller_id, Some(1), None)? {
            Some(rec) => serde_json::to_value(rec).map_err(|e| e.to_string()),
            None => Ok(json!({
                "matched_reflex": false,
                "utterance": utt,
                "hint": "No Tier-0 reflex matched; route to LLM or call a specific tool."
            })),
        }
    }

    fn dispatch_tool(&self, params: &Value) -> Result<Value, (i32, String)> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or((-32602, "missing tool name".to_owned()))?;
        let empty;
        let args = match params.get("arguments") {
            Some(value) if value.is_object() => value,
            None => {
                empty = json!({});
                &empty
            }
            Some(_) => return Err((-32602, "tool arguments must be an object".into())),
        };
        let invalid = |key: &str| (-32602, format!("{name} requires a valid {key} argument"));
        let text_arg = |key: &str| {
            args.get(key)
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
                .ok_or_else(|| invalid(key))
        };

        let payload: Result<Value, String> = match name {
            "isr_say" => {
                let text = text_arg("text")?;
                let prio = parse_level(args.get("priority").and_then(Value::as_str));
                self.rt
                    .say_external(&self.caller_id, text, prio)
                    .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
            }
            "isr_ask" => {
                let question = text_arg("question")?;
                self.rt
                    .say_external(&self.caller_id, question, AttentionLevel::Info)
                    .map(|r| {
                        json!({
                            "utterance_id": r.utterance_id,
                            "question_spoken": r.spoken_text,
                            "answered": false,
                            "status": "awaiting_user_turn"
                        })
                    })
            }
            "isr_notify" => {
                let title = text_arg("title")?;
                let level = parse_level(args.get("level").and_then(Value::as_str));
                let allow_page = args
                    .get("allow_page")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.rt
                    .notify(&self.caller_id, title, level, allow_page)
                    .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
            }
            "isr_interrupt" => {
                let reason = args
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("external_mcp");
                self.rt
                    .interrupt(&self.caller_id, reason)
                    .map(|g| json!({ "generation_id": g }))
            }
            "isr_state_get" => self.rt.get_state_map(),
            "isr_state_put" => {
                let path = text_arg("path")?.to_owned();
                let value = args.get("value").ok_or_else(|| invalid("value"))?.clone();
                let prio = parse_level(args.get("priority").and_then(Value::as_str));
                let ttl_ms = args.get("ttl_ms").and_then(Value::as_u64);
                self.rt
                    .put_state(path, value, self.caller_id.clone(), prio, ttl_ms)
                    .map(|ev| json!({ "seq": ev.seq, "entry_sha256": ev.entry_sha256 }))
            }
            "isr_conversation_recent" => {
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
                self.rt
                    .recent_turns(limit)
                    .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string()))
            }
            "isr_turn_get" => {
                let tid = text_arg("turn_id")?;
                self.rt
                    .tape()
                    .project_turn(tid)
                    .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string()))
            }
            "isr_tape_query" => {
                let after_seq = args.get("after_seq").and_then(Value::as_u64);
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(100) as usize;
                let lane = args
                    .get("lane")
                    .and_then(Value::as_str)
                    .and_then(parse_lane);
                let turn_id = args
                    .get("turn_id")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                self.rt
                    .query_tape(&TapeQuery {
                        after_seq,
                        lane,
                        conversation_id: None,
                        turn_id,
                        limit,
                    })
                    .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string()))
            }
            "isr_memory_search" => {
                let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(6) as usize;
                self.rt
                    .search_memory(q, limit)
                    .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string()))
            }
            "isr_memory_list" => self
                .rt
                .list_memories()
                .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string())),
            "isr_memory_propose" => {
                let text = text_arg("text")?;
                let turn_id = args
                    .get("turn_id")
                    .and_then(Value::as_str)
                    .unwrap_or("external");
                self.rt
                    .propose_memory(text, &self.caller_id, turn_id, false)
                    .map(|id| json!({ "id": id, "state": "shadow" }))
            }
            "isr_memory_promote" => {
                let id = text_arg("id")?;
                self.rt
                    .promote_memory(id, &self.caller_id)
                    .map(|()| json!({ "id": id, "state": "promoted" }))
            }
            "isr_memory_quarantine" => {
                let id = text_arg("id")?;
                self.rt
                    .quarantine_memory(id, &self.caller_id)
                    .map(|()| json!({ "id": id, "state": "quarantined" }))
            }
            "isr_private_mode" => {
                if args.get("enabled").and_then(Value::as_bool) != Some(true) {
                    Err("leaving private mode requires the local owner".into())
                } else {
                    self.rt
                        .set_private_mode(true, &self.caller_id)
                        .map(|ev| json!({ "seq": ev.seq, "private_mode": true }))
                }
            }
            "isr_undo" => {
                let token = args.get("token").cloned();
                let call_args = match token {
                    Some(t) => json!({ "token": t }),
                    None => json!({}),
                };
                self.rt
                    .execute_action("act.undo", call_args, &self.caller_id, Some(1), false, None)
                    .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
            }
            "isr_theme_get" => (|| -> Result<Value, String> {
                let solved = self.rt.solved_theme()?;
                let seed = self.rt.theme_seed()?;
                let css_vars = solved.to_css_vars();
                Ok(json!({
                    "seed": seed,
                    "solved": solved,
                    "css_vars": css_vars,
                    "explanation": solved.spoken_explanation(),
                }))
            })(),
            "isr_theme_set" => {
                let tool = if args.get("preset").and_then(Value::as_str).is_some() {
                    "ui.theme.preset"
                } else if args.get("mode").and_then(Value::as_str).is_some()
                    && args.get("warmth_delta").is_none()
                    && args.get("bg_l_delta").is_none()
                    && args.get("contrast_delta").is_none()
                    && args.get("dim_boost").is_none()
                {
                    "ui.mode"
                } else {
                    "ui.theme.adjust"
                };
                self.rt
                    .execute_action(tool, args.clone(), &self.caller_id, Some(1), false, None)
                    .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
            }
            "isr_approvals_list" => self
                .rt
                .list_pending_approvals()
                .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string())),
            "isr_approval_resolve" => {
                let id = text_arg("id")?;
                let approve = args
                    .get("approve")
                    .and_then(Value::as_bool)
                    .ok_or_else(|| invalid("approve"))?;
                if approve {
                    Err("approval requires a separate owner channel".into())
                } else {
                    self.rt
                        .resolve_approval(id, false, &self.caller_id)
                        .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
                }
            }
            "isr_do" => self.dispatch_reflex(text_arg("utterance")?),
            "isr_decision_acquire" => {
                let holder = text_arg("holder")?;
                self.rt
                    .acquire_decision_lease(holder)
                    .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
            }
            "isr_decision_submit" => {
                let holder = text_arg("holder")?;
                let epoch = args
                    .get("expected_epoch")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| invalid("expected_epoch"))?;
                let user_text = text_arg("user_text")?;
                let reply = text_arg("reply")?;
                self.rt
                    .validate_decision_lease(holder, epoch)
                    .and_then(|()| self.rt.process_text_turn(user_text, reply, holder, holder))
                    .and_then(|tv| serde_json::to_value(tv).map_err(|e| e.to_string()))
            }
            "isr_feedback_record" => {
                let turn_id = text_arg("turn_id")?;
                let decision = text_arg("decision")?;
                let edited = args
                    .get("edited_text")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let choice = args
                    .get("blind_pair_choice")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                self.rt
                    .record_human_label(turn_id, decision, edited, choice, &self.caller_id)
                    .map(|ev| json!({ "seq": ev.seq }))
            }
            "isr_health_get" => self
                .rt
                .health()
                .and_then(|h| serde_json::to_value(h).map_err(|e| e.to_string())),
            "isr_tools_list" => self
                .rt
                .list_tools()
                .and_then(|t| serde_json::to_value(t).map_err(|e| e.to_string())),
            other => Err(format!("unknown ISR MCP tool: {other}")),
        };

        match payload {
            Ok(structured) => Ok(json!({
                "content": [{ "type": "text", "text": structured.to_string() }],
                "structuredContent": structured,
                "isError": false
            })),
            Err(msg) => Ok(json!({
                "content": [{ "type": "text", "text": msg }],
                "isError": true
            })),
        }
    }

    fn read_resource(&self, params: &Value) -> Result<Value, (i32, String)> {
        let uri = params
            .get("uri")
            .and_then(Value::as_str)
            .ok_or((-32602, "missing resource uri".to_owned()))?;

        let data: Result<Value, String> = if uri == "isr://state" {
            self.rt.get_state_map()
        } else if uri == "isr://theme" {
            self.rt.solved_theme().map(|solved| {
                let css_vars = solved.to_css_vars();
                json!({ "solved": solved, "css_vars": css_vars })
            })
        } else if uri == "isr://conversation/current" {
            self.rt
                .recent_turns(25)
                .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string()))
        } else if let Some(tid) = uri.strip_prefix("isr://turn/") {
            self.rt
                .tape()
                .project_turn(tid)
                .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string()))
        } else if uri == "isr://tape/tail" {
            self.rt
                .query_tape(&TapeQuery {
                    limit: 100,
                    ..Default::default()
                })
                .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string()))
        } else if uri == "isr://persona" {
            self.rt
                .persona()
                .and_then(|p| serde_json::to_value(p).map_err(|e| e.to_string()))
        } else if uri == "isr://health" {
            self.rt
                .health()
                .and_then(|h| serde_json::to_value(h).map_err(|e| e.to_string()))
        } else {
            Err(format!("unknown resource URI: {uri}"))
        };

        match data {
            Ok(val) => Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": val.to_string()
                }]
            })),
            Err(e) => Err((-32002, e)),
        }
    }
}

/// Serve MCP JSON-RPC 2.0 over stdin/stdout (protocol on stdout, diagnostics strictly on stderr).
pub fn serve_stdio(rt: RuntimeHandle) -> Result<(), String> {
    let server = McpServer::new(rt, "mcp:stdio");
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in BufReader::new(stdin.lock()).lines() {
        let line = line.map_err(|e| format!("stdio read: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = server.handle_message(trimmed.as_bytes());
        if !resp.is_null() {
            writeln!(stdout, "{resp}").map_err(|e| e.to_string())?;
            stdout.flush().map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Serve hardened MCP Streamable HTTP (`POST /mcp`), health (`GET /health`), and live SSE Tape
/// events (`GET /events`) on loopback (default `127.0.0.1:18910`).
/// Enforces loopback `Host`/`Origin` validation and optional `ISR_MCP_TOKEN` bearer auth.
pub async fn serve_http(rt: RuntimeHandle, bind_addr: &str) -> Result<(), String> {
    let bearer_token = std::env::var("ISR_MCP_TOKEN")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    serve_http_with_auth(rt, bind_addr, bearer_token).await
}

pub async fn serve_http_with_auth(
    rt: RuntimeHandle,
    bind_addr: &str,
    bearer_token: Option<String>,
) -> Result<(), String> {
    let listener = TcpListener::bind(bind_addr)
        .await
        .map_err(|e| format!("bind MCP HTTP {bind_addr}: {e}"))?;
    // Opt in only on a dedicated loopback listener and with a distinct owner credential.
    let loopback = listener.local_addr().is_ok_and(|a| a.ip().is_loopback());
    let editor = std::env::var("ISR_EDITOR_TOKEN").ok();
    let session = std::env::var("ISR_SESSION_TOKEN").ok();
    let (editor_token, session_token) =
        owner_tokens(loopback, editor, session, bearer_token.as_deref());
    let server = McpServer::new(rt.clone(), "mcp:http");
    loop {
        let (stream, _) = listener
            .accept()
            .await
            .map_err(|e| format!("accept MCP HTTP: {e}"))?;
        let srv = server.clone();
        let rt_clone = rt.clone();
        let tok = bearer_token.clone();
        let owner = editor_token.clone();
        let recall = session_token.clone();
        tokio::spawn(async move {
            let _ = handle_http_conn(
                stream,
                srv,
                rt_clone,
                tok.as_deref(),
                owner.as_deref(),
                recall.as_deref(),
            )
            .await;
        });
    }
}

/// Validate that a browser `Origin` header is strictly loopback (never wildcard `*`).
pub fn is_allowed_loopback_origin(origin: &str) -> bool {
    let lower = origin.trim().to_ascii_lowercase();
    let rest = if let Some(r) = lower.strip_prefix("http://") {
        r
    } else if let Some(r) = lower.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    let host = rest.split('/').next().unwrap_or("");
    let host_no_port = if host.starts_with("[::1]") {
        "[::1]"
    } else {
        host.split(':').next().unwrap_or("")
    };
    matches!(host_no_port, "127.0.0.1" | "localhost" | "[::1]")
}

/// Validate `Host` header against loopback to prevent DNS rebinding attacks.
pub fn is_allowed_loopback_host(host: &str) -> bool {
    let lower = host.trim().to_ascii_lowercase();
    let host_no_port = if lower.starts_with("[::1]") {
        "[::1]"
    } else {
        lower.split(':').next().unwrap_or("")
    };
    matches!(host_no_port, "127.0.0.1" | "localhost" | "[::1]")
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// A shared editor/session credential disables both channels, so a read-only
// session agent can never use its key to modify an owner document.
fn owner_tokens(
    loopback: bool,
    editor: Option<String>,
    session: Option<String>,
    mcp: Option<&str>,
) -> (Option<String>, Option<String>) {
    if !loopback || editor.as_deref().map(str::trim) == session.as_deref().map(str::trim) {
        return (None, None);
    }
    let allowed = |s: &String| valid_owner_token(s, mcp.map(str::trim));
    (editor.filter(allowed), session.filter(allowed))
}

fn valid_owner_token(secret: &str, mcp: Option<&str>) -> bool {
    (32..=256).contains(&secret.len())
        && secret.bytes().all(|b| b.is_ascii_graphic())
        && Some(secret) != mcp
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EditorCommand {
    revision: String,
    text: String,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionQuery {
    query: String,
}

// Read only the live runtime. No new Tape writer, generic tool execution,
// model call, mutation or client-selected principal is involved.
fn owner_session(rt: &RuntimeHandle, body: &[u8]) -> (u16, String) {
    let invalid = || (400, r#"{"error":"invalid_request"}"#.to_owned());
    // Serde also accepts struct fields positionally in JSON arrays.
    if !body.trim_ascii_start().starts_with(b"{") {
        return invalid();
    }
    let Ok(request) = serde_json::from_slice::<SessionQuery>(body) else {
        return invalid();
    };
    if request.query.trim().is_empty()
        || request.query.len() > 256
        || request.query.chars().any(char::is_control)
    {
        return invalid();
    }
    let private = || rt.is_private_mode() != Ok(false) || rt.tape().is_private_mode() != Ok(false);
    let denied = || (403, r#"{"error":"private"}"#.to_owned());
    if private() {
        return denied();
    }
    match rt.session_recall(&request.query) {
        Ok(Some(answer)) if answer.kind == "private" || private() => denied(),
        Ok(Some(answer)) => (200, json!(answer).to_string()),
        Ok(None) => (400, r#"{"error":"unsupported_query"}"#.into()),
        Err(_) => (409, r#"{"error":"session_unavailable"}"#.into()),
    }
}

// The owner channels are never registered as MCP tools or exposed via CORS.
async fn handle_http_conn(
    stream: TcpStream,
    server: McpServer,
    rt: RuntimeHandle,
    expected_token: Option<&str>,
    owner_token: Option<&str>,
    session_token: Option<&str>,
) -> Result<(), String> {
    let mut reader = AsyncBufReader::new(stream);
    let mut request_line = String::new();
    if reader
        .read_line(&mut request_line)
        .await
        .map_err(|e| e.to_string())?
        == 0
    {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    let method = parts.first().copied().unwrap_or("");
    let path = parts.get(1).copied().unwrap_or("/");

    let mut length = None;
    let mut content_type = None;
    let mut malformed = false;
    let mut origin_hdr: Option<String> = None;
    let mut host_hdr: Option<String> = None;
    let mut auth_hdr: Option<String> = None;
    loop {
        let mut hdr = String::new();
        reader
            .read_line(&mut hdr)
            .await
            .map_err(|e| e.to_string())?;
        if hdr == "\r\n" || hdr == "\n" || hdr.is_empty() {
            break;
        }
        if let Some((k, v)) = hdr.split_once(':') {
            malformed |= k.trim() != k;
            let val = v.trim();
            if k.eq_ignore_ascii_case("content-length") {
                malformed |= length.is_some();
                length = val.parse::<usize>().ok();
                malformed |= length.is_none();
            } else if k.eq_ignore_ascii_case("transfer-encoding") {
                malformed = true;
            } else if k.eq_ignore_ascii_case("content-type") {
                malformed |= content_type.replace(val.to_owned()).is_some();
            } else if k.eq_ignore_ascii_case("origin") {
                origin_hdr = Some(val.to_owned());
            } else if k.eq_ignore_ascii_case("host") {
                malformed |= host_hdr.replace(val.to_owned()).is_some();
            } else if k.eq_ignore_ascii_case("authorization") {
                malformed |= auth_hdr.replace(val.to_owned()).is_some();
            }
        }
    }

    let content_length = length.unwrap_or_default();
    if matches!(path, "/owner/editor" | "/owner/session") {
        let session = path == "/owner/session";
        let stream = reader.get_mut();
        let Some(secret) = (if session { session_token } else { owner_token }) else {
            return write_json_response(stream, 404, r#"{"error":"disabled"}"#, None).await;
        };
        let local = stream.local_addr().map_err(|e| e.to_string())?;
        if !local.ip().is_loopback()
            || !stream.peer_addr().is_ok_and(|a| a.ip().is_loopback())
            || origin_hdr.is_some()
            || host_hdr != Some(local.to_string())
        {
            return write_json_response(stream, 403, r#"{"error":"forbidden"}"#, None).await;
        }
        let token = auth_hdr
            .as_deref()
            .and_then(|h| h.strip_prefix("Bearer "))
            .unwrap_or("");
        if !constant_time_eq(token.as_bytes(), secret.as_bytes()) {
            return write_json_response(stream, 401, r#"{"error":"unauthorized"}"#, None).await;
        }
        let invalid = r#"{"error":"invalid_request"}"#;
        if malformed || content_length > 20 * 1024 {
            return write_json_response(stream, 400, invalid, None).await;
        }
        if session {
            if method != "POST"
                || content_type.as_deref() != Some("application/json")
                || !(1..=1024).contains(&content_length)
            {
                return write_json_response(stream, 400, invalid, None).await;
            }
            let mut body = vec![0; content_length];
            reader
                .read_exact(&mut body)
                .await
                .map_err(|e| e.to_string())?;
            let (status, response) = owner_session(&rt, &body);
            return write_json_response(reader.get_mut(), status, &response, None).await;
        }
        let result = match method {
            "GET" if content_length == 0 => rt.editor_request(None, None),
            "POST" if content_type.as_deref() == Some("application/json") => {
                let mut body = vec![0; content_length];
                reader
                    .read_exact(&mut body)
                    .await
                    .map_err(|e| e.to_string())?;
                let Ok(cmd) = serde_json::from_slice::<EditorCommand>(&body) else {
                    return write_json_response(reader.get_mut(), 400, invalid, None).await;
                };
                rt.editor_request(Some(&cmd.revision), Some(&cmd.text))
            }
            _ => return write_json_response(stream, 400, invalid, None).await,
        };
        return match result {
            Ok(view) => write_json_response(reader.get_mut(), 200, &view.to_string(), None).await,
            Err(_) => {
                write_json_response(
                    reader.get_mut(),
                    409,
                    r#"{"error":"editor_conflict"}"#,
                    None,
                )
                .await
            }
        };
    }
    let mut body = vec![0u8; content_length.min(4 * 1024 * 1024)];
    if !body.is_empty() {
        reader
            .read_exact(&mut body)
            .await
            .map_err(|e| e.to_string())?;
    }
    let mut stream = reader.into_inner();

    // Enforce Host header loopback check (anti-DNS-rebinding).
    if let Some(ref host) = host_hdr {
        if !is_allowed_loopback_host(host) {
            write_json_response(&mut stream, 403, r#"{"error":"forbidden_host"}"#, None).await?;
            return Ok(());
        }
    }

    // Enforce strict loopback CORS origin (never wildcard `*`).
    let cors_origin = match origin_hdr {
        Some(ref orig) => {
            if is_allowed_loopback_origin(orig) {
                Some(orig.as_str())
            } else {
                write_json_response(&mut stream, 403, r#"{"error":"forbidden_origin"}"#, None)
                    .await?;
                return Ok(());
            }
        }
        None => None,
    };

    if method == "OPTIONS" {
        let allow_orig = cors_origin
            .map(|o| format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\n"))
            .unwrap_or_default();
        let resp = format!(
            "HTTP/1.1 204 No Content\r\n{allow_orig}Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: 0\r\n\r\n"
        );
        stream
            .write_all(resp.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        return Ok(());
    }

    if method == "GET" && path == "/health" {
        let h = rt.health()?;
        let payload = serde_json::to_string(&h).map_err(|e| e.to_string())?;
        write_json_response(&mut stream, 200, &payload, cors_origin).await?;
        return Ok(());
    }

    // Optional Bearer token authentication for `/mcp` and `/events`.
    if let Some(secret) = expected_token {
        let provided = auth_hdr
            .as_deref()
            .and_then(|h| {
                h.strip_prefix("Bearer ")
                    .or_else(|| h.strip_prefix("bearer "))
            })
            .unwrap_or("");
        if !constant_time_eq(provided.as_bytes(), secret.as_bytes()) {
            write_json_response(&mut stream, 401, r#"{"error":"unauthorized"}"#, cors_origin)
                .await?;
            return Ok(());
        }
    }

    if method == "GET" && path == "/ui/events" {
        let allow_orig = cors_origin
            .map(|o| format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\n"))
            .unwrap_or_default();
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n{allow_orig}\r\n"
        );
        stream
            .write_all(hdr.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        // Emit a non-private status ping; private owner draft text is strictly gated behind `/owner/editor`.
        let status_panel = isr_core::SurfacePanel {
            schema: isr_core::SURFACE_SCHEMA_VERSION.to_owned(),
            panel_id: "hub_status".into(),
            kind: "status".into(),
            title: "ISR HUB".into(),
            revision: rt
                .health()
                .map(|h| h.state_rev.to_string())
                .unwrap_or_default(),
            phase: "READY".into(),
            badges: vec!["isr.surface/v1".into()],
            token_delta: 0,
            checks_status: "passed".into(),
            regions: vec![],
            actions: vec![],
        };
        if let Ok(line) = serde_json::to_string(&isr_core::UiEvent::PanelOpen {
            panel: status_panel,
        }) {
            let frame = format!("data: {line}\n\n");
            if stream.write_all(frame.as_bytes()).await.is_err() {
                return Ok(());
            }
        }
        let mut rx = rt.subscribe_tape();
        while let Ok(ev) = rx.recv().await {
            if matches!(
                ev.payload,
                isr_core::TapePayload::UiChange { .. }
                    | isr_core::TapePayload::DocSessionEvent { .. }
            ) {
                let patch_panel = isr_core::SurfacePanel {
                    schema: isr_core::SURFACE_SCHEMA_VERSION.to_owned(),
                    panel_id: "hub_status".into(),
                    kind: "status".into(),
                    title: "ISR HUB".into(),
                    revision: ev.seq.to_string(),
                    phase: "UPDATED".into(),
                    badges: vec![ev.payload.kind_name().to_owned()],
                    token_delta: 0,
                    checks_status: "passed".into(),
                    regions: vec![],
                    actions: vec![],
                };
                if let Ok(line) = serde_json::to_string(&isr_core::UiEvent::PanelPatch {
                    panel_id: "hub_status".into(),
                    revision: ev.seq.to_string(),
                    panel: patch_panel,
                }) {
                    let frame = format!("data: {line}\n\n");
                    if stream.write_all(frame.as_bytes()).await.is_err() {
                        break;
                    }
                }
            }
        }
        return Ok(());
    }

    if method == "GET" && path == "/events" {
        let allow_orig = cors_origin
            .map(|o| format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\n"))
            .unwrap_or_default();
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{allow_orig}\r\n"
        );
        stream
            .write_all(hdr.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        let mut rx = rt.subscribe_tape();
        while let Ok(ev) = rx.recv().await {
            if let Ok(line) = serde_json::to_string(&ev) {
                let frame = format!("data: {line}\n\n");
                if stream.write_all(frame.as_bytes()).await.is_err() {
                    break;
                }
            }
        }
        return Ok(());
    }

    if method == "POST" && (path == "/mcp" || path == "/") {
        let resp_val = server.handle_message(&body);
        let payload = resp_val.to_string();
        write_json_response(&mut stream, 200, &payload, cors_origin).await?;
        return Ok(());
    }

    write_json_response(&mut stream, 404, r#"{"error":"not_found"}"#, cors_origin).await
}

async fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    body: &str,
    cors_origin: Option<&str>,
) -> Result<(), String> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        409 => "Conflict",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        _ => "Error",
    };
    let allow_orig = cors_origin
        .map(|o| format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\n"))
        .unwrap_or_default();
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\n{allow_orig}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(resp.as_bytes())
        .await
        .map_err(|e| e.to_string())
}

/// Probe a downstream stdio MCP server with a scrubbed environment (`env_clear()` + allowlisted
/// `secret_refs`) and convert its discovered tools into pinned `ToolSpec`s (§9.1 / HLT-024).
pub fn discover_stdio_server_tools(entry: &McpServerEntry) -> Result<Vec<ToolSpec>, String> {
    McpClientConnection::connect(entry)?.list_tools(&entry.allow)
}

fn parse_level(s: Option<&str>) -> AttentionLevel {
    match s.unwrap_or("info").to_ascii_lowercase().as_str() {
        "warn" | "warning" => AttentionLevel::Warn,
        "page" | "urgent" => AttentionLevel::Page,
        _ => AttentionLevel::Info,
    }
}

fn parse_lane(s: &str) -> Option<TapeLane> {
    match s.to_ascii_lowercase().as_str() {
        "heard" => Some(TapeLane::Heard),
        "known" => Some(TapeLane::Known),
        "thought" => Some(TapeLane::Thought),
        "did" => Some(TapeLane::Did),
        "said" => Some(TapeLane::Said),
        "meta" => Some(TapeLane::Meta),
        _ => None,
    }
}

fn outward_tool_definitions() -> Value {
    json!([
        { "name": "isr_approval_resolve", "description": "Deny a pending request. Approval requires an independent owner channel.", "inputSchema": { "type": "object", "properties": { "id": { "type": "string" }, "approve": { "type": "boolean" } }, "required": ["id", "approve"] } },
        { "name": "isr_approvals_list", "description": "List pending tool approvals waiting for owner confirmation.", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "isr_ask", "description": "Speak a question and await one user turn.", "inputSchema": { "type": "object", "properties": { "question": { "type": "string" } }, "required": ["question"] } },
        { "name": "isr_conversation_recent", "description": "Read recent TurnViews (heard, known, did, said).", "inputSchema": { "type": "object", "properties": { "limit": { "type": "integer" } } } },
        { "name": "isr_decision_acquire", "description": "Acquire exclusive decision epoch lease for host-directed mode.", "inputSchema": { "type": "object", "properties": { "holder": { "type": "string" } }, "required": ["holder"] } },
        { "name": "isr_decision_submit", "description": "Submit a host-directed turn under an active decision lease.", "inputSchema": { "type": "object", "properties": { "holder": { "type": "string" }, "expected_epoch": { "type": "integer" }, "user_text": { "type": "string" }, "reply": { "type": "string" } }, "required": ["holder", "expected_epoch", "user_text", "reply"] } },
        { "name": "isr_do", "description": "Execute a natural-language utterance through the Tier-0 Reflex Engine.", "inputSchema": { "type": "object", "properties": { "utterance": { "type": "string" } }, "required": ["utterance"] } },
        { "name": "isr_feedback_record", "description": "Record human label, edit, or blind A/B vote onto the Tape.", "inputSchema": { "type": "object", "properties": { "turn_id": { "type": "string" }, "decision": { "type": "string" }, "edited_text": { "type": "string" }, "blind_pair_choice": { "type": "string" } }, "required": ["turn_id", "decision"] } },
        { "name": "isr_health_get", "description": "Inspect ISR runtime health, Tape head seq, theme, and floor state.", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "isr_interrupt", "description": "Yield/cancel active speech generation immediately.", "inputSchema": { "type": "object", "properties": { "reason": { "type": "string" } } } },
        { "name": "isr_memory_list", "description": "List all memory facts and lessons with their promotion states.", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "isr_memory_promote", "description": "Promote a shadow/proposed memory fact or lesson into active prompts.", "inputSchema": { "type": "object", "properties": { "id": { "type": "string" } }, "required": ["id"] } },
        { "name": "isr_memory_propose", "description": "Propose a memory fact (enters as shadow state).", "inputSchema": { "type": "object", "properties": { "text": { "type": "string" }, "turn_id": { "type": "string" } }, "required": ["text"] } },
        { "name": "isr_memory_quarantine", "description": "Quarantine a memory fact or lesson so it is excluded from prompts.", "inputSchema": { "type": "object", "properties": { "id": { "type": "string" } }, "required": ["id"] } },
        { "name": "isr_memory_search", "description": "Search promoted user facts.", "inputSchema": { "type": "object", "properties": { "query": { "type": "string" }, "limit": { "type": "integer" } } } },
        { "name": "isr_notify", "description": "Offer proactive notification through the Initiative Gate.", "inputSchema": { "type": "object", "properties": { "title": { "type": "string" }, "level": { "type": "string" }, "allow_page": { "type": "boolean" } }, "required": ["title"] } },
        { "name": "isr_private_mode", "description": "Enable Private Mode. Only the local owner can disable it.", "inputSchema": { "type": "object", "properties": { "enabled": { "const": true } }, "required": ["enabled"] } },
        { "name": "isr_say", "description": "Speak concise text through XSR and record on the Tape.", "inputSchema": { "type": "object", "properties": { "text": { "type": "string" }, "priority": { "type": "string" } }, "required": ["text"] } },
        { "name": "isr_state_get", "description": "Read the live World State tree.", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "isr_state_put", "description": "Push a typed value into World State and Tape known lane.", "inputSchema": { "type": "object", "properties": { "path": { "type": "string" }, "value": {}, "priority": { "type": "string" }, "ttl_ms": { "type": "integer" } }, "required": ["path", "value"] } },
        { "name": "isr_tape_query", "description": "Query raw 6-lane Tape events by seq, lane, or turn_id.", "inputSchema": { "type": "object", "properties": { "after_seq": { "type": "integer" }, "lane": { "type": "string" }, "turn_id": { "type": "string" }, "limit": { "type": "integer" } } } },
        { "name": "isr_theme_get", "description": "Inspect active OKLCH solved theme, contrast ratios, and CSS variables.", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "isr_theme_set", "description": "Switch light/dark mode, apply a preset, or semantically tweak OKLCH theme.", "inputSchema": { "type": "object", "properties": { "mode": { "type": "string" }, "preset": { "type": "string" }, "warmth_delta": { "type": "number" }, "bg_l_delta": { "type": "number" }, "contrast_delta": { "type": "number" }, "chroma_delta": { "type": "number" }, "dim_boost": { "type": "boolean" }, "cvd": { "type": "string" } } } },
        { "name": "isr_tools_list", "description": "List all registered built-in and MCP tools with Voice Cards.", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "isr_turn_get", "description": "Project a single TurnView by turn_id.", "inputSchema": { "type": "object", "properties": { "turn_id": { "type": "string" } }, "required": ["turn_id"] } },
        { "name": "isr_undo", "description": "Undo the most recent reversible state/UI action (or specific token).", "inputSchema": { "type": "object", "properties": { "token": { "type": "string" } } } }
    ])
}

fn outward_resource_definitions() -> Value {
    json!([
        { "uri": "isr://conversation/current", "name": "Current Conversation Turns", "mimeType": "application/json" },
        { "uri": "isr://health", "name": "ISR Runtime Health", "mimeType": "application/json" },
        { "uri": "isr://persona", "name": "Active Persona", "mimeType": "application/json" },
        { "uri": "isr://state", "name": "Live World State Tree", "mimeType": "application/json" },
        { "uri": "isr://tape/tail", "name": "Recent 6-Lane Tape Events", "mimeType": "application/json" },
        { "uri": "isr://theme", "name": "Active OKLCH Solved Theme & CSS Variables", "mimeType": "application/json" }
    ])
}

#[cfg(test)]
mod session_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use isr_config::LayeredConfig;
    use isr_core::PersonaConfig;

    #[test]
    fn malformed_arguments_cannot_select_a_mutation_or_deny_a_request() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = LayeredConfig::default();
        cfg.paths.data_dir = dir.path().display().to_string();
        let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).unwrap();
        let mcp = McpServer::new(rt.clone(), "mcp:http");
        let before = rt.get_state_map().unwrap();
        let parse_error = mcp.handle_message(br#"{"method":"tools/call","#);
        assert_eq!(parse_error["error"]["code"], -32700);
        assert!(parse_error["id"].is_null());
        for (name, arguments) in [
            ("isr_state_put", json!({"value": 1})),
            ("isr_state_put", json!({"path": "external/value"})),
            ("isr_state_put", json!({"path":"  ", "value":1})),
            ("isr_approval_resolve", json!({"id":"req"})),
            (
                "isr_approval_resolve",
                json!({"id":"req","approve":"false"}),
            ),
            ("isr_decision_acquire", json!({})),
            ("isr_feedback_record", json!({"turn_id":"one"})),
            ("isr_interrupt", json!([])),
        ] {
            let reply = mcp.handle_jsonrpc(&json!({"id":1,"method":"tools/call",
                "params":{"name":name,"arguments":arguments}}));
            assert_eq!(reply["error"]["code"], -32602, "{name}");
        }
        assert_eq!(rt.get_state_map().unwrap(), before);
        let read = mcp.handle_jsonrpc(&json!({"id":2,"method":"tools/call",
            "params":{"name":"isr_state_get"}}));
        assert_eq!(read["result"]["isError"], false);
    }

    #[test]
    fn ordinary_mcp_cannot_read_notes_or_unlock_private_editing() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = LayeredConfig::default();
        cfg.paths.data_dir = dir.path().display().to_string();
        let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).unwrap();
        let mcp = McpServer::new(rt.clone(), "mcp:http");
        let call = |name: &str, arguments: Value| {
            mcp.handle_jsonrpc(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": { "name": name, "arguments": arguments }
        }))
        };
        let private_note = "reserved owner detail";
        for command in [
            "edit mission",
            private_note,
            "review changes",
            "save",
            "edit mission",
            private_note,
        ] {
            rt.owner_edit(command, true).unwrap();
        }
        for uri in [
            "isr://persona",
            "isr://tape/tail",
            "isr://conversation/current",
        ] {
            let resource = mcp.handle_jsonrpc(&json!({
                "jsonrpc":"2.0", "id":1, "method":"resources/read", "params":{"uri":uri}
            }));
            assert!(resource["result"]["contents"].is_array());
            assert!(!resource.to_string().contains(private_note));
        }
        assert_eq!(
            call("isr_private_mode", json!({"enabled":true}))["result"]["isError"],
            false
        );
        for (tool, args) in [
            ("isr_private_mode", json!({"enabled":false})),
            ("isr_do", json!({"utterance":"back on the record"})),
            ("isr_do", json!({"utterance":"unlock writes"})),
        ] {
            assert_eq!(call(tool, args)["result"]["isError"], true);
            assert!(rt.is_private_mode().unwrap());
            assert!(rt.editor_request(None, None).is_err());
        }
    }

    #[tokio::test]
    async fn editor_requires_distinct_loopback_owner_and_exact_revision() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = LayeredConfig::default();
        cfg.paths.data_dir = dir.path().display().to_string();
        let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).unwrap();
        let server = McpServer::new(rt.clone(), "mcp:http");
        let mcp = "a".repeat(32);
        let owner = "b".repeat(32);
        assert!(!valid_owner_token(&mcp, Some(&mcp)));
        assert!(!valid_owner_token("short", None));
        assert!(valid_owner_token(&owner, Some(&mcp)));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/owner/editor", listener.local_addr().unwrap());
        let secret = owner.clone();
        let regular = mcp.clone();
        let task = tokio::spawn(async move {
            for i in 0..7 {
                let (stream, _) = listener.accept().await.unwrap();
                handle_http_conn(
                    stream,
                    server.clone(),
                    rt.clone(),
                    Some(&regular),
                    (i > 0).then_some(secret.as_str()),
                    None,
                )
                .await
                .unwrap();
            }
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let get = || client.get(&url).bearer_auth(&owner);
        assert_eq!(get().send().await.unwrap().status(), 404);
        assert_eq!(
            client
                .get(&url)
                .bearer_auth(mcp)
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
        assert_eq!(
            get()
                .header("Origin", "http://localhost")
                .send()
                .await
                .unwrap()
                .status(),
            403
        );
        let response = get().send().await.unwrap();
        assert_eq!(response.headers()["cache-control"], "no-store");
        let view = response.json::<Value>().await.unwrap();
        assert!(view["document"].is_null());
        let start = || {
            client
                .post(&url)
                .bearer_auth(&owner)
                .json(&json!({"revision":view["revision"], "text":"edit mission"}))
        };
        let draft = start().send().await.unwrap().json::<Value>().await.unwrap();
        assert_eq!(draft["document"], "mission.md");
        assert_eq!(start().send().await.unwrap().status(), 409);
        assert_eq!(
            get().send().await.unwrap().json::<Value>().await.unwrap()["revision"],
            draft["revision"]
        );
        task.await.unwrap();
    }

    #[test]
    fn loopback_origin_and_host_validation_blocks_external_origins() {
        assert!(is_allowed_loopback_origin("http://127.0.0.1:4173"));
        assert!(is_allowed_loopback_origin("http://localhost:5173"));
        assert!(is_allowed_loopback_origin("http://[::1]:18910"));
        assert!(!is_allowed_loopback_origin("https://evil.example.com"));
        assert!(!is_allowed_loopback_origin("http://127.0.0.1.evil.com"));
        assert!(!is_allowed_loopback_origin("null"));

        assert!(is_allowed_loopback_host("127.0.0.1:18910"));
        assert!(is_allowed_loopback_host("localhost:18910"));
        assert!(!is_allowed_loopback_host("attacker.rebind.io:18910"));
    }

    #[test]
    fn mcp_server_supports_2026_discover_theme_undo_and_prompts_get() {
        let dir = std::env::temp_dir().join(format!("isr-mcp-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = LayeredConfig::default();
        cfg.paths.data_dir = dir.display().to_string();
        let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).expect("start rt");
        let srv = McpServer::new(rt.clone(), "claude-code");

        for (bad, code) in [
            (json!({"id":1,"method":false}), -32600),
            (json!({"id":1,"method":"tools/call","params":[]}), -32602),
        ] {
            assert_eq!(srv.handle_jsonrpc(&bad)["error"]["code"], code);
        }
        let disc = srv.handle_jsonrpc(&json!({"jsonrpc":"2.0","id":1,"method":"server/discover"}));
        assert_eq!(disc["result"]["protocolVersion"], MCP_PROTOCOL_LATEST);

        let put = srv.handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "isr_state_put",
                "arguments": { "path": "fleet/xbabe2/progress", "value": "417/600" }
            }
        }));
        assert_eq!(put["result"]["isError"], false);

        let theme = srv.handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "isr_theme_set", "arguments": { "mode": "light" } }
        }));
        assert_eq!(theme["result"]["isError"], false);

        let get_theme = srv.handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "isr_theme_get", "arguments": {} }
        }));
        assert_eq!(
            get_theme["result"]["structuredContent"]["solved"]["resolved_polarity"],
            "light"
        );

        let undo = srv.handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "isr_undo", "arguments": {} }
        }));
        assert_eq!(undo["result"]["isError"], false);

        let prompt = srv.handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "prompts/get",
            "params": { "name": "isr/voice-brain" }
        }));
        assert!(prompt["result"]["messages"][0]["content"]["text"]
            .as_str()
            .unwrap_or("")
            .contains("Plain spoken English"));

        drop(srv);
        drop(rt);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn ui_events_sse_requires_loopback_and_never_leaks_private_drafts() {
        let dir = std::env::temp_dir().join(format!("isr_ui_events_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = LayeredConfig::default();
        cfg.paths.data_dir = dir.display().to_string();
        let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).expect("rt");
        rt.owner_edit("edit personality", true).expect("open draft");
        rt.owner_edit("top secret private owner draft note", true)
            .expect("draft note");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let rt_srv = rt.clone();
        let srv = tokio::spawn(async move {
            for _ in 0..2 {
                if let Ok((stream, _)) = listener.accept().await {
                    let _ = handle_http_conn(
                        stream,
                        McpServer::new(rt_srv.clone(), "studio"),
                        rt_srv.clone(),
                        None,
                        None,
                        None,
                    )
                    .await;
                }
            }
        });

        // External origin is blocked (403)
        let mut bad = TcpStream::connect(addr).await.expect("connect bad");
        bad.write_all(
            format!(
                "GET /ui/events HTTP/1.1\r\nHost: {addr}\r\nOrigin: https://evil.example\r\n\r\n"
            )
            .as_bytes(),
        )
        .await
        .unwrap();
        let mut bad_buf = [0u8; 512];
        let n = bad.read(&mut bad_buf).await.unwrap();
        assert!(String::from_utf8_lossy(&bad_buf[..n]).starts_with("HTTP/1.1 403"));
        drop(bad);

        // Loopback SSE streams valid isr.surface/v1 event with zero private draft leakage
        let mut ok = TcpStream::connect(addr).await.expect("connect ok");
        ok.write_all(
            format!("GET /ui/events HTTP/1.1\r\nHost: {addr}\r\nOrigin: http://{addr}\r\n\r\n")
                .as_bytes(),
        )
        .await
        .unwrap();
        let mut ok_buf = [0u8; 2048];
        let n = tokio::time::timeout(std::time::Duration::from_secs(2), ok.read(&mut ok_buf))
            .await
            .expect("read timeout")
            .unwrap();
        let resp = String::from_utf8_lossy(&ok_buf[..n]);
        assert!(resp.contains("HTTP/1.1 200 OK"));
        assert!(resp.contains("text/event-stream"));
        assert!(resp.contains("isr.surface/v1"));
        assert!(!resp.contains("top secret private owner draft note"));
        drop(ok);
        srv.abort();
        drop(rt);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
