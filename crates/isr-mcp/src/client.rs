//! Persistent supervised stdio MCP Client Hub (`McpClientHub`):
//! - Spawns downstream MCP servers (e.g. TypeScript `@isr/mcp-*` servers) with a scrubbed
//!   environment (`env_clear()` + minimal `PATH` + explicit `@env:`/`@file:`/`@keychain:` refs)
//! - Performs `initialize` + `tools/list` discovery and registers tools with catalog SHA-256 pinning
//! - Executes live `tools/call` and `resources/read` over persistent stdio JSON-RPC streams
//! - Includes per-server circuit breaker protection so dead servers never stall turns.

use std::collections::BTreeMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, ChildStdout, Command};

use isr_config::{resolve_secret_ref, McpServerEntry};
use isr_core::{
    AttentionLevel, ConfirmTier, LatencyClass, SideEffectClass, VoiceCard, TOOLCARD_SCHEMA_VERSION,
};
use isr_runtime::RuntimeHandle;
use isr_tools::ToolSpec;
use serde_json::{json, Value};

use crate::MCP_PROTOCOL_COMPAT;

const CIRCUIT_BREAKER_LIMIT: u32 = 3;

const RPC_BUDGET: Duration = Duration::from_secs(4);
const MAX_FRAME: u64 = 4 * 1024 * 1024;

struct Request {
    body: Value,
    deadline: Instant,
    answer: SyncSender<Result<Value, String>>,
}

/// Each server gets one IO worker. A timeout drops the entire persistent
/// session: a partial request or stale frame must never cross calls.
struct ConnIo {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl ConnIo {
    async fn rpc(&mut self, body: &Value, deadline: Instant) -> Result<Value, String> {
        let frame = format!("{body}\n");
        if Instant::now() >= deadline {
            return Err("expired MCP request".into());
        }
        self.stdin
            .write_all(frame.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        self.stdin.flush().await.map_err(|e| e.to_string())?;
        let mut line = String::new();
        let mut replies = (&mut self.stdout).take(MAX_FRAME);
        loop {
            line.clear();
            let n = replies
                .read_line(&mut line)
                .await
                .map_err(|e| e.to_string())?;
            if n == 0 || !line.ends_with('\n') {
                return Err("MCP stdout closed or reply exceeded budget".into());
            }
            if line.trim().is_empty() {
                continue;
            }
            let val: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            if val["id"] == body["id"] {
                if let Some(err) = val.get("error") {
                    return Err(format!(
                        "MCP RPC error: {}",
                        err["message"].as_str().unwrap_or("unknown")
                    ));
                }
                return val
                    .get("result")
                    .cloned()
                    .ok_or_else(|| "missing MCP result".into());
            }
        }
    }
}

/// Persistent JSON-RPC 2.0 stdio connection to one downstream MCP server.
pub struct McpClientConnection {
    name: String,
    state_uris: Vec<String>,
    io: Mutex<tokio::sync::mpsc::Sender<Request>>,
    wire_names: Mutex<BTreeMap<String, String>>,
    trusted_reads: Vec<String>,
    pin: Option<String>,
    next_id: AtomicU64,
    consecutive_failures: AtomicU32,
}

enum Transport {
    Stdio(ConnIo),
    Http(crate::http_client::Http),
}
impl Transport {
    fn open(entry: &McpServerEntry) -> Result<(Self, Option<tokio::process::Child>), String> {
        if let Some(url) = &entry.url {
            if !entry.command.is_empty() {
                return Err("choose exactly one MCP transport".into());
            }
            return Ok((
                Transport::Http(crate::http_client::Http::new(url, entry.token.as_deref())?),
                None,
            ));
        }
        let (bin, args) = entry
            .command
            .split_first()
            .ok_or_else(|| format!("MCP server '{}' missing command", entry.name))?;

        let mut env_map = BTreeMap::new();
        if let Ok(path_val) = std::env::var("PATH") {
            env_map.insert("PATH".to_owned(), path_val);
        }
        for (k, v) in &entry.env {
            let resolved = if v.starts_with('@') {
                resolve_secret_ref(v)?
            } else {
                v.clone()
            };
            env_map.insert(k.clone(), resolved);
        }

        let mut child = Command::new(bin)
            .args(args)
            .kill_on_drop(true)
            .env_clear()
            .envs(&env_map)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn MCP server '{}' ({bin}): {e}", entry.name))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("MCP server '{}' stdin unavailable", entry.name))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("MCP server '{}' stdout unavailable", entry.name))?;

        Ok((
            Transport::Stdio(ConnIo {
                stdin,
                stdout: BufReader::new(stdout),
            }),
            Some(child),
        ))
    }
    async fn serve(
        entry: McpServerEntry,
        mut requests: tokio::sync::mpsc::Receiver<Request>,
        ready: SyncSender<Result<(), String>>,
    ) {
        let (mut io, child) = match Self::open(&entry) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = ready.send(Err(e));
                return;
            }
        };
        if ready.send(Ok(())).is_ok() {
            while let Some(req) = requests.recv().await {
                if req.deadline <= Instant::now() {
                    let _ = req.answer.send(Err("expired MCP request".into()));
                    continue;
                }
                let exchange = async {
                    match &mut io {
                        Transport::Stdio(s) => s.rpc(&req.body, req.deadline).await,
                        Transport::Http(h) => h.rpc(&req.body, req.deadline).await,
                    }
                };
                match tokio::time::timeout_at(req.deadline.into(), exchange).await {
                    Ok(reply) => {
                        if req.answer.send(reply).is_err() {
                            break;
                        }
                    }
                    Err(_) => {
                        drop(req.answer);
                        break;
                    }
                }
            }
        }
        drop(io);
        if let Some(mut child) = child {
            let _ = child.kill().await;
        }
    }
}

impl McpClientConnection {
    pub fn connect(entry: &McpServerEntry) -> Result<Self, String> {
        let (io, requests) = tokio::sync::mpsc::channel(1);
        let (ready, opened) = sync_channel(1);
        let config = entry.clone();
        std::thread::Builder::new()
            .name("mcp-transport".into())
            .spawn(move || {
                match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt.block_on(Transport::serve(config, requests, ready)),
                    Err(e) => {
                        let _ = ready.send(Err(e.to_string()));
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        opened
            .recv_timeout(RPC_BUDGET)
            .map_err(|_| "MCP connection startup timed out")??;
        let conn = Self {
            name: entry.name.clone(),
            state_uris: entry.state.clone(),
            io: Mutex::new(io),
            wire_names: Mutex::default(),
            trusted_reads: entry.trusted_reads.clone(),
            pin: entry.pin_sha256.clone(),
            next_id: AtomicU64::new(1),
            consecutive_failures: AtomicU32::new(0),
        };

        // Handshake (2025-11-25 compat works universally with both 2025-11-25 and 2026-07-28 servers).
        let _ = conn.rpc(
            "initialize",
            json!({
                "protocolVersion": MCP_PROTOCOL_COMPAT,
                "capabilities": {},
                "clientInfo": { "name": "isr-mcp-hub", "version": env!("CARGO_PKG_VERSION") }
            }),
        )?;
        if entry.url.is_some() {
            conn.exchange(
                json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}),
                Instant::now() + RPC_BUDGET,
            )?;
        }
        Ok(conn)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn is_circuit_open(&self) -> bool {
        self.consecutive_failures.load(Ordering::Relaxed) >= CIRCUIT_BREAKER_LIMIT
    }

    fn rpc(&self, method: &str, params: Value) -> Result<Value, String> {
        self.rpc_until(method, params, Instant::now() + RPC_BUDGET)
    }

    fn rpc_until(&self, method: &str, params: Value, deadline: Instant) -> Result<Value, String> {
        if self.is_circuit_open() {
            return Err(format!(
                "MCP server '{}' circuit breaker open after {} consecutive failures",
                self.name, CIRCUIT_BREAKER_LIMIT
            ));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        self.exchange(req, deadline)
    }

    fn exchange(&self, body: Value, deadline: Instant) -> Result<Value, String> {
        // Busy callers must never queue a write behind another stalled operation.
        let io = self
            .io
            .try_lock()
            .map_err(|_| "MCP transport busy or poisoned")?;
        if Instant::now() >= deadline || self.is_circuit_open() {
            return Err("expired or unavailable MCP request".into());
        }
        let (answer, reply) = sync_channel(1);
        io.try_send(Request {
            body,
            deadline,
            answer,
        })
        .map_err(|_| "MCP transport unavailable")?;
        let res = reply
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|_| {
                self.consecutive_failures
                    .store(CIRCUIT_BREAKER_LIMIT, Ordering::Relaxed);
                "MCP session quarantined (outcome_unknown)"
            })?;
        match res {
            Ok(v) => {
                self.consecutive_failures.store(0, Ordering::Relaxed);
                Ok(v)
            }
            Err(e) => {
                self.consecutive_failures.fetch_add(1, Ordering::Relaxed);
                Err(e)
            }
        }
    }

    /// Review only. This performs discovery without registering or trusting any tools.
    pub fn inspect_catalog(&self) -> Result<Value, String> {
        let result = self.rpc("tools/list", json!({}))?;
        let pin = isr_core::sha256_hex(result.to_string().as_bytes());
        Ok(json!({"pin_sha256":pin,"catalog":result}))
    }
    pub fn list_tools(&self, allowlist: &[String]) -> Result<Vec<ToolSpec>, String> {
        let result = self.rpc("tools/list", json!({}))?;
        self.validate_catalog(result, allowlist)
    }

    fn validate_catalog(
        &self,
        result: Value,
        allowlist: &[String],
    ) -> Result<Vec<ToolSpec>, String> {
        let arr = result
            .get("tools")
            .and_then(Value::as_array)
            .ok_or("missing MCP tools array")?;
        let mut names = BTreeMap::new();
        let pin = isr_core::sha256_hex(result.to_string().as_bytes());
        if self.pin.as_deref().is_some_and(|p| p != pin) {
            return Err("MCP catalog pin mismatch".into());
        }
        if arr.len() > 512 || result.get("nextCursor").is_some_and(|v| !v.is_null()) {
            return Err("incomplete MCP catalog".into());
        }
        let mut out = Vec::new();
        for t in arr {
            let raw_name = t.get("name").and_then(Value::as_str).unwrap_or("");
            if raw_name.is_empty() {
                return Err("missing MCP tool name".into());
            }
            if !allowlist.is_empty()
                && !allowlist.iter().any(|p| {
                    p == "*"
                        || p == raw_name
                        || p.strip_suffix('*')
                            .is_some_and(|pre| raw_name.starts_with(pre))
                })
            {
                continue;
            }
            let prefix = format!("{}.", self.name);
            let short = raw_name.strip_prefix(&prefix).unwrap_or(raw_name);
            let namespaced = format!("{prefix}{short}");
            if short.is_empty() || short.contains(char::is_control) {
                return Err("invalid MCP tool name".into());
            }
            if names
                .insert(short.to_owned(), raw_name.to_owned())
                .is_some()
            {
                return Err("duplicate MCP wire name".into());
            }
            let desc = t
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let schema = t
                .get("inputSchema")
                .filter(|schema| schema["type"] == "object")
                .cloned()
                .ok_or("MCP tool requires an object input schema")?;
            let (side_effect, confirm) = if self.pin.is_some()
                && !matches!(
                    namespaced.as_str(),
                    "admiralty.order_create_from_text"
                        | "admiralty.order_approve"
                        | "jeryu.review"
                        | "jeryu.pr_review"
                )
                && self.trusted_reads.iter().any(|n| n == raw_name)
            {
                (SideEffectClass::Read, ConfirmTier::None)
            } else {
                (
                    SideEffectClass::WriteIrreversible,
                    ConfirmTier::SecondChannel,
                )
            };
            out.push(ToolSpec {
                name: namespaced.clone(),
                server: format!("mcp:{}", self.name),
                description: desc,
                input_schema: schema,
                card: VoiceCard {
                    schema: TOOLCARD_SCHEMA_VERSION.into(),
                    tool: namespaced,
                    speakable: raw_name.replace('_', " "),
                    latency_class: LatencyClass::Quick,
                    side_effect,
                    confirm,
                    interruptible: true,
                    filler: vec![format!("Checking {}.", self.name)],
                    result_say: None,
                    state_writes: vec![],
                    examples: vec![],
                    enabled_when: "awake".into(),
                },
            });
        }
        *self.wire_names.lock().map_err(|_| "MCP mapping lock")? = names;
        Ok(out)
    }

    fn call_tool(
        &self,
        raw_tool_name: &str,
        args: Value,
        deadline: Instant,
    ) -> Result<Value, String> {
        let result = self.rpc_until(
            "tools/call",
            json!({
                "name": raw_tool_name,
                "arguments": args
            }),
            deadline,
        )?;
        if result.get("isError").and_then(Value::as_bool) == Some(true) {
            let msg = result
                .get("content")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(|c| c.get("text"))
                .and_then(Value::as_str)
                .unwrap_or("tool returned isError=true");
            return Err(msg.to_owned());
        }
        if let Some(sc) = result.get("structuredContent") {
            return Ok(sc.clone());
        }
        Ok(result)
    }

    fn read_resource(&self, uri: &str) -> Result<Value, String> {
        let result = self.rpc("resources/read", json!({ "uri": uri }))?;
        resource_value(uri, &result)
    }
}

fn resource_value(uri: &str, result: &Value) -> Result<Value, String> {
    let Some([item]) = result["contents"].as_array().map(Vec::as_slice) else {
        return Err("expected one MCP state resource".into());
    };
    if item["uri"] != uri {
        return Err("MCP resource identity mismatch".into());
    }
    let text = item["text"].as_str().ok_or("missing MCP state text")?;
    match item["mimeType"].as_str() {
        Some("application/json") => {
            serde_json::from_str(text).map_err(|_| "invalid MCP state JSON".into())
        }
        Some("text/plain") => Ok(Value::String(text.to_owned())),
        _ => Err("unsupported MCP state media type".into()),
    }
}

/// Hub supervising all persistent downstream MCP servers and routing namespaced calls.
#[derive(Clone, Default)]
pub struct McpClientHub {
    conns: Arc<Mutex<BTreeMap<String, Arc<McpClientConnection>>>>,
}

impl McpClientHub {
    pub fn new() -> Self {
        Self::default()
    }

    /// Connect to a stdio MCP server, discover its tools, and register them into `RuntimeHandle`.
    pub fn attach_server(
        &self,
        entry: &McpServerEntry,
        rt: &RuntimeHandle,
    ) -> Result<Vec<ToolSpec>, String> {
        self.attach(entry, rt, false)
    }
    fn attach(
        &self,
        entry: &McpServerEntry,
        rt: &RuntimeHandle,
        builtin: bool,
    ) -> Result<Vec<ToolSpec>, String> {
        if entry.name.is_empty() || entry.name.contains('.') {
            return Err("invalid MCP namespace".into());
        }
        if !builtin && !entry.state.is_empty() && entry.pin_sha256.is_none() {
            return Err("MCP state subscriptions require a catalog pin".into());
        }
        let conn = Arc::new(McpClientConnection::connect(entry)?);
        let mut tools = conn.list_tools(&entry.allow)?;
        let existing = rt.list_tools()?;
        let mut seen = std::collections::BTreeSet::new();
        for spec in &mut tools {
            if !seen.insert(spec.name.clone()) || existing.iter().any(|t| t.name == spec.name) {
                return Err("duplicate MCP tool".into());
            }
            if builtin
                && matches!(
                    spec.name.as_str(),
                    "fleet.get_run_status"
                        | "fleet.node_health"
                        | "fleet.disk_gpu_telemetry"
                        | "dev.git_status_diff"
                        | "dev.read_file_lines"
                        | "dev.git_log_recent"
                        | "dev.code_search"
                        | "dev.repo_pulse"
                        | "macos.get_system_context"
                        | "macos.get_active_window"
                        | "macos.system_appearance_get"
                        | "calendar.list_schedule"
                )
            {
                spec.card.side_effect = SideEffectClass::Read;
                spec.card.confirm = ConfirmTier::None;
            }
        }
        let mut guard = self
            .conns
            .lock()
            .map_err(|_| "MCP hub mutex poisoned".to_owned())?;
        if guard.contains_key(&entry.name) {
            return Err("duplicate MCP namespace".into());
        }
        for spec in &tools {
            rt.register_tool(spec.clone(), builtin || entry.pin_sha256.is_some())?;
        }
        guard.insert(entry.name.clone(), conn);
        Ok(tools)
    }

    /// Auto-attach any built local TypeScript MCP servers (`packages/mcp-*/dist/index.js`).
    pub fn attach_builtin_ts_servers(
        &self,
        repo_root: &std::path::Path,
        rt: &RuntimeHandle,
    ) -> Vec<String> {
        let candidates = [
            (
                "fleet",
                "packages/mcp-fleet-monitor/dist/index.js",
                vec!["fleet://runs/active".to_owned()],
            ),
            (
                "macos",
                "packages/mcp-macos-context/dist/index.js",
                vec![
                    "os://power-thermal".to_owned(),
                    "os://active-window".to_owned(),
                ],
            ),
            (
                "dev",
                "packages/mcp-dev-workspace/dist/index.js",
                vec!["dev://git-status".to_owned()],
            ),
            (
                "calendar",
                "packages/mcp-calendar-reminders/dist/index.js",
                vec!["calendar://next-events".to_owned()],
            ),
            ("web", "packages/mcp-web-research/dist/index.js", vec![]),
        ];

        let data_dir = rt
            .tape()
            .data_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_default();

        let mut attached = Vec::new();
        for (name, rel, state_uris) in candidates {
            let script = repo_root.join(rel);
            if !script.is_file() {
                continue;
            }
            let mut env = BTreeMap::new();
            if !data_dir.is_empty() {
                env.insert("ISR_DATA_DIR".to_owned(), data_dir.clone());
            }
            let entry = McpServerEntry {
                name: name.to_owned(),
                url: None,
                command: vec!["node".to_owned(), script.display().to_string()],
                env,
                state: state_uris,
                events: vec![],
                allow: vec![],
                allow_page: false,
                token: None,
                trusted_reads: vec![],
                pin_sha256: None,
            };
            if self.attach(&entry, rt, true).is_ok() {
                attached.push(name.to_owned());
            }
        }
        attached
    }

    /// Attach configured `[[mcp.server]]` entries from `LayeredConfig`.
    pub fn attach_configured_servers(
        &self,
        entries: &[McpServerEntry],
        rt: &RuntimeHandle,
    ) -> Vec<String> {
        let mut attached = Vec::new();
        for entry in entries {
            if entry.command.is_empty() && entry.url.is_none() {
                continue;
            }
            if self.attach_server(entry, rt).is_ok() {
                attached.push(entry.name.clone());
            }
        }
        attached
    }

    pub fn connected_servers(&self) -> Vec<String> {
        self.conns
            .lock()
            .map(|g| g.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// One receipt-only recovery pass per startup, with no automatic write retry.
    pub async fn reconcile_pending(&self, rt: &RuntimeHandle) -> Result<usize, String> {
        let mut recovered = 0;
        for pending in rt.pending_receipts()? {
            let began = std::time::Instant::now();
            if !pending.can_lookup(rt)? {
                continue;
            }
            let response = self.send(pending.lookup(), 4000).await;
            if pending.record_lookup(rt, response, began.elapsed().as_secs_f64() * 1000.)? {
                recovered += 1;
            }
        }
        Ok(recovered)
    }

    /// Call a namespaced tool asynchronously with a hard timeout so stalled MCP servers never
    /// block live audio or TUI ticks.
    pub async fn call_namespaced_async(
        &self,
        rt: &RuntimeHandle,
        dispatch: isr_runtime::Dispatch,
        timeout_ms: u64,
    ) -> Result<Value, String> {
        let began = std::time::Instant::now();
        let mut result = self.send(&dispatch, timeout_ms).await;
        if dispatch.operation().len() == 64 {
            result = result.and_then(|v| dispatch.validate_receipt(&v).map(|()| v));
            // Only a pinned read on the same server may reconcile an uncertain effect.
            if result.is_err() {
                if let Ok(read) = dispatch.recovery_request(rt) {
                    let time = std::time::Instant::now();
                    let receipt = self.send(&read, timeout_ms).await;
                    rt.record_plugin_result(read, &receipt, time.elapsed().as_secs_f64() * 1000.)?;
                    result = receipt.and_then(|v| dispatch.validate_receipt(&v).map(|()| v));
                }
            }
        }
        rt.record_plugin_result(dispatch, &result, began.elapsed().as_secs_f64() * 1000.)?;
        result
    }
    async fn send(
        &self,
        dispatch: &isr_runtime::Dispatch,
        timeout_ms: u64,
    ) -> Result<Value, String> {
        let namespaced_tool = dispatch.tool().to_owned();
        let args = dispatch.arguments().clone();

        let hub = self.clone();
        let tool_for_err = namespaced_tool.clone();
        let budget = Duration::from_millis(timeout_ms.clamp(250, 4000));
        let deadline = Instant::now() + budget;
        let mut handle = tokio::task::spawn_blocking(move || {
            hub.call_namespaced(&namespaced_tool, args, deadline)
        });
        match tokio::time::timeout_at(deadline.into(), &mut handle).await {
            Ok(Ok(res)) => res,
            Ok(Err(join_err)) => Err(format!(
                "MCP task join error for {tool_for_err}: {join_err}"
            )),
            Err(_) => {
                handle.abort();
                Err(format!(
                    "MCP tool '{tool_for_err}' timed out (outcome_unknown)"
                ))
            }
        }
    }

    /// Call a namespaced tool (`"<server>.<tool>"`) on the corresponding persistent MCP server.
    fn call_namespaced(
        &self,
        namespaced_tool: &str,
        args: Value,
        deadline: Instant,
    ) -> Result<Value, String> {
        let (server_name, raw_tool) = namespaced_tool
            .split_once('.')
            .ok_or_else(|| format!("tool '{namespaced_tool}' is not namespaced as server.tool"))?;
        let conn = {
            let guard = self
                .conns
                .lock()
                .map_err(|_| "MCP hub mutex poisoned".to_owned())?;
            guard
                .get(server_name)
                .cloned()
                .ok_or_else(|| format!("MCP server '{server_name}' is not connected"))?
        };
        let wire = conn
            .wire_names
            .lock()
            .map_err(|_| "MCP mapping lock")?
            .get(raw_tool)
            .cloned()
            .ok_or("tool not offered")?;
        conn.call_tool(&wire, args, deadline)
    }

    /// Poll all subscribed `state` resource URIs from connected MCP servers into `RuntimeHandle`
    /// World State (`known` lane on The Tape).
    pub fn refresh_world_state(&self, rt: &RuntimeHandle) -> usize {
        let conns: Vec<Arc<McpClientConnection>> = self
            .conns
            .lock()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default();
        let mut updated = 0usize;
        for conn in conns {
            for uri in &conn.state_uris {
                if let Ok(val) = conn.read_resource(uri) {
                    let path = uri.replace("://", "/");
                    if rt
                        .put_state(
                            path,
                            val,
                            format!("mcp:{}", conn.name()),
                            AttentionLevel::Info,
                            Some(30_000),
                        )
                        .is_ok()
                    {
                        updated += 1;
                    }
                }
            }
        }
        updated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isr_config::LayeredConfig;
    use isr_core::PersonaConfig;
    use std::path::PathBuf;

    #[test]
    fn state_resource_identity_and_format_are_mandatory() {
        let uri = "fleet://runs/active";
        let mut result =
            json!({"contents":[{"uri":uri,"mimeType":"application/json","text":"[1]"}]});
        assert_eq!(resource_value(uri, &result).expect("state"), json!([1]));
        assert!(resource_value("fleet://other", &result).is_err());
        result["contents"][0]["text"] = json!("bad");
        assert!(resource_value(uri, &result).is_err());
        result["contents"][0]["mimeType"] = json!("text/plain");
        assert_eq!(resource_value(uri, &result).expect("text"), json!("bad"));
        assert!(resource_value(uri, &json!({"contents":[]})).is_err());
    }

    #[cfg(unix)]
    fn stalled_stdio() -> McpClientConnection {
        let script = r#"read -r init || exit 1
printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{}}'
exec sleep 20"#;
        let entry: McpServerEntry = serde_json::from_value(json!({
            "name": "stall",
            "command": ["/bin/sh", "-c", script]
        }))
        .expect("server fixture");
        McpClientConnection::connect(&entry).expect("handshake")
    }

    #[cfg(unix)]
    #[test]
    fn malformed_catalog_never_replaces_a_valid_wire_mapping() {
        let conn = stalled_stdio();
        let valid = json!({"name":"stall.read","inputSchema":{"type":"object"}});
        conn.validate_catalog(json!({"tools":[valid]}), &[])
            .expect("catalog");
        for invalid in [
            json!({}),
            json!({"tools":[{"name":"other"}]}),
            json!({"tools":[valid,{"name":"read","inputSchema":{"type":"object"}}]}),
            json!({"tools":[{"name":"read","inputSchema":{"type":"array"}}]}),
        ] {
            assert!(conn.validate_catalog(invalid, &[]).is_err());
            let names = conn.wire_names.lock().expect("names");
            assert_eq!(names.len(), 1);
            assert_eq!(names["read"], "stall.read");
        }
    }

    #[cfg(unix)]
    #[test]
    fn expired_and_busy_calls_never_enter_the_wire_queue() {
        let conn = stalled_stdio();
        let busy = conn.io.lock().expect("claim transport");
        assert!(conn
            .rpc("tools/call", json!({}))
            .expect_err("busy")
            .contains("busy"));
        drop(busy);
        assert!(conn
            .rpc_until("tools/call", json!({}), Instant::now())
            .expect_err("expired")
            .contains("expired"));
        assert!(!conn.is_circuit_open());
    }

    #[cfg(unix)]
    #[test]
    fn stalled_stdio_reads_and_writes_quarantine_the_session() {
        for size in [1, 2 * 1024 * 1024] {
            let conn = stalled_stdio();
            let payload = json!({"message": "x".repeat(size)});
            let start = Instant::now();
            let error = conn
                .rpc_until("tools/call", payload, start + Duration::from_millis(900))
                .expect_err("must time out");
            assert!(error.contains("outcome_unknown"), "{error}");
            assert!(start.elapsed() < Duration::from_secs(3));
            let start = Instant::now();
            assert!(conn.rpc("tools/call", json!({})).is_err());
            assert!(start.elapsed() < Duration::from_secs(1));
        }
    }
    #[test]
    fn live_rust_to_typescript_mcp_fleet_monitor_roundtrip() {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("repo root")
            .to_path_buf();
        let script = repo_root.join("packages/mcp-fleet-monitor/dist/index.js");
        if !script.is_file() {
            // Skip only if TS workspace has not been compiled yet.
            return;
        }

        let dir = std::env::temp_dir().join(format!("isr-mcp-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = LayeredConfig::default();
        cfg.paths.data_dir = dir.display().to_string();
        let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).expect("start rt");

        let hub = McpClientHub::new();
        let entry = McpServerEntry {
            name: "fleet".into(),
            url: None,
            command: vec!["node".into(), script.display().to_string()],
            env: BTreeMap::from([("ISR_DATA_DIR".into(), dir.display().to_string())]),
            state: vec!["fleet://runs/active".into()],
            events: vec![],
            allow: vec![],
            allow_page: false,
            token: None,
            trusted_reads: vec![],
            pin_sha256: None,
        };

        let tools = hub
            .attach(&entry, &rt, true)
            .expect("attach TS fleet server");
        assert!(tools.iter().any(|t| t.name == "fleet.get_run_status"));

        assert!(hub
            .call_namespaced(
                "fleet.get_run_status",
                json!({"node":"worker"}),
                Instant::now() + RPC_BUDGET
            )
            .is_err());
        std::fs::write(dir.join("fleet-runs.json"), r#"{"worker":{"node":"worker","completed":2,"total":5,"phase":"running","revision":1,"updated_at":"2026-01-01T00:00:00Z","run_id":"sample"}}"#).expect("write fixture");
        let run = hub
            .call_namespaced(
                "fleet.get_run_status",
                json!({ "node": "worker" }),
                Instant::now() + RPC_BUDGET,
            )
            .expect("call get_run_status");
        assert_eq!(run["completed"], 2);
        assert_eq!(run["total"], 5);

        // Refresh world state from MCP resources into The Tape's known lane.
        let count = hub.refresh_world_state(&rt);
        assert_eq!(count, 1);
        let state = rt.get_state_map().expect("state map");
        assert_eq!(state["fleet/runs/active"]["worker"]["completed"], 2);

        drop(hub);
        drop(rt);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
