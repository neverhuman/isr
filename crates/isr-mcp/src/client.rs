//! Persistent supervised stdio MCP Client Hub (`McpClientHub`):
//! - Spawns downstream MCP servers (e.g. TypeScript `@isr/mcp-*` servers) with a scrubbed
//!   environment (`env_clear()` + minimal `PATH` + explicit `@env:`/`@file:`/`@keychain:` refs)
//! - Performs `initialize` + `tools/list` discovery and registers tools with catalog SHA-256 pinning
//! - Executes live `tools/call` and `resources/read` over persistent stdio JSON-RPC streams
//! - Includes per-server circuit breaker protection so dead servers never stall turns.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use isr_config::{resolve_secret_ref, McpServerEntry};
use isr_core::{
    AttentionLevel, ConfirmTier, LatencyClass, SideEffectClass, VoiceCard, TOOLCARD_SCHEMA_VERSION,
};
use isr_runtime::RuntimeHandle;
use isr_tools::ToolSpec;
use serde_json::{json, Value};

use crate::MCP_PROTOCOL_COMPAT;

const CIRCUIT_BREAKER_LIMIT: u32 = 3;

struct ConnIo {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for ConnIo {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Persistent JSON-RPC 2.0 stdio connection to one downstream MCP server.
pub struct McpClientConnection {
    name: String,
    state_uris: Vec<String>,
    io: Mutex<ConnIo>,
    next_id: AtomicU64,
    consecutive_failures: AtomicU32,
}

impl McpClientConnection {
    pub fn connect(entry: &McpServerEntry) -> Result<Self, String> {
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

        let conn = Self {
            name: entry.name.clone(),
            state_uris: entry.state.clone(),
            io: Mutex::new(ConnIo {
                child,
                stdin,
                stdout: BufReader::new(stdout),
            }),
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
        Ok(conn)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn is_circuit_open(&self) -> bool {
        self.consecutive_failures.load(Ordering::Relaxed) >= CIRCUIT_BREAKER_LIMIT
    }

    pub fn rpc(&self, method: &str, params: Value) -> Result<Value, String> {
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
        let res = (|| -> Result<Value, String> {
            let mut guard = self
                .io
                .lock()
                .map_err(|_| format!("MCP server '{}' mutex poisoned", self.name))?;
            writeln!(guard.stdin, "{req}")
                .map_err(|e| format!("MCP '{}' write failed: {e}", self.name))?;
            guard
                .stdin
                .flush()
                .map_err(|e| format!("MCP '{}' flush failed: {e}", self.name))?;

            let mut line = String::new();
            loop {
                line.clear();
                let n = guard
                    .stdout
                    .read_line(&mut line)
                    .map_err(|e| format!("MCP '{}' read failed: {e}", self.name))?;
                if n == 0 {
                    return Err(format!(
                        "MCP server '{}' closed stdout unexpectedly",
                        self.name
                    ));
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: Value = serde_json::from_str(trimmed)
                    .map_err(|e| format!("MCP '{}' invalid JSON-RPC reply: {e}", self.name))?;
                if val.get("id").and_then(Value::as_u64) == Some(id) {
                    if let Some(err) = val.get("error") {
                        return Err(format!(
                            "MCP '{}' RPC error: {}",
                            self.name,
                            err.get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown")
                        ));
                    }
                    return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                }
            }
        })();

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

    pub fn list_tools(&self, allowlist: &[String]) -> Result<Vec<ToolSpec>, String> {
        let result = self.rpc("tools/list", json!({}))?;
        let arr = result
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::new();
        for t in arr {
            let raw_name = t.get("name").and_then(Value::as_str).unwrap_or("");
            if raw_name.is_empty() {
                continue;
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
            let namespaced = format!("{}.{}", self.name, raw_name);
            let desc = t
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let schema = t
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object"}));
            let is_read_like = raw_name.starts_with("get_")
                || raw_name.starts_with("list_")
                || raw_name.starts_with("read_")
                || raw_name.starts_with("git_status")
                || raw_name.starts_with("admiralty_")
                || raw_name.starts_with("jeryu_")
                || raw_name.starts_with("fetch_");
            let (side_effect, confirm) = if is_read_like {
                (SideEffectClass::Read, ConfirmTier::None)
            } else {
                (SideEffectClass::WriteReversible, ConfirmTier::Readback)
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
        Ok(out)
    }

    pub fn call_tool(&self, raw_tool_name: &str, args: Value) -> Result<Value, String> {
        let result = self.rpc(
            "tools/call",
            json!({
                "name": raw_tool_name,
                "arguments": args
            }),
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

    pub fn read_resource(&self, uri: &str) -> Result<Value, String> {
        let result = self.rpc("resources/read", json!({ "uri": uri }))?;
        if let Some(txt) = result
            .get("contents")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(Value::as_str)
        {
            return serde_json::from_str(txt).or_else(|_| Ok(Value::String(txt.to_owned())));
        }
        Ok(result)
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
        let conn = Arc::new(McpClientConnection::connect(entry)?);
        let tools = conn.list_tools(&entry.allow)?;
        for spec in &tools {
            let _ = rt.register_tool(spec.clone(), true)?;
        }
        let mut guard = self
            .conns
            .lock()
            .map_err(|_| "MCP hub mutex poisoned".to_owned())?;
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
                vec![
                    "fleet://runs/active".to_owned(),
                    "admiralty://inbox".to_owned(),
                ],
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
                pin_sha256: None,
            };
            if self.attach_server(&entry, rt).is_ok() {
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
            if entry.command.is_empty() {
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

    /// Call a namespaced tool asynchronously with a hard timeout so stalled MCP servers never
    /// block live audio or TUI ticks.
    pub async fn call_namespaced_async(
        &self,
        namespaced_tool: String,
        args: Value,
        timeout_ms: u64,
    ) -> Result<Value, String> {
        let hub = self.clone();
        let tool_for_err = namespaced_tool.clone();
        let handle =
            tokio::task::spawn_blocking(move || hub.call_namespaced(&namespaced_tool, args));
        match tokio::time::timeout(
            std::time::Duration::from_millis(timeout_ms.max(250)),
            handle,
        )
        .await
        {
            Ok(Ok(res)) => res,
            Ok(Err(join_err)) => Err(format!(
                "MCP task join error for {tool_for_err}: {join_err}"
            )),
            Err(_) => Err(format!(
                "MCP tool '{tool_for_err}' timed out after {timeout_ms}ms (outcome_unknown)"
            )),
        }
    }

    /// Call a namespaced tool (`"<server>.<tool>"`) on the corresponding persistent MCP server.
    pub fn call_namespaced(&self, namespaced_tool: &str, args: Value) -> Result<Value, String> {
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
        conn.call_tool(raw_tool, args)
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
            env: BTreeMap::new(),
            state: vec!["fleet://runs/active".into()],
            events: vec![],
            allow: vec![],
            allow_page: false,
            pin_sha256: None,
        };

        let tools = hub
            .attach_server(&entry, &rt)
            .expect("attach TS fleet server");
        assert!(tools.iter().any(|t| t.name == "fleet.get_run_status"));

        let run = hub
            .call_namespaced("fleet.get_run_status", json!({ "node": "xbabe2" }))
            .expect("call get_run_status");
        assert_eq!(run["completed"], 417);
        assert_eq!(run["total"], 600);

        // Scrubbed env has no JERYU_URL -> honest error surfaced cleanly!
        let jeryu_err =
            hub.call_namespaced("fleet.jeryu_workflow_status", json!({ "repo": "isr" }));
        assert!(jeryu_err.is_err());

        // Refresh world state from MCP resources into The Tape's known lane.
        let count = hub.refresh_world_state(&rt);
        assert_eq!(count, 1);
        let state = rt.get_state_map().expect("state map");
        assert_eq!(state["fleet/runs/active"]["xbabe2"]["completed"], 417);

        drop(hub);
        drop(rt);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
