//! `isrd` — Headless ISR Conversation Daemon hosting `isr-runtime` and `isr-mcp`
//! (Streamable HTTP on `127.0.0.1:18910` + `--stdio` bridge mode).

use std::path::PathBuf;
use std::process::ExitCode;

use isr_config::{load_persona, LayeredConfig, DEFAULT_HTTP_ADDR};
use isr_core::PersonaConfig;
use isr_runtime::RuntimeHandle;

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("isrd error: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stdio_mode = args.iter().any(|a| a == "--stdio");
    let config_path = args
        .windows(2)
        .find(|w| w[0] == "--config")
        .map(|w| PathBuf::from(&w[1]));
    let http_override = args
        .windows(2)
        .find(|w| w[0] == "--http")
        .map(|w| w[1].clone());
    let data_dir_override = args
        .windows(2)
        .find(|w| w[0] == "--data-dir")
        .map(|w| w[1].clone());

    let mut cfg = match config_path {
        Some(p) => LayeredConfig::load_file(&p)?,
        None => LayeredConfig::default(),
    };
    if let Some(dir) = data_dir_override {
        cfg.paths.data_dir = dir;
    }
    let persona_path =
        PathBuf::from(&cfg.paths.personas_dir).join(format!("{}.toml", cfg.persona.active));
    let persona = if persona_path.is_file() {
        load_persona(&persona_path)?.0
    } else {
        PersonaConfig::default()
    };

    let rt = RuntimeHandle::start(cfg.clone(), persona)?;
    let hub = isr_mcp::McpClientHub::new();
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut attached = hub.attach_builtin_ts_servers(&cwd, &rt);
    attached.extend(hub.attach_configured_servers(&cfg.mcp.server, &rt));
    if !attached.is_empty() {
        let leaves = hub.refresh_world_state(&rt);
        let recovered = hub.reconcile_pending(&rt).await?;
        eprintln!("[isrd] recovered {recovered} operation receipts");
        eprintln!(
            "[isrd] attached built-in TS MCP servers {:?} ({leaves} ambient state resources loaded)",
            attached
        );
    }
    if stdio_mode {
        eprintln!("[isrd] serving MCP 2026-07-28 over stdio");
        isr_mcp::serve_stdio(rt)
    } else {
        let addr = http_override
            .or(cfg.mcp.serve.http)
            .unwrap_or_else(|| DEFAULT_HTTP_ADDR.to_owned());
        eprintln!("[isrd] listening on http://{addr}/mcp (SSE Tape at /events)");
        isr_mcp::serve_http(rt, &addr).await
    }
}
