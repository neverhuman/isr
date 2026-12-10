//! System diagnostics (`isr doctor`) and pin verification (`isr verify-pins`).

use std::path::Path;

use isr_asr::AsrModelDir;
use isr_audio::capture::list_input_devices;
use isr_core::{
    IsrConfig, PinsManifest, JSR_PIN_REV, JSR_PIN_VERSION, XSR_PIN_REV, XSR_PIN_VERSION,
};
use isr_llm::FastLlmClient;
use xsr_core::manifest::{load_arch, verify_manifest};

pub fn run_verify_pins(pins_path: &Path, cfg: &IsrConfig) -> Result<(), String> {
    let manifest = PinsManifest::load(pins_path)?;
    manifest.verify_compiled_revs()?;
    println!(
        "OK: pins.toml ({}) matches compiled Cargo pins:",
        manifest.schema.version
    );
    println!(
        "  jsr: {} @ {} (model release {})",
        manifest.jsr.repo, JSR_PIN_REV, manifest.jsr.model_release_tag
    );
    println!(
        "  xsr: {} @ {} (model release {})",
        manifest.xsr.repo, XSR_PIN_REV, manifest.xsr.model_release_tag
    );

    if let Some(jdir) = &cfg.jsr_model_dir {
        let md = AsrModelDir::resolve(jdir)?;
        println!("  JSR bundle verified: {}", md.summary());
    } else {
        println!("  JSR bundle: not installed yet (run `./ops/install-models.sh`)");
    }

    if let Some(xdir) = &cfg.xsr_model_dir {
        match verify_manifest(xdir) {
            Ok(m) => println!(
                "  XSR bundle verified: {} ({}, {} files)",
                xdir.display(),
                m.precision,
                m.files.len()
            ),
            Err(e) => println!("  XSR bundle check warning ({}): {e}", xdir.display()),
        }
    } else {
        println!("  XSR bundle: not installed yet (run `./ops/install-models.sh`)");
    }
    Ok(())
}

pub async fn run_doctor(cfg: &IsrConfig) -> Result<(), String> {
    println!("=== ISR Doctor ===");
    println!(
        "Compiled pins: JSR {JSR_PIN_VERSION} ({}) │ XSR {XSR_PIN_VERSION} ({})",
        &JSR_PIN_REV[..10],
        &XSR_PIN_REV[..10]
    );
    println!("Data dir:      {}", cfg.data_dir.display());

    // 1. Models
    match &cfg.jsr_model_dir {
        Some(p) => match AsrModelDir::resolve(p) {
            Ok(md) => println!("[OK]   JSR ASR model: {}", md.summary()),
            Err(e) => println!("[FAIL] JSR ASR model: {e}"),
        },
        None => println!("[MISS] JSR ASR model: run `./ops/install-models.sh`"),
    }

    match &cfg.xsr_model_dir {
        Some(p) => match verify_manifest(p) {
            Ok(m) => {
                let arch_summary = load_arch(p)
                    .map(|a| {
                        format!(
                            "{}, {} Hz, {} speakers",
                            a.schema,
                            a.vocos.effective_sample_rate(),
                            a.acoustic.num_speakers
                        )
                    })
                    .unwrap_or_else(|_| m.schema.clone());
                println!(
                    "[OK]   XSR TTS model: {} ({}, {}, {} files SHA-256 verified)",
                    p.display(),
                    arch_summary,
                    m.precision,
                    m.files.len()
                );
            }
            Err(e) => println!("[WARN] XSR TTS model at {}: {e}", p.display()),
        },
        None => println!("[MISS] XSR TTS model: run `./ops/install-models.sh`"),
    }

    // 2. Audio inputs
    let devs = list_input_devices();
    if devs.is_empty() {
        println!(
            "[WARN] Audio capture: no microphone backend detected (use --wav or keyboard 'i')"
        );
    } else {
        println!("[OK]   Audio capture backends ({}):", devs.len());
        for d in devs {
            println!(
                "         - {}{}",
                d.name,
                if d.is_default { " (default)" } else { "" }
            );
        }
    }

    // 3. Fast LLM probe
    let fast = FastLlmClient::from_config(cfg);
    println!(
        "Probing Fast LLM ({:?}: {} @ {})...",
        cfg.fast_backend, cfg.fast_model, cfg.fast_url
    );
    match fast.probe_latency().await {
        Ok(m) => println!(
            "[OK]   Fast LLM reachable: TTFT={:.1} ms, total={:.1} ms, tokens={}",
            m.ttft_ms, m.total_ms, m.tokens
        ),
        Err(e) => println!("[WARN] Fast LLM unreachable: {e}"),
    }

    // 4. Teacher / privacy config
    println!(
        "[INFO] Async Teacher: {} (model={}, allow_cloud={})",
        cfg.teacher_provider.label(),
        cfg.teacher_model,
        cfg.allow_cloud
    );

    // 5. The Tape (isr.tape/v1)
    let tape_seg = cfg.data_dir.join("tape/tape-000000.jsonl");
    if tape_seg.is_file() {
        let lines = std::fs::read_to_string(&tape_seg)
            .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
            .unwrap_or(0);
        println!(
            "[OK]   The Tape: {} ({lines} events; run `isr tape verify` to check SHA-256 chain)",
            tape_seg.display()
        );
    } else {
        println!("[INFO] The Tape: not initialized yet (created on first `isr tui` or `isrd` run)");
    }

    // 6. TypeScript MCP tool servers & ISR Studio
    let ts_targets = [
        "packages/mcp-fleet-monitor/dist/index.js",
        "packages/mcp-macos-context/dist/index.js",
        "packages/mcp-dev-workspace/dist/index.js",
        "packages/mcp-calendar-reminders/dist/index.js",
        "packages/mcp-web-research/dist/index.js",
        "packages/isr-studio/dist/server.js",
    ];
    let built = ts_targets
        .iter()
        .filter(|p| std::path::Path::new(p).is_file())
        .count();
    if built == ts_targets.len() {
        println!(
            "[OK]   TypeScript MCP servers + ISR Studio: {built}/{} built and ready",
            ts_targets.len()
        );
    } else {
        println!(
            "[WARN] TypeScript MCP servers + ISR Studio: {built}/{} built (run `npm run build`)",
            ts_targets.len()
        );
    }

    // 7. isrd / MCP HTTP daemon health
    let daemon_addr = isr_config::DEFAULT_HTTP_ADDR;
    match tokio::net::TcpStream::connect(daemon_addr).await {
        Ok(_) => println!("[OK]   isrd / MCP HTTP server listening on http://{daemon_addr}/mcp"),
        Err(_) => println!(
            "[INFO] isrd not running on {daemon_addr} (start with `cargo run -p isr-daemon` or `./ops/launch-studio.sh`)"
        ),
    }
    Ok(())
}
