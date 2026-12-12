//! System diagnostics (`isr doctor`) and pin verification (`isr verify-pins`).

use std::path::Path;

use isr_asr::AsrModelDir;
use isr_audio::capture::list_input_devices;
use isr_core::{
    IsrConfig, PinsManifest, JSR_PIN_REV, JSR_PIN_VERSION, XSR_PIN_REV, XSR_PIN_VERSION,
};
use isr_llm::FastLlmClient;
use xsr_core::manifest::{load_arch, verify_manifest, ArchConfig};

/// Extract an explicit `v<major>.<minor>.<patch>` tag from a bundle directory name if present.
pub fn extract_semver_tag(name: &str) -> Option<String> {
    let bytes = name.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] != b'v' {
            continue;
        }
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if !prev_ok {
            continue;
        }
        let rest = &name[i + 1..];
        let mut parts = rest.split(|c: char| !c.is_ascii_digit() && c != '.');
        let Some(ver) = parts.next() else {
            continue;
        };
        let nums: Vec<&str> = ver.split('.').collect();
        if nums.len() == 3
            && nums
                .iter()
                .all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        {
            return Some(format!("v{ver}"));
        }
    }
    None
}

/// Detect the active JSR model version from a resolved bundle directory.
pub fn detect_active_jsr_version(md: &AsrModelDir) -> String {
    if let Some(tag) = md
        .root
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(extract_semver_tag)
    {
        return tag;
    }
    if md.has_v62_live_fit() {
        return "v6.2.0".to_owned();
    }
    if md.root.join("final/content-fit.json").is_file() {
        return "<=v6.1".to_owned();
    }
    "<v6.2".to_owned()
}

/// Optional short vocoder geometry tag for sub-hop v6.2+ Kestrel bundles (e.g. `W1440`, `W960`).
pub fn detect_xsr_vocoder_tag(arch: &ArchConfig) -> Option<String> {
    if arch.vocos.effective_stft_sub_hops() > 1 {
        Some(format!("W{}", arch.vocos.effective_win_samples()))
    } else {
        None
    }
}

/// Detect the active XSR model version from a bundle directory and optional loaded `ArchConfig`.
pub fn detect_active_xsr_version(dir: &Path, arch: Option<&ArchConfig>) -> String {
    if let Some(tag) = dir
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(extract_semver_tag)
    {
        return tag;
    }
    if arch.is_some_and(|a| a.vocos.effective_stft_sub_hops() > 1) {
        return "v6.2.0".to_owned();
    }
    if dir.join("hsi_v6_receipt.json").is_file() {
        let is_v61 = std::fs::read_to_string(dir.join("provenance.json"))
            .map(|raw| raw.contains("wise_a05_int8"))
            .unwrap_or(false);
        return if is_v61 {
            "v6.1.0".to_owned()
        } else {
            "v6.0.0".to_owned()
        };
    }
    XSR_PIN_VERSION.to_owned()
}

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
        let active_ver = detect_active_jsr_version(&md);
        println!("  JSR bundle verified [{}]: {}", active_ver, md.summary());
        if !md.has_v62_live_fit() {
            println!(
                "  JSR bundle warning: missing lm/live-content-fit.json (older than {JSR_PIN_VERSION}; run `./ops/install-models.sh --force`)"
            );
        }
    } else {
        println!("  JSR bundle: not installed yet (run `./ops/install-models.sh`)");
    }

    if let Some(xdir) = &cfg.xsr_model_dir {
        match verify_manifest(xdir) {
            Ok(m) => {
                let arch = load_arch(xdir).ok();
                let active_ver = detect_active_xsr_version(xdir, arch.as_ref());
                let voc_tag = arch
                    .as_ref()
                    .and_then(detect_xsr_vocoder_tag)
                    .map(|t| format!(", {t}"))
                    .unwrap_or_default();
                println!(
                    "  XSR bundle verified [{active_ver}{voc_tag}]: {} ({}, {} files)",
                    xdir.display(),
                    m.precision,
                    m.files.len()
                );
                if !is_current_xsr_bundle(xdir, arch.as_ref()) {
                    println!(
                        "  XSR bundle warning: bundle looks older than {XSR_PIN_VERSION} Kestrel (run `./ops/install-models.sh --force`)"
                    );
                }
            }
            Err(e) => println!("  XSR bundle check warning ({}): {e}", xdir.display()),
        }
    } else {
        println!("  XSR bundle: not installed yet (run `./ops/install-models.sh`)");
    }
    Ok(())
}

fn is_current_xsr_bundle(dir: &Path, arch: Option<&ArchConfig>) -> bool {
    if arch.is_some_and(|a| a.vocos.effective_stft_sub_hops() > 1) {
        return true;
    }
    if !dir.join("hsi_v6_receipt.json").is_file() {
        return false;
    }
    std::fs::read_to_string(dir.join("provenance.json"))
        .map(|raw| raw.contains("wise_a05_int8"))
        .unwrap_or(false)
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
            Ok(md) => {
                let active_ver = detect_active_jsr_version(&md);
                println!("[OK]   JSR ASR model [{active_ver}]: {}", md.summary());
                if !md.has_v62_live_fit() {
                    println!(
                        "[WARN] JSR ASR bundle is missing lm/live-content-fit.json (older than {JSR_PIN_VERSION}; run `./ops/install-models.sh --force`)"
                    );
                }
            }
            Err(e) => println!("[FAIL] JSR ASR model: {e}"),
        },
        None => println!("[MISS] JSR ASR model: run `./ops/install-models.sh`"),
    }

    match &cfg.xsr_model_dir {
        Some(p) => match verify_manifest(p) {
            Ok(m) => {
                let arch = load_arch(p).ok();
                let active_ver = detect_active_xsr_version(p, arch.as_ref());
                let voc_tag = arch
                    .as_ref()
                    .and_then(detect_xsr_vocoder_tag)
                    .map(|t| format!(", {t}"))
                    .unwrap_or_default();
                let arch_summary = arch
                    .as_ref()
                    .map(|a| {
                        format!(
                            "{}, {} Hz, {} speakers{voc_tag}",
                            a.schema,
                            a.vocos.effective_sample_rate(),
                            a.acoustic.num_speakers
                        )
                    })
                    .unwrap_or_else(|| m.schema.clone());
                println!(
                    "[OK]   XSR TTS model [{active_ver}]: {} ({}, {}, {} files SHA-256 verified)",
                    p.display(),
                    arch_summary,
                    m.precision,
                    m.files.len()
                );
                if !is_current_xsr_bundle(p, arch.as_ref()) {
                    println!(
                        "[WARN] XSR TTS bundle looks older than {XSR_PIN_VERSION} Kestrel (run `./ops/install-models.sh --force`)"
                    );
                }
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
