//! System diagnostics (`isr doctor`) and pin verification (`isr verify-pins`).

use std::path::Path;

use isr_asr::AsrModelDir;
use isr_audio::capture::list_input_devices;
use isr_core::{IsrConfig, PinsManifest, JSR_PIN_REV, XSR_PIN_REV};
use isr_llm::FastLlmClient;
use xsr_core::manifest::verify_manifest;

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
        "Compiled pins: JSR={} XSR={}",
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
            Ok(m) => println!(
                "[OK]   XSR TTS model: {} ({}, {} files SHA-256 verified)",
                p.display(),
                m.precision,
                m.files.len()
            ),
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

    // 4. Teacher config
    println!(
        "[INFO] Async Teacher: {} (model={})",
        cfg.teacher_provider.label(),
        cfg.teacher_model
    );
    Ok(())
}
