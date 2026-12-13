//! `isr` CLI: Full-duplex voice assistant TUI pinning `neverhuman/jsr` (ASR) and
//! `neverhuman/xsr` (TTS), with ultra-fast local reasoning and async Teacher dataset curation.

mod bench;
mod bench_duplex;
mod bench_e2e;
mod bench_interrupt;
mod bench_voice;
mod commands;
mod doctor;
mod feed;
mod interrupt_log;
mod orchestrator;
mod power;
mod speech_study;
mod training;
mod tui;
mod ws_bridge;

use std::path::PathBuf;
use std::process::ExitCode;

use isr_core::config::{
    discover_jsr_model_dir, discover_xsr_model_dir, resolve_fast_model_preset,
    strip_abliterated_suffix,
};
use isr_core::{
    validate_tts_speed, BargeInMode, FastBackend, IsrConfig, TeacherProvider, DEFAULT_TTS_SPEED,
    MAX_TTS_SPEED, MIN_TTS_SPEED,
};
use isr_teacher::DatasetStore;

use crate::tui::theme::ThemeKind;

fn usage() {
    eprintln!(
        "isr — full-duplex pure-Rust voice TUI (pinned JSR ASR + Fast Local LLM + XSR TTS + Async Teacher)\n\n\
         Commands:\n  \
           isr tui            [OPTIONS]   Launch interactive full-duplex voice TUI (with live Tape + MCP)\n  \
           isr do             <TEXT...>   Execute a natural-language command via Tier-0 Reflex & ActionGateway\n  \
           isr theme          <SUBCMD>    list | explain | set <preset|light|dark|auto>\n  \
           isr memory         <SUBCMD>    list | promote <ID> | quarantine <ID>\n  \
           isr persona        <SUBCMD>    list (available persona manifests in personas/)\n  \
           isr doctor         [OPTIONS]   Check models, audio, LLM, Tape integrity, TS MCP servers & isrd\n  \
           isr tape           <SUBCMD>    verify | rebuild-index | migrate-v1 | speech-study | mine-reflexes | redact --turn ID\n  \
           isr commands      <SUBCMD>    list | init | bench | evaluate [--latest-session] [--jsr] [--negatives DIR] [--json] | match PHRASE | ask PHRASE | predict FILE.wav\n  \
           isr training-storage --to DIR [--on-next-start]   Move the training dataset to an external directory\n  \
           isr training-asr [--turn ID]   Transcribe pending retained turns locally with Whisper large-v3\n  \
           isr tape training-export --turn ID --out NEW_DIR    Prepare a local ASR + review bundle\n  \
           isr tape training-review --file FILE                Import an offline proposal\n  \
           isr critic run     [--limit N] Run Critic v2 Stage [0] signals & Critic-Clean Rate (CCR) report\n  \
           isr forge snapshot [--id ID]   Build immutable sealed-split (TRAIN/DEV/CONFIRM) snapshot\n  \
           isr adapter        <SUBCMD>    status | rollback (atomic adapter registry)\n  \
           isr tool           <SUBCMD>    list | probe | catalog <SERVER> | approve <NAME>\n  \
           isr mcp            [--stdio]   Serve MCP 2026-07-28 over stdio or HTTP (127.0.0.1:18910)\n  \
           isr feed status|tail --config FILE   Inspect feed links or tail cursors\n  \
           isr feed check --snapshot FILE [--ask TEXT]   Replay fixtures in isolation\n  \
           isr schema-export  [--check]   Export/verify JSON Schemas & TypeScript contracts\n  \
           isr bench --wav F  [OPTIONS]   End-to-end WAV -> ASR -> Fast LLM -> XSR TTS benchmark\n  \
           isr bench-e2e      [OPTIONS]   Single-clock M0–M8 E2E S2S benchmark (--corpus DIR | --wav F)\n  \
           isr bench-interrupt --wav F    Deterministic open-speaker NLMS AEC + barge-in benchmark\n  \
           isr bench-voice --live         Short audible XSR + Mac echo check, no audio saved\n  \
           isr bench-voice --wav F        Replay an already echo-cancelled capture offline\n  \
           isr bench-voice --license      Show the embedded Silero model notice\n  \
           isr inspect-interrupts [OPTS]  Forensic summary & frame timeline from interrupts.jsonl\n  \
           isr export-dataset [--out DIR] Export legacy turns.jsonl -> mlx_lm.lora SFT + DPO JSONL\n  \
           isr verify-pins    [--pins F]  Verify pins.toml against compiled JSR/XSR SHAs & bundles\n\n\
         Common Options:\n  \
           --jsr-model DIR                JSR/Isosyll INT8 bundle directory\n  \
           --xsr-model DIR                XSR INT8 bundle directory\n  \
           --data-dir DIR                 Data/memory/dataset dir (default ~/.local/share/isr)\n  \
           --fast-backend MODE            openai-compat | ws | mock (default auto from --fast-url)\n  \
           --fast-url URL                 Fast LLM URL: http://.../v1 or ws://.../v1/ws (default http://127.0.0.1:8080/v1)\n  \
           --ws-bridge ADDR               Expose live bidirectional TUI WebSocket pipe (e.g. 127.0.0.1:8765)\n  \
           --fast-model MODEL             Model ID or preset: 35b | 30b | 4b | 2b | 1b (default 4b = Qwen3.5-4B-4bit)\n  \
           --abliterated-model MODEL      Explicit abliterated (unsafe) model ID (default <fast-model>:abliterated)\n  \
           --abliterated                  Start in abliterated (safeties OFF) mode (live toggle: 'a')\n  \
           --fast-max-tokens N            Fast model output budget including thinking (default 160)\n  \
           --retain-training-audio        Keep ASR input clips for local review in the TUI (default off)\n  \
           --enable-thinking              Turn thinking ON for fast path (default: false)\n  \
           --teacher-provider NAME        openai | anthropic | gemini | mock | disabled\n  \
           --teacher-model MODEL          Large reasoning model name for async QA\n  \
           --teacher-url URL              Optional custom base URL for teacher provider\n  \
           --barge-in MODE                ptt|off | auto | headphones | strict (default ptt: Space/Esc interrupts)\n  \
           --apple-voice-processing       macOS default devices, auto uses Silero, strict adds the Jenny classifier\n  \
           --interrupt-log FILE           Append-only forensic interruption JSONL path\n  \
           --no-interrupt-wav             Disable 2 s mic/far/clean WAV dumps on hard interrupts\n  \
           --hangover-ms N                Endpointing silence hangover ms (default 320)\n  \
           --no-sleep-gate                Disable low-power Sentinel-0 ASR sleep gate\n  \
           --sleep-after-ms N             Quiet ms before entering Dormant sleep (default 2000)\n  \
           --wake-word WORD               Optional wake word (e.g. jarvis) + 15s active window\n  \
           --no-chimes                    Disable subtle synthesized tactile chimes\n  \
           --zen                          Start in full-focus JARVIS Zen layout\n  \
           --speaker N                    XSR voice index 0..2337 (default 0)\n  \
           --speed F                      Speaking speed multiplier [{MIN_TTS_SPEED:.2}..{MAX_TTS_SPEED:.2}] (default {DEFAULT_TTS_SPEED:.2} or $ISR_SPEED/$XSR_SPEED)\n  \
           --dur-scale F                  Legacy inverse duration scale (1.0 / speed)\n  \
           --no-trim-leading-silence      Disable click-free 20 ms XSR leading-silence trimming\n  \
           --theme NAME                   obsidian | paper | ember | solar | phosphor | nord | slate-light | oled\n  \
           --mode POLARITY                dark | light | auto (OKLCH contrast solver)\n  \
           --wav FILE                     Replay 16 kHz WAV instead of live microphone\n  \
           --no-audio                     Headless/visual mode (no mic/speaker I/O)\n  \
           --smoke-render                 Render all themes/states to TestBackend and exit"
    );
}

fn parse_common_config(rest: &[String]) -> Result<IsrConfig, String> {
    let get_opt = |flag: &str| -> Option<String> {
        let eq_prefix = format!("{flag}=");
        if let Some(val) = rest
            .iter()
            .find_map(|a| a.strip_prefix(&eq_prefix).map(ToOwned::to_owned))
        {
            return Some(val);
        }
        rest.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let has_flag = |flag: &str| -> bool { rest.iter().any(|a| a == flag) };

    let mut cfg = IsrConfig::default();

    if let Some(p) = get_opt("--jsr-model") {
        cfg.jsr_model_dir = discover_jsr_model_dir(Some(PathBuf::from(p).as_path()));
    }
    if let Some(p) = get_opt("--xsr-model") {
        cfg.xsr_model_dir = discover_xsr_model_dir(Some(PathBuf::from(p).as_path()));
    }
    if let Some(p) = get_opt("--data-dir") {
        cfg.data_dir = PathBuf::from(p);
    }
    if let Some(d) = get_opt("--device") {
        cfg.mic_device = Some(d);
    }
    if let Some(w) = get_opt("--wav") {
        cfg.wav_input = Some(PathBuf::from(w));
    }
    if has_flag("--no-audio") {
        cfg.no_audio = true;
    }
    if let Some(t) = get_opt("--asr-threads") {
        cfg.asr_threads = t.parse().map_err(|e| format!("--asr-threads: {e}"))?;
    }
    if let Some(h) = get_opt("--hangover-ms") {
        cfg.hangover_ms = h.parse().map_err(|e| format!("--hangover-ms: {e}"))?;
    }
    if let Some(b) = get_opt("--barge-in") {
        cfg.barge_in_mode = BargeInMode::parse(&b)?;
    }
    cfg.apple_voice_processing = has_flag("--apple-voice-processing");
    cfg.validate_audio_route()?;
    if cfg.apple_voice_processing {
        cfg.dump_interrupt_wavs = false;
    }
    if let Some(il) = get_opt("--interrupt-log") {
        cfg.interrupt_log_path = Some(PathBuf::from(il));
    }
    if has_flag("--no-interrupt-wav") {
        cfg.dump_interrupt_wavs = false;
    }
    if has_flag("--no-sleep-gate") {
        cfg.sleep_gate_enabled = false;
    }
    if let Some(sa) = get_opt("--sleep-after-ms") {
        cfg.sleep_after_ms = sa.parse().map_err(|e| format!("--sleep-after-ms: {e}"))?;
    }
    if let Some(ww) = get_opt("--wake-word") {
        let clean = ww.trim().to_owned();
        cfg.wake_word = if clean.is_empty() { None } else { Some(clean) };
    }
    if has_flag("--no-chimes") || cfg.no_audio {
        cfg.chimes_enabled = false;
    }
    if has_flag("--zen") {
        cfg.zen_mode = true;
    }
    if let Some(s) = get_opt("--speaker") {
        cfg.speaker_id = s.parse().map_err(|e| format!("--speaker: {e}"))?;
    }
    let speed_opt = get_opt("--speed");
    let dur_opt = get_opt("--dur-scale");
    if speed_opt.is_some() && dur_opt.is_some() {
        return Err("pass either --speed or --dur-scale, not both".into());
    }
    if let Some(sp) = speed_opt {
        let parsed: f32 = sp.parse().map_err(|e| format!("--speed: {e}"))?;
        cfg.tts_speed = validate_tts_speed(parsed).map_err(|e| format!("--speed: {e}"))?;
    } else if let Some(d) = dur_opt {
        let dur_scale: f32 = d.parse().map_err(|e| format!("--dur-scale: {e}"))?;
        if !dur_scale.is_finite() || dur_scale <= 0.0 {
            return Err(format!(
                "--dur-scale must be finite and > 0, got {dur_scale}"
            ));
        }
        cfg.tts_speed =
            validate_tts_speed(1.0 / dur_scale).map_err(|e| format!("--dur-scale: {e}"))?;
    }
    if let Some(cs) = get_opt("--chunk-schedule") {
        cfg.chunk_schedule = cs;
    }
    if has_flag("--no-trim-leading-silence") {
        cfg.trim_leading_silence = false;
    }
    let explicit_backend = get_opt("--fast-backend");
    if let Some(u) = get_opt("--fast-url") {
        if explicit_backend.is_none() {
            if u.starts_with("ws://") || u.starts_with("wss://") {
                cfg.fast_backend = FastBackend::WebSocket;
            } else if u.starts_with("http://") || u.starts_with("https://") {
                cfg.fast_backend = FastBackend::OpenAiCompat;
            }
        }
        cfg.fast_url = u;
    }
    if let Some(fb) = explicit_backend {
        cfg.fast_backend = FastBackend::parse(&fb)?;
    }
    if let Some(wb) = get_opt("--ws-bridge") {
        let clean = wb.trim().to_owned();
        cfg.ws_bridge = if clean.is_empty() { None } else { Some(clean) };
    }
    if let Some(m) = get_opt("--fast-model") {
        let resolved = resolve_fast_model_preset(&m);
        let (base, wants_ablit) = strip_abliterated_suffix(&resolved);
        cfg.fast_model = base.to_owned();
        if wants_ablit {
            cfg.abliterated = true;
        }
    }
    if let Some(am) = get_opt("--abliterated-model") {
        cfg.fast_model_abliterated = Some(resolve_fast_model_preset(&am));
    }
    if has_flag("--abliterated") {
        cfg.abliterated = true;
    }
    cfg.retain_training_audio = has_flag("--retain-training-audio");
    if rest.last().is_some_and(|s| s == "--fast-max-tokens") {
        return Err("--fast-max-tokens requires a positive integer".into());
    }
    if let Some(limit) = get_opt("--fast-max-tokens") {
        cfg.fast_max_tokens = limit
            .parse::<std::num::NonZeroU32>()
            .map_err(|e| format!("--fast-max-tokens: {e}"))?
            .get();
    }
    if has_flag("--enable-thinking") {
        cfg.enable_thinking = true;
    }
    if let Some(tp) = get_opt("--teacher-provider") {
        cfg.teacher_provider = TeacherProvider::parse(&tp)?;
    }
    if let Some(tm) = get_opt("--teacher-model") {
        cfg.teacher_model = tm;
    }
    if let Some(tu) = get_opt("--teacher-url") {
        cfg.teacher_url = Some(tu);
    }
    Ok(cfg)
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

// Validate selectors strictly. A mistyped --turn must never trigger a full decode.
fn training_args<'a>(args: &'a [String], selector: &str) -> Result<Option<&'a str>, String> {
    let mut selected = None;
    let mut data_dir = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let (name, value) = match arg.split_once('=') {
            Some((name, value)) => (name, value),
            None => (
                arg.as_str(),
                args.next()
                    .ok_or_else(|| format!("Missing value for {arg}"))?
                    .as_str(),
            ),
        };
        let dest = if name == "--data-dir" {
            &mut data_dir
        } else if name == selector {
            &mut selected
        } else {
            return Err(format!("Unknown training option {name}"));
        };
        if value.trim().is_empty() || value.starts_with("--") || dest.replace(value).is_some() {
            return Err(format!("Expected one value for {name}"));
        }
    }
    Ok(selected)
}

fn relocate_training(root: &std::path::Path, dest: &std::path::Path) -> Result<(), String> {
    let moved = training::storage::move_dataset(root, dest)?;
    println!(
        "Verified training dataset at {} · {moved} clips moved",
        dest.display()
    );
    Ok(())
}

fn apply_storage_request(root: &std::path::Path) -> Result<(), String> {
    let request = root.join(".training-move");
    let dest = match std::fs::read_to_string(&request) {
        Ok(dest) => dest,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("Read training storage request: {e}")),
    };
    relocate_training(root, std::path::Path::new(dest.trim()))?;
    std::fs::remove_file(request).map_err(|e| e.to_string())
}

async fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        usage();
        return Ok(());
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let get_opt = |flag: &str| -> Option<String> {
        rest.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let has_flag = |flag: &str| -> bool { rest.iter().any(|a| a == flag) };

    if has_flag("-h") || has_flag("--help") {
        usage();
        return Ok(());
    }

    let cfg = parse_common_config(rest)?;

    match cmd {
        "tui" => {
            let theme = match get_opt("--theme") {
                Some(name) => ThemeKind::parse(&name)?,
                None => ThemeKind::Obsidian,
            };
            let mode_override = match get_opt("--mode") {
                Some(m) => Some(isr_theme::Polarity::parse(&m)?),
                None => None,
            };
            let smoke_render = has_flag("--smoke-render");
            if !smoke_render {
                apply_storage_request(&cfg.data_dir)?;
            }
            tui::run_tui(cfg, theme, mode_override, smoke_render)
        }
        "feed" => feed::run(rest).await,
        "do" => run_do_cmd(rest, &cfg.data_dir),
        "theme" => run_theme_cmd(rest, &cfg.data_dir),
        "memory" => run_memory_cmd(rest, &cfg.data_dir),
        "answer" => run_answer_cmd(rest, &cfg.data_dir),
        "persona" => run_persona_cmd(rest),
        "doctor" => doctor::run_doctor(&cfg).await,
        "verify-pins" => {
            let pins_path = PathBuf::from(get_opt("--pins").unwrap_or_else(|| "pins.toml".into()));
            doctor::run_verify_pins(&pins_path, &cfg)
        }
        "schema-export" => run_schema_export(has_flag("--check")),
        "commands" => commands::run(rest),
        "training-storage" => {
            let args: Vec<_> = rest
                .iter()
                .filter(|v| *v != "--on-next-start")
                .cloned()
                .collect();
            let dest = training_args(&args, "--to")?.ok_or("Missing --to DIR")?;
            let path = std::path::Path::new(dest);
            if !path.is_absolute()
                || dest.trim() != dest
                || !path.parent().is_some_and(|p| p.is_dir())
            {
                return Err(
                    "Use an absolute target with an existing parent on the mounted drive".into(),
                );
            }
            if has_flag("--on-next-start") {
                use std::io::Write;
                let mut f =
                    tempfile::NamedTempFile::new_in(&cfg.data_dir).map_err(|e| e.to_string())?;
                writeln!(f, "{dest}").map_err(|e| e.to_string())?;
                f.persist_noclobber(cfg.data_dir.join(".training-move"))
                    .map_err(|e| e.to_string())?;
                println!("Training dataset will move to {dest} on next TUI start");
                Ok(())
            } else {
                relocate_training(&cfg.data_dir, path)
            }
        }
        "training-asr" => {
            let turn = training_args(rest, "--turn")?;
            let summary = training::offline::run(&cfg.data_dir, turn)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
            );
            if summary.failed > 0 {
                return Err("Some recordings could not be decoded".into());
            }
            Ok(())
        }
        "tape" => run_tape_cmd(rest, &cfg.data_dir),
        "critic" => run_critic_cmd(rest, &cfg.data_dir),
        "forge" => run_forge_cmd(rest, &cfg.data_dir),
        "adapter" => run_adapter_cmd(rest, &cfg.data_dir),
        "tool" => run_tool_cmd(rest, &cfg.data_dir),
        "mcp" => run_mcp_cmd(rest, &cfg.data_dir).await,
        "export-dataset" => {
            let out_dir = PathBuf::from(get_opt("--out").unwrap_or_else(|| "exports".into()));
            let store = DatasetStore::open(&cfg.data_dir)?;
            let summary = training::export_dataset(
                &isr_tape::TapeStore::open(&cfg.data_dir)?,
                &store,
                &out_dir,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&summary)
                    .map_err(|e| format!("cannot encode JSON report: {e}"))?
            );
            Ok(())
        }
        "bench" => {
            let wav = PathBuf::from(get_opt("--wav").ok_or("--wav FILE is required for bench")?);
            let out_wav = get_opt("--out-wav").map(PathBuf::from);
            let export_dir = get_opt("--export-dir").map(PathBuf::from);
            bench::run_bench(cfg, &wav, out_wav.as_deref(), export_dir.as_deref()).await
        }
        "bench-voice" if has_flag("--license") => {
            println!("{}", isr_audio::second_speaker::SILERO_LICENSE);
            Ok(())
        }
        "bench-voice" => bench_voice::run(&cfg, has_flag("--live")),
        "bench-duplex" => {
            let report = bench_duplex::run_bench_duplex()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
            if !report.passed {
                return Err("duplex benchmark gate failed".into());
            }
            Ok(())
        }
        "bench-e2e" => {
            let mut wav_files = Vec::new();
            if let Some(dir) = get_opt("--corpus") {
                let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
                    .map_err(|e| format!("read --corpus '{dir}': {e}"))?
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|p| {
                        p.extension()
                            .and_then(|s| s.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
                    })
                    .collect();
                entries.sort();
                wav_files.extend(entries);
            }
            if let Some(w) = get_opt("--wav") {
                wav_files.push(PathBuf::from(w));
            }
            let repeats = get_opt("--repeats")
                .map(|s| s.parse::<usize>().map_err(|e| format!("--repeats: {e}")))
                .transpose()?
                .unwrap_or(1);
            let paced = !rest.iter().any(|a| a == "--unpaced");
            let audible_dbfs = get_opt("--audible-dbfs")
                .map(|s| s.parse::<f32>().map_err(|e| format!("--audible-dbfs: {e}")))
                .transpose()?
                .unwrap_or(-40.0);
            let opts = bench_e2e::BenchE2eOptions {
                wav_files,
                repeats,
                paced,
                audible_dbfs,
                out_jsonl: get_opt("--out-jsonl").map(PathBuf::from),
                out_md: get_opt("--out-md").map(PathBuf::from),
            };
            bench_e2e::run_bench_e2e(cfg, opts).await
        }
        "bench-interrupt" => {
            let wav = PathBuf::from(
                get_opt("--wav").ok_or("--wav FILE is required for bench-interrupt")?,
            );
            bench_interrupt::run_bench_interrupt(cfg, &wav)
        }
        "inspect-interrupts" => {
            let log_path = match (get_opt("--log"), cfg.interrupt_log_path) {
                (Some(path), _) => PathBuf::from(path),
                (None, Some(configured)) => configured,
                (None, None) => cfg.data_dir.join("logs/interrupts.jsonl"),
            };
            let last_n = get_opt("--last")
                .map(|s| s.parse::<usize>().map_err(|e| format!("--last: {e}")))
                .transpose()?
                .unwrap_or(20);
            interrupt_log::run_inspect_interrupts(interrupt_log::InspectInterruptsOptions {
                log_path,
                session_id: get_opt("--session"),
                last_n,
                show_frames: has_flag("--frames"),
                hard_only: has_flag("--hard-only"),
                json_out: has_flag("--json"),
            })
        }
        other => Err(format!("unknown command '{other}' (run `isr --help`)")),
    }
}

fn run_schema_export(check_only: bool) -> Result<(), String> {
    let schemas_dir = PathBuf::from("contracts/schemas");
    let ts_path = PathBuf::from("packages/isr-contracts/src/generated/index.ts");

    if !check_only {
        std::fs::create_dir_all(&schemas_dir).map_err(|e| format!("create schemas dir: {e}"))?;
        if let Some(parent) = ts_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create ts generated dir: {e}"))?;
        }
    }

    for (file_name, schema_val) in isr_core::canonical_json_schemas() {
        let path = schemas_dir.join(file_name);
        let expected = format!(
            "{}\n",
            serde_json::to_string_pretty(&schema_val).map_err(|e| e.to_string())?
        );
        if check_only {
            let actual = std::fs::read_to_string(&path)
                .map_err(|e| format!("schema drift: missing {}: {e}", path.display()))?;
            if actual != expected {
                return Err(format!(
                    "schema drift detected in {} (re-run `cargo run -p isr-cli -- schema-export`)",
                    path.display()
                ));
            }
        } else {
            std::fs::write(&path, expected)
                .map_err(|e| format!("write {}: {e}", path.display()))?;
        }
    }

    let expected_ts = isr_core::canonical_typescript_contracts();
    if check_only {
        let actual_ts = std::fs::read_to_string(&ts_path)
            .map_err(|e| format!("TS contract drift: missing {}: {e}", ts_path.display()))?;
        if actual_ts != expected_ts {
            return Err(format!(
                "TypeScript contract drift detected in {} (re-run `cargo run -p isr-cli -- schema-export`)",
                ts_path.display()
            ));
        }
        println!("OK: JSON Schemas and TypeScript contracts match isr-core with zero drift");
    } else {
        std::fs::write(&ts_path, expected_ts)
            .map_err(|e| format!("write {}: {e}", ts_path.display()))?;
        println!(
            "Exported JSON Schemas -> {} and TS contracts -> {}",
            schemas_dir.display(),
            ts_path.display()
        );
    }
    Ok(())
}

fn run_tape_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let sub = rest.first().map(String::as_str).unwrap_or("verify");
    let store = isr_tape::TapeStore::open(data_dir)?;
    match sub {
        "verify" => {
            let v = store.verify_chain()?;
            println!(
                "OK: Tape verified ({} events, head_seq={}, head_sha256={})",
                v.total_events, v.head_seq, v.head_sha256
            );
            Ok(())
        }
        "rebuild-index" => {
            let n = store.rebuild_index()?;
            println!("OK: Rebuilt index.sqlite with {n} events");
            Ok(())
        }
        "training-export" | "training-review" => {
            let arg = |key:&str| rest.windows(2).find(|w| w[0] == key).map(|w|w[1].as_str()).ok_or_else(||format!("Missing {key}"));
            let dataset=DatasetStore::open(data_dir)?;
            store.verify_chain()?;
            if sub=="training-export" {
                training::export(&store,&dataset,arg("--turn")?,std::path::Path::new(arg("--out")?))?;
                println!("Saved local clip.wav, record.json and review.json");
            } else {
                training::import(&store,&dataset,std::path::Path::new(arg("--file")?))?;
                println!("Offline proposal saved for review in Training");
            }
            Ok(())
        }
        "speech-study" => { println!("{}",speech_study::evaluate(&store)?); Ok(()) },
        "mine-reflexes" => {
            let head = store.verify_chain()?;
            if !head.valid || head.total_events > 100_000 {
                return Err("Mining requires a verified local partition of at most 100000 events".into());
            }
            let rows = store.query_events(&isr_tape::TapeQuery {limit: head.total_events + 1, ..Default::default()})?;
            if rows.len() != head.total_events || rows.last().is_some_and(|e| e.entry_sha256 != head.head_sha256) {
                return Err("Tape changed or index incomplete".into());
            }
            let mut allowed = std::collections::BTreeMap::new();
            for id in rows.iter().filter_map(|e| e.turn_id.as_ref()) {
                if let std::collections::btree_map::Entry::Vacant(entry) = allowed.entry(id.clone()) {
                    entry.insert(!store.is_tombstoned(id)?);
                }
            }
            let rows = rows.into_iter().filter(|e| e.turn_id.as_ref().is_none_or(|id| allowed[id])).collect::<Vec<_>>();
            let proposals = isr_critic::mine_reflexes(&rows);
            if store.head_seq()? != head.head_seq { return Err("Tape changed during mining".into()); }
            println!("{}", serde_json::to_string(&proposals).map_err(|e| e.to_string())?);
            Ok(())
        }
        "migrate-v1" => {
            let legacy = data_dir.join("dataset/turns.jsonl");
            let n = store.migrate_legacy_v1(&legacy)?;
            println!("OK: Imported {n} legacy turns from {}", legacy.display());
            Ok(())
        }
        "redact" => {
            let turn_id = rest
                .windows(2)
                .find(|w| w[0] == "--turn")
                .map(|w| w[1].as_str())
                .ok_or("usage: isr tape redact --turn <TURN_ID>")?;
            let deleted = store.redact_turn(turn_id, "cli_redact")?;
            println!("OK: Tombstoned turn {turn_id} and deleted {deleted} payload blobs");
            Ok(())
        }
        other => Err(format!(
            "unknown `isr tape` subcommand '{other}' (expected verify|rebuild-index|migrate-v1|speech-study|mine-reflexes|training-export|training-review|redact)"
        )),
    }
}

fn run_forge_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let sub = rest.first().map(String::as_str).unwrap_or("snapshot");
    match sub {
        "snapshot" => {
            let id = rest
                .windows(2)
                .find(|w| w[0] == "--id")
                .map(|w| w[1].clone())
                .unwrap_or_else(|| format!("snap-{}", chrono::Utc::now().format("%Y%m%d-%H%M%S")));
            let out = rest
                .windows(2)
                .find(|w| w[0] == "--out")
                .map(|w| PathBuf::from(&w[1]))
                .unwrap_or_else(|| data_dir.join("datasets").join(&id));
            let store = isr_tape::TapeStore::open(data_dir)?;
            let manifest = isr_forge::build_snapshot(&store, &id, &out)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        other => Err(format!(
            "unknown `isr forge` subcommand '{other}' (expected snapshot)"
        )),
    }
}

async fn run_mcp_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let mut cfg = isr_config::LayeredConfig::default();
    cfg.paths.data_dir = data_dir.display().to_string();
    let rt = isr_runtime::RuntimeHandle::start(cfg, isr_core::PersonaConfig::default())?;
    let hub = isr_mcp::McpClientHub::new();
    if let Ok(cwd) = std::env::current_dir() {
        let attached = hub.attach_builtin_ts_servers(&cwd, &rt);
        if !attached.is_empty() {
            let _ = hub.refresh_world_state(&rt);
        }
    }
    if rest.iter().any(|a| a == "--stdio") {
        isr_mcp::serve_stdio(rt)
    } else {
        let addr = rest
            .windows(2)
            .find(|w| w[0] == "--http")
            .map(|w| w[1].as_str())
            .unwrap_or(isr_config::DEFAULT_HTTP_ADDR);
        eprintln!("[isr mcp] listening on http://{addr}/mcp (SSE Tape at /events)");
        isr_mcp::serve_http(rt, addr).await
    }
}

fn run_critic_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let sub = rest.first().map(String::as_str).unwrap_or("run");
    if sub != "run" {
        return Err(format!(
            "unknown `isr critic` subcommand '{sub}' (expected run)"
        ));
    }
    let limit = rest
        .windows(2)
        .find(|w| w[0] == "--limit")
        .and_then(|w| w[1].parse::<usize>().ok())
        .unwrap_or(100);
    let store = isr_tape::TapeStore::open(data_dir)?;
    let turns = store.recent_turns(limit)?;
    let persona = isr_core::PersonaConfig::default();
    let rubric = isr_critic::RubricConfig::load(std::path::Path::new("rubrics/default.toml"))
        .unwrap_or_default();

    let mut evaluated = 0usize;
    let mut clean_count = 0usize;
    let mut signal_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    let mut recent_openers: Vec<String> = Vec::new();

    for (idx, tv) in turns.iter().enumerate() {
        if tv.outcome == Some(isr_core::TurnOutcome::Private) || store.is_tombstoned(&tv.turn_id)? {
            continue;
        }
        let next_user = match idx.checked_sub(1).map(|i| &turns[i]) {
            Some(next)
                if next.conversation_id == tv.conversation_id
                    && next.outcome != Some(isr_core::TurnOutcome::Private)
                    && !store.is_tombstoned(&next.turn_id)? =>
            {
                Some(next.asr_live_raw.as_str())
            }
            _ => None,
        };
        let evidence = store.query_events(&isr_tape::TapeQuery {
            turn_id: Some(tv.turn_id.clone()),
            limit: 10_000,
            ..Default::default()
        })?;
        let (signals, metrics) = isr_critic::detect_signals_with_events(
            tv,
            next_user,
            &persona,
            &recent_openers,
            &evidence,
        );
        let (reward, verified) = isr_critic::compute_loop_reward(&signals, tv);
        let opener = isr_critic::opening_trigram(&tv.spoken_text);
        if !opener.is_empty() {
            recent_openers.push(opener);
        }
        let has_defect = signals
            .iter()
            .any(|s| s != "positive_ack" && s != "asr_doubt");
        if !has_defect {
            clean_count += 1;
        }
        for s in &signals {
            *signal_counts.entry(s.clone()).or_insert(0) += 1;
        }
        let dossier =
            serde_json::to_vec(&serde_json::json!({"turn_id":tv.turn_id,"auto_metrics":metrics}))
                .map_err(|e| e.to_string())?;
        let dossier_sha = store.put_blob(&dossier)?;
        let _ = store.append(
            tv.session_id.clone(),
            tv.conversation_id.clone(),
            Some(tv.turn_id.clone()),
            0,
            "critic-run",
            "isr-critic",
            isr_core::TapePayload::CriticSignals {
                turn_id: tv.turn_id.clone(),
                signals: signals.clone(),
                dossier_sha256: dossier_sha,
            },
        )?;
        let _ = store.append(
            tv.session_id.clone(),
            tv.conversation_id.clone(),
            Some(tv.turn_id.clone()),
            0,
            "critic-run",
            "isr-critic",
            isr_core::TapePayload::LoopOutcome {
                turn_id: tv.turn_id.clone(),
                reward,
                signals,
                verified,
            },
        )?;
        evaluated += 1;
    }

    let ccr = if evaluated == 0 {
        100.0
    } else {
        (clean_count as f64 * 100.0) / evaluated as f64
    };
    println!(
        "Critic v2 Summary (rubric={}@{}): evaluated={evaluated}, clean={clean_count}, CCR={ccr:.1}%",
        rubric.id, rubric.version
    );
    for (sig, count) in signal_counts {
        println!("  signal {sig}: {count}");
    }
    Ok(())
}

fn run_adapter_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let sub = rest.first().map(String::as_str).unwrap_or("status");
    let reg = isr_forge::AdapterRegistry::open(&data_dir.join("adapters"))?;
    match sub {
        "status" | "list" => {
            let active = reg.active()?;
            println!(
                "Active adapter: {}",
                active.as_deref().unwrap_or("<none (base model)>")
            );
            Ok(())
        }
        "rollback" => {
            let prev = reg.rollback()?;
            println!("OK: Rolled back active adapter -> {prev}");
            Ok(())
        }
        other => Err(format!(
            "unknown `isr adapter` subcommand '{other}' (expected status|list|rollback)"
        )),
    }
}

fn run_tool_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let sub = rest.first().map(String::as_str).unwrap_or("list");
    match sub {
        "list" => {
            let reg = isr_tools::ToolRegistry::with_builtins();
            println!(
                "Built-in tools (catalog_sha256={}):",
                &reg.catalog_sha256()[..12]
            );
            for spec in reg.list() {
                println!(
                    "  - {:24} [{:?} | {:?}] {}",
                    spec.name, spec.card.side_effect, spec.card.confirm, spec.description
                );
            }
            Ok(())
        }
        "catalog" => {
            let name = rest
                .get(1)
                .ok_or("usage: isr tool catalog SERVER --config FILE")?;
            let file = rest
                .windows(2)
                .find(|w| w[0] == "--config")
                .map(|w| w[1].as_str())
                .unwrap_or("isr.toml");
            let cfg = isr_config::LayeredConfig::load_file(std::path::Path::new(file))?;
            let entry = cfg
                .mcp
                .server
                .iter()
                .find(|s| s.name == *name)
                .ok_or("unknown MCP server")?;
            let report = isr_mcp::McpClientConnection::connect(entry)?.inspect_catalog()?;
            println!("{report}");
            Ok(())
        }
        "probe" => {
            let mut cfg = isr_config::LayeredConfig::default();
            cfg.paths.data_dir = data_dir.display().to_string();
            let rt = isr_runtime::RuntimeHandle::start(cfg, isr_core::PersonaConfig::default())?;
            let hub = isr_mcp::McpClientHub::new();
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let attached = hub.attach_builtin_ts_servers(&cwd, &rt);
            let state_count = hub.refresh_world_state(&rt);
            println!(
                "Probed built-in TypeScript MCP servers: {:?} ({state_count} ambient state resources)",
                attached
            );
            for spec in rt.list_tools()? {
                println!("  - {:32} ({})", spec.name, spec.server);
            }
            Ok(())
        }
        "approve" => {
            let name = rest.get(1).ok_or("usage: isr tool approve <TOOL_NAME>")?;
            let mut cfg = isr_config::LayeredConfig::default();
            cfg.paths.data_dir = data_dir.display().to_string();
            let rt = isr_runtime::RuntimeHandle::start(cfg, isr_core::PersonaConfig::default())?;
            let hash = rt.approve_tool(name)?;
            println!("OK: Approved tool '{name}' (pin sha256={})", &hash[..16]);
            Ok(())
        }
        other => Err(format!(
            "unknown `isr tool` subcommand '{other}' (expected list|probe|catalog|approve)"
        )),
    }
}

fn run_do_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let mut parts = Vec::new();
    let mut skip_next = false;
    for arg in rest {
        if skip_next {
            skip_next = false;
            continue;
        }
        if arg == "--data-dir" || arg == "--config" {
            skip_next = true;
            continue;
        }
        if arg.starts_with("--") {
            continue;
        }
        parts.push(arg.as_str());
    }
    let utterance = parts.join(" ").trim().to_owned();
    if utterance.is_empty() {
        return Err("usage: isr do \"<natural language command>\"".to_owned());
    }
    if !isr_runtime::is_session_query(&utterance) && isr_tools::match_reflex(&utterance).is_none() {
        if let Some(entry) = commands::lookup(&utterance)? {
            println!("{}", commands::answer(&entry, false)?);
            return Ok(());
        }
    }
    let mut cfg = isr_config::LayeredConfig::default();
    cfg.paths.data_dir = data_dir.display().to_string();
    let rt = isr_runtime::RuntimeHandle::start(cfg, isr_core::PersonaConfig::default())?;
    let (sid, cid, gen) = rt.current_ids()?;
    let id = uuid::Uuid::new_v4().to_string();
    let heard = rt.tape().append(
        sid,
        cid,
        Some(id.clone()),
        gen,
        "input",
        "isr-cli",
        isr_core::TapePayload::InputTyped {
            text: utterance.clone(),
        },
    )?;
    match rt.try_reflex(&utterance, "cli_do", Some(heard.seq), Some(&id))? {
        Some(rec) => {
            println!("{}", rec.spoken_summary);
            if let Some(tok) = rec.undo_token {
                println!("  undo_token: {tok} (state_rev={})", rec.state_rev);
            }
            Ok(())
        }
        None => Err(format!(
            "no Tier-0 reflex matched '{utterance}' (try 'light mode', 'make it warmer', 'undo that', 'what is 17 * 24', 'brief me')"
        )),
    }
}

fn run_theme_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let sub = rest.first().map(String::as_str).unwrap_or("list");
    match sub {
        "list" => {
            println!("ISR v1.0 OKLCH Theme Presets (WCAG 2.2 AA/AAA contrast-solved):");
            for p in isr_theme::all_presets() {
                println!("  - {:12} [{:?}] {}", p.id, p.default_polarity, p.summary);
            }
            Ok(())
        }
        "explain" => {
            let mut cfg = isr_config::LayeredConfig::default();
            cfg.paths.data_dir = data_dir.display().to_string();
            let rt = isr_runtime::RuntimeHandle::start(cfg, isr_core::PersonaConfig::default())?;
            let solved = rt.solved_theme()?;
            println!("{}", solved.spoken_explanation());
            println!(
                "  fg/panel={:.2}:1  dim/panel={:.2}:1  accent/panel={:.2}:1  floors_passed={}",
                solved.report.fg_on_panel_contrast,
                solved.report.dim_on_panel_contrast,
                solved.report.accent_on_panel_contrast,
                solved.report.all_floors_passed
            );
            Ok(())
        }
        "set" => {
            let target = rest
                .get(1)
                .ok_or("usage: isr theme set <preset|light|dark|auto>")?;
            let mut cfg = isr_config::LayeredConfig::default();
            cfg.paths.data_dir = data_dir.display().to_string();
            let rt = isr_runtime::RuntimeHandle::start(cfg, isr_core::PersonaConfig::default())?;
            let (tool, args) = if matches!(target.as_str(), "light" | "dark" | "auto") {
                ("ui.mode", serde_json::json!({ "mode": target }))
            } else {
                ("ui.theme.preset", serde_json::json!({ "preset": target }))
            };
            let rec = rt.execute_action(tool, args, "cli_theme", Some(1), true, None)?;
            println!("{}", rec.spoken_summary);
            Ok(())
        }
        other => Err(format!(
            "unknown `isr theme` subcommand '{other}' (expected list|explain|set)"
        )),
    }
}

fn run_memory_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let sub = rest.first().map(String::as_str).unwrap_or("list");
    let mut cfg = isr_config::LayeredConfig::default();
    cfg.paths.data_dir = data_dir.display().to_string();
    let rt = isr_runtime::RuntimeHandle::start(cfg, isr_core::PersonaConfig::default())?;
    match sub {
        "list" => {
            let entries = rt.list_memories()?;
            if entries.is_empty() {
                println!("No memory entries recorded on The Tape.");
            } else {
                for m in entries {
                    println!("  - {} [{:?} | {:?}] {}", m.id, m.kind, m.state, m.text);
                }
            }
            Ok(())
        }
        "promote" => {
            let id = rest.get(1).ok_or("usage: isr memory promote <ID>")?;
            rt.promote_memory(id, "cli_owner")?;
            println!("OK: Promoted memory {id}");
            Ok(())
        }
        "quarantine" => {
            let id = rest.get(1).ok_or("usage: isr memory quarantine <ID>")?;
            rt.quarantine_memory(id, "cli_owner")?;
            println!("OK: Quarantined memory {id}");
            Ok(())
        }
        "reindex" => {
            let count = rt.tape().rebuild_index()?;
            let fts5 = rt.tape().has_fts5()?;
            println!("OK: Rebuilt Tape secondary indexes ({count} events, fts5={fts5})");
            Ok(())
        }
        other => Err(format!(
            "unknown `isr memory` subcommand '{other}' (expected list|promote|quarantine|reindex)"
        )),
    }
}

fn run_answer_cmd(rest: &[String], data_dir: &std::path::Path) -> Result<(), String> {
    let sub = rest.first().map(String::as_str).unwrap_or("list");
    let reflex_dir = data_dir.join("reflexes.d");
    let ledger_path = data_dir.join("answers").join("review-state.json");
    let mut catalog = isr_tools::cards::Catalog::load(&reflex_dir)?;
    let mut ledger = isr_tools::cards::ReviewLedger::load(&ledger_path)?;
    match sub {
        "list" | "review" => {
            for rec in catalog.review_summary() {
                let stored = ledger.records.get(&rec.id);
                let rate = stored
                    .map(isr_tools::cards::ReviewRecord::canary_audit_rate)
                    .unwrap_or(0.05);
                println!(
                    "  - {} [{}] shadow={} distinct={} canary_rate={:.0}%",
                    rec.id,
                    rec.status,
                    rec.shadow_comparisons,
                    rec.distinct_values,
                    rate * 100.0
                );
            }
            Ok(())
        }
        "approve" => {
            let id = rest.get(1).ok_or("usage: isr answer approve <ID>")?;
            catalog.approve_mined(id)?;
            let entry = ledger.records.entry(id.to_owned()).or_insert_with(|| {
                isr_tools::cards::ReviewRecord {
                    id: id.to_owned(),
                    ..Default::default()
                }
            });
            entry.status = "active".into();
            entry.approved_by_owner = true;
            ledger.save_atomic(&ledger_path)?;
            println!("OK: Approved answer program {id}");
            Ok(())
        }
        "demote" => {
            let id = rest.get(1).ok_or("usage: isr answer demote <ID>")?;
            catalog.demote_program(id)?;
            let entry = ledger.records.entry(id.to_owned()).or_insert_with(|| {
                isr_tools::cards::ReviewRecord {
                    id: id.to_owned(),
                    ..Default::default()
                }
            });
            entry.status = "quarantined".into();
            entry.approved_by_owner = false;
            ledger.save_atomic(&ledger_path)?;
            println!("OK: Demoted answer program {id}");
            Ok(())
        }
        other => Err(format!(
            "unknown `isr answer` subcommand '{other}' (expected list|review|approve|demote)"
        )),
    }
}

fn run_persona_cmd(rest: &[String]) -> Result<(), String> {
    let sub = rest.first().map(String::as_str).unwrap_or("list");
    if sub != "list" {
        return Err(format!(
            "unknown `isr persona` subcommand '{sub}' (expected list)"
        ));
    }
    let dir = PathBuf::from("personas");
    if !dir.is_dir() {
        println!("Default persona: Jarvis (personas/ directory not found in cwd)");
        return Ok(());
    }
    println!("Available personas:");
    for entry in std::fs::read_dir(&dir)
        .map_err(|e| e.to_string())?
        .flatten()
    {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("toml") {
            if let Ok(raw) = std::fs::read_to_string(&p) {
                if let Ok(cfg) = toml::from_str::<isr_core::PersonaConfig>(&raw) {
                    println!(
                        "  - {:12} ({:.1}s target, voice #{}, {:.2}x) {}",
                        cfg.name,
                        cfg.brevity.target_seconds,
                        cfg.voice.speaker,
                        cfg.voice.speed,
                        cfg.register
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn training_selector_never_broadens_an_invalid_request() {
        for bad in [
            "--turn",
            "--turn=",
            "--turn --data-dir /tmp",
            "--trun 14",
            "--turn 14 --turn 15",
            "--data-dir",
        ] {
            let args: Vec<_> = bad.split_whitespace().map(str::to_owned).collect();
            assert!(training_args(&args, "--turn").is_err());
        }
        assert_eq!(
            training_args(&["--turn=14".into()], "--turn").unwrap(),
            Some("14")
        );
    }

    #[test]
    fn audio_retention_and_reasoning_budget_are_explicit() {
        let cfg = parse_common_config(&[]).unwrap();
        assert!(!cfg.retain_training_audio);
        assert!(!cfg.enable_thinking);
        assert_eq!(cfg.fast_max_tokens, 160);
        for bad in [
            "--fast-max-tokens",
            "--fast-max-tokens=0",
            "--fast-max-tokens=-4",
        ] {
            assert!(parse_common_config(&[bad.into()]).is_err());
        }
        let cfg = parse_common_config(&[
            "--fast-max-tokens".into(),
            "8192".into(),
            "--retain-training-audio".into(),
        ])
        .unwrap();
        assert!(cfg.retain_training_audio);
        assert_eq!(cfg.fast_max_tokens, 8192);
    }

    #[test]
    fn apple_path_is_explicit_and_rejects_conflicting_devices() {
        let base = parse_common_config(&[]).expect("default");
        assert!(!base.apple_voice_processing);
        assert_eq!(base.barge_in_mode, BargeInMode::PushToTalk);
        for opt in ["--no-audio", "--wav=mic.wav", "--device=external"] {
            assert!(parse_common_config(&["--apple-voice-processing".into(), opt.into()]).is_err());
        }
        let result = parse_common_config(&[
            "--apple-voice-processing".into(),
            "--barge-in=strict".into(),
        ]);
        if cfg!(target_os = "macos") {
            let cfg = result.expect("Apple voice processing");
            assert!(cfg.apple_voice_processing && !cfg.dump_interrupt_wavs);
            assert_eq!(cfg.barge_in_mode, BargeInMode::Strict);
        } else {
            assert!(result.is_err());
        }
    }

    #[test]
    fn parse_speed_and_legacy_dur_scale_flags() {
        let cfg = parse_common_config(&[]).expect("default config");
        assert!(
            (cfg.tts_speed - DEFAULT_TTS_SPEED).abs() < 1e-6,
            "default speed should be 1.50"
        );

        let args = vec!["--speed".into(), "1.25".into()];
        let cfg = parse_common_config(&args).expect("--speed 1.25");
        assert!((cfg.tts_speed - 1.25).abs() < 1e-6);

        let args_eq = vec!["--speed=1.75".into()];
        let cfg = parse_common_config(&args_eq).expect("--speed=1.75");
        assert!((cfg.tts_speed - 1.75).abs() < 1e-6);

        let legacy = vec!["--dur-scale".into(), "0.8".into()];
        let cfg = parse_common_config(&legacy).expect("--dur-scale 0.8");
        assert!((cfg.tts_speed - 1.25).abs() < 1e-5);

        let both = vec![
            "--speed".into(),
            "1.5".into(),
            "--dur-scale".into(),
            "0.8".into(),
        ];
        assert!(parse_common_config(&both).is_err());

        let oob = vec!["--speed".into(), "2.5".into()];
        assert!(parse_common_config(&oob).is_err());
    }
}
