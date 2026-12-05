//! `isr` CLI: Full-duplex voice assistant TUI pinning `neverhuman/jsr` (ASR) and
//! `neverhuman/xsr` (TTS), with ultra-fast local reasoning and async Teacher dataset curation.

mod bench;
mod bench_e2e;
mod bench_interrupt;
mod doctor;
mod orchestrator;
mod power;
mod tui;

use std::path::PathBuf;
use std::process::ExitCode;

use isr_core::config::{discover_jsr_model_dir, discover_xsr_model_dir, resolve_fast_model_preset};
use isr_core::{
    validate_tts_speed, BargeInMode, FastBackend, IsrConfig, TeacherProvider, DEFAULT_TTS_SPEED,
    MAX_TTS_SPEED, MIN_TTS_SPEED,
};
use isr_teacher::{export_mlx_datasets, DatasetStore};

use crate::tui::theme::ThemeKind;

fn usage() {
    eprintln!(
        "isr — full-duplex pure-Rust voice TUI (pinned JSR ASR + Fast Local LLM + XSR TTS + Async Teacher)\n\n\
         Commands:\n  \
           isr tui            [OPTIONS]   Launch interactive full-duplex voice TUI\n  \
           isr doctor         [OPTIONS]   Check models, audio devices, fast LLM TTFT & teacher config\n  \
           isr bench --wav F  [OPTIONS]   End-to-end WAV -> ASR -> Fast LLM -> XSR TTS benchmark\n  \
           isr bench-e2e      [OPTIONS]   Single-clock M0–M8 E2E S2S benchmark (--corpus DIR | --wav F)\n  \
           isr bench-interrupt --wav F    Deterministic open-speaker NLMS AEC + barge-in benchmark\n  \
           isr export-dataset [--out DIR] Export turns.jsonl -> mlx_lm.lora SFT + DPO JSONL\n  \
           isr verify-pins    [--pins F]  Verify pins.toml against compiled JSR/XSR SHAs & bundles\n\n\
         Common Options:\n  \
           --jsr-model DIR                JSR/Isosyll INT8 bundle directory\n  \
           --xsr-model DIR                XSR INT8 bundle directory\n  \
           --data-dir DIR                 Data/memory/dataset dir (default ~/.local/share/isr)\n  \
           --fast-backend MODE            openai-compat | mock (default openai-compat)\n  \
           --fast-url URL                 Fast LLM OpenAI-compatible base URL (default http://127.0.0.1:8080/v1)\n  \
           --fast-model MODEL             Model ID or preset: 4b | 2b | 1b (default 4b = Qwen3.5-4B-4bit)\n  \
           --enable-thinking              Turn thinking ON for fast path (default: false)\n  \
           --teacher-provider NAME        openai | anthropic | gemini | mock | disabled\n  \
           --teacher-model MODEL          Large reasoning model name for async QA\n  \
           --teacher-url URL              Optional custom base URL for teacher provider\n  \
           --barge-in MODE                auto | headphones | strict | ptt (default auto)\n  \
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
           --theme NAME                   obsidian | ember | phosphor | nord\n  \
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
    if let Some(fb) = get_opt("--fast-backend") {
        cfg.fast_backend = FastBackend::parse(&fb)?;
    }
    if let Some(u) = get_opt("--fast-url") {
        cfg.fast_url = u;
    }
    if let Some(m) = get_opt("--fast-model") {
        cfg.fast_model = resolve_fast_model_preset(&m);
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
            let theme = ThemeKind::parse(&get_opt("--theme").unwrap_or_else(|| "obsidian".into()))?;
            let smoke_render = has_flag("--smoke-render");
            tui::run_tui(cfg, theme, smoke_render)
        }
        "doctor" => doctor::run_doctor(&cfg).await,
        "verify-pins" => {
            let pins_path = PathBuf::from(get_opt("--pins").unwrap_or_else(|| "pins.toml".into()));
            doctor::run_verify_pins(&pins_path, &cfg)
        }
        "export-dataset" => {
            let out_dir = PathBuf::from(get_opt("--out").unwrap_or_else(|| "exports".into()));
            let store = DatasetStore::open(&cfg.data_dir)?;
            let summary = export_mlx_datasets(&store, &out_dir)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).unwrap_or_default()
            );
            Ok(())
        }
        "bench" => {
            let wav = PathBuf::from(get_opt("--wav").ok_or("--wav FILE is required for bench")?);
            let out_wav = get_opt("--out-wav").map(PathBuf::from);
            let export_dir = get_opt("--export-dir").map(PathBuf::from);
            bench::run_bench(cfg, &wav, out_wav.as_deref(), export_dir.as_deref()).await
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
        other => Err(format!("unknown command '{other}' (run `isr --help`)")),
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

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
