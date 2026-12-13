//! Unified configuration, model-bundle auto-discovery, and pin verification metadata.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const JSR_PIN_VERSION: &str = "v6.2.0";
pub const JSR_PIN_REV: &str = "00b38c7586f7009557d901fd15795210adf111b7";
pub const XSR_PIN_VERSION: &str = "v6.1.0";
pub const XSR_PIN_REV: &str = "f2357ba03bb166d762d008482ac500272eb86f9f";

pub const DEFAULT_FAST_MODEL_35B: &str = "mlx-community/Qwen3.5-35B-A3B-4bit";
pub const DEFAULT_FAST_MODEL_30B: &str = "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit";
pub const DEFAULT_FAST_MODEL_4B: &str = "mlx-community/Qwen3.5-4B-4bit";
pub const DEFAULT_FAST_MODEL_2B: &str = "mlx-community/Qwen3.5-2B-4bit";
pub const DEFAULT_FAST_MODEL_1B: &str = "mlx-community/LFM2.5-1.2B-Instruct-4bit";
pub const ABLITERATED_MODEL_SUFFIX: &str = ":abliterated";

/// Default intuitive XSR TTS speaking speed multiplier (`1.50` = 50% faster).
pub const DEFAULT_TTS_SPEED: f32 = 1.50;
/// Minimum allowed speaking speed multiplier (`0.50` = half speed).
pub const MIN_TTS_SPEED: f32 = 0.50;
/// Maximum allowed speaking speed multiplier (`2.00` = double speed).
pub const MAX_TTS_SPEED: f32 = 2.00;
/// Step increment for live TUI speed adjustment (`0.05x`).
pub const TTS_SPEED_STEP: f32 = 0.05;

/// Validate an intuitive TTS speed multiplier against `[MIN_TTS_SPEED, MAX_TTS_SPEED]`.
pub fn validate_tts_speed(speed: f32) -> Result<f32, String> {
    if !speed.is_finite() || !(MIN_TTS_SPEED..=MAX_TTS_SPEED).contains(&speed) {
        return Err(format!(
            "speed must be within [{MIN_TTS_SPEED:.2}, {MAX_TTS_SPEED:.2}], got {speed}"
        ));
    }
    Ok(speed)
}

/// Step TTS speed cleanly to the nearest `0.05x` increment (zero float drift) within `[0.50, 2.00]`.
#[inline]
pub fn step_tts_speed(current: f32, delta: f32) -> f32 {
    let base = if current.is_finite() {
        current
    } else {
        DEFAULT_TTS_SPEED
    };
    let stepped = ((base + delta) * 20.0).round() / 20.0;
    stepped.clamp(MIN_TTS_SPEED, MAX_TTS_SPEED)
}

/// Read default TTS speed from `$ISR_SPEED` or `$XSR_SPEED`, falling back to `DEFAULT_TTS_SPEED`.
pub fn default_tts_speed_from_env() -> f32 {
    for var in ["ISR_SPEED", "XSR_SPEED"] {
        if let Ok(raw) = std::env::var(var) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                if let Ok(v) = trimmed.parse::<f32>() {
                    if let Ok(valid) = validate_tts_speed(v) {
                        return valid;
                    }
                }
            }
        }
    }
    DEFAULT_TTS_SPEED
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BargeInMode {
    /// Echo-aware 2-stage barge-in for open speakers + mic.
    Auto,
    /// Zero echo floor for headphones (fastest, most sensitive barge-in).
    Headphones,
    /// Higher threshold + non-echo ASR confirmation for loud speaker setups.
    Strict,
    /// Manual push-to-interrupt (`Space` / `Esc`) only.
    PushToTalk,
}

impl BargeInMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "headphones" | "hp" => Ok(Self::Headphones),
            "strict" => Ok(Self::Strict),
            "ptt" | "push-to-talk" | "push_to_talk" | "off" | "disabled" | "manual" => {
                Ok(Self::PushToTalk)
            }
            other => Err(format!(
                "unknown --barge-in '{other}' (expected ptt|off|auto|headphones|strict)"
            )),
        }
    }

    pub fn cycle(self) -> Self {
        match self {
            Self::Auto => Self::Headphones,
            Self::Headphones => Self::Strict,
            Self::Strict => Self::PushToTalk,
            Self::PushToTalk => Self::Auto,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "AUTO-AEC",
            Self::Headphones => "HEADPHONES",
            Self::Strict => "STRICT-AEC",
            Self::PushToTalk => "PUSH-TO-TALK",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FastBackend {
    /// OpenAI-compatible SSE server (`mlx_lm.server`, `llama-server`, `vllm`, `ollama`).
    OpenAiCompat,
    /// Native low-latency WebSocket streaming server (`ws://.../v1/ws` on Mac MLX or xbabe0-xbabe4).
    WebSocket,
    /// Deterministic streaming local mock for CI, benchmarks, and offline smoke tests.
    Mock,
}

impl FastBackend {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "openai" | "openai-compat" | "mlx" | "llama" | "vllm" | "local" | "http" | "sse" => {
                Ok(Self::OpenAiCompat)
            }
            "ws" | "wss" | "websocket" | "ws-pipe" => Ok(Self::WebSocket),
            "mock" => Ok(Self::Mock),
            other => Err(format!(
                "unknown --fast-backend '{other}' (expected openai-compat|ws|mlx|llama|mock)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeacherProvider {
    OpenAiCompat,
    Anthropic,
    Gemini,
    Mock,
    Disabled,
}

impl TeacherProvider {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "openai" | "openai-compat" | "openrouter" => Ok(Self::OpenAiCompat),
            "anthropic" | "claude" => Ok(Self::Anthropic),
            "gemini" | "google" => Ok(Self::Gemini),
            "mock" => Ok(Self::Mock),
            "disabled" | "none" | "off" => Ok(Self::Disabled),
            other => Err(format!(
                "unknown --teacher-provider '{other}' (expected openai|anthropic|gemini|mock|disabled)"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenAiCompat => "OpenAI-Compat",
            Self::Anthropic => "Anthropic",
            Self::Gemini => "Gemini",
            Self::Mock => "Mock",
            Self::Disabled => "Disabled",
        }
    }
}

/// Strip any `:abliterated` suffix from a model ID, returning `(base, was_abliterated)`.
pub fn strip_abliterated_suffix(model: &str) -> (&str, bool) {
    if let Some(base) = model.strip_suffix(ABLITERATED_MODEL_SUFFIX) {
        (base, true)
    } else {
        (model, false)
    }
}

/// Derive the default abliterated virtual model ID for a base model (`<model>:abliterated`).
pub fn default_abliterated_model_for(base: &str) -> String {
    let (clean, _) = strip_abliterated_suffix(base);
    format!("{clean}{ABLITERATED_MODEL_SUFFIX}")
}

/// Resolve shorthand presets (`4b`, `2b`, `1b`, and optional `:abliterated` / `-abliterated` suffix)
/// to full MLX model IDs.
pub fn resolve_fast_model_preset(spec: &str) -> String {
    let trimmed = spec.trim();
    let (base, ablit) = if let Some(b) = trimmed.strip_suffix(ABLITERATED_MODEL_SUFFIX) {
        (b, true)
    } else if let Some(b) = trimmed.strip_suffix("-abliterated") {
        (b, true)
    } else {
        (trimmed, false)
    };
    let resolved = match base.to_ascii_lowercase().as_str() {
        "35b" | "35b-a3b" | "qwen3.5-35b" | "qwen35b" | "30b+" => DEFAULT_FAST_MODEL_35B.to_owned(),
        "30b" | "30b-a3b" | "qwen3-30b" | "qwen30b" => DEFAULT_FAST_MODEL_30B.to_owned(),
        "4b" | "qwen3.5-4b" | "qwen4b" => DEFAULT_FAST_MODEL_4B.to_owned(),
        "2b" | "qwen3.5-2b" | "qwen2b" => DEFAULT_FAST_MODEL_2B.to_owned(),
        "1b" | "1.2b" | "lfm2.5" | "lfm" => DEFAULT_FAST_MODEL_1B.to_owned(),
        _ => base.to_owned(),
    };
    if ablit {
        format!("{resolved}{ABLITERATED_MODEL_SUFFIX}")
    } else {
        resolved
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsrConfig {
    pub jsr_model_dir: Option<PathBuf>,
    pub xsr_model_dir: Option<PathBuf>,
    pub data_dir: PathBuf,
    pub mic_device: Option<String>,
    pub wav_input: Option<PathBuf>,
    pub no_audio: bool,

    // Conversational ASR, Low-Power Sleep & Barge-in
    pub asr_threads: usize,
    pub hangover_ms: u32,
    pub barge_in_mode: BargeInMode,
    /// Use a duplex macOS VoiceProcessingIO unit for the default audio route.
    #[serde(default)]
    pub apple_voice_processing: bool,
    /// Keep the exact PCM passed to ASR in the local Tape for accepted voice turns.
    #[serde(default)]
    pub retain_training_audio: bool,
    pub soft_duck_ms: u32,
    pub hard_interrupt_ms: u32,
    pub sleep_gate_enabled: bool,
    pub sleep_after_ms: u32,
    pub wake_word: Option<String>,
    pub wake_window_s: u32,
    pub chimes_enabled: bool,
    pub zen_mode: bool,
    /// Optional custom path for forensic interruption JSONL log (default: `<data_dir>/logs/interrupts.jsonl`).
    pub interrupt_log_path: Option<PathBuf>,
    /// Dump synchronized 2 s `mic`/`far`/`clean` WAV snapshots on hard interrupts (default: true).
    pub dump_interrupt_wavs: bool,

    // XSR TTS
    pub speaker_id: usize,
    /// Intuitive speaking speed multiplier in `[0.50, 2.00]` (`1.50` = 50% faster).
    pub tts_speed: f32,
    pub chunk_schedule: String,
    /// Trim XSR synthesized leading silence down to a 20 ms click-free pre-pad (default: true).
    pub trim_leading_silence: bool,

    // Fast reasoning LLM
    pub fast_backend: FastBackend,
    pub fast_url: String,
    /// Optional local bind address (e.g. `127.0.0.1:8765`) for the TUI WebSocket pipe server.
    pub ws_bridge: Option<String>,
    pub fast_model: String,
    /// Optional explicit abliterated model ID (defaults to `<fast_model>:abliterated` on toggle server).
    pub fast_model_abliterated: Option<String>,
    /// Whether the abliterated (safeties-off) variant is currently active.
    pub abliterated: bool,
    pub fast_api_key: Option<String>,
    pub enable_thinking: bool,
    pub fast_max_tokens: u32,
    pub fast_temperature: f32,

    // Async Teacher LLM
    pub teacher_provider: TeacherProvider,
    pub teacher_url: Option<String>,
    pub teacher_model: String,
    pub teacher_api_key: Option<String>,
    /// Explicit opt-in required before any conversation text may leave the local machine (D7).
    pub allow_cloud: bool,
    pub auto_memory_update: bool,
}

impl Default for IsrConfig {
    fn default() -> Self {
        let data_dir = default_data_dir();
        let allow_cloud = default_allow_cloud_from_env();
        let (teacher_provider, teacher_model, teacher_api_key) = auto_detect_teacher(allow_cloud);
        Self {
            jsr_model_dir: discover_jsr_model_dir(None),
            xsr_model_dir: discover_xsr_model_dir(None),
            data_dir,
            mic_device: None,
            wav_input: None,
            no_audio: false,
            asr_threads: 1,
            hangover_ms: 320,
            barge_in_mode: BargeInMode::PushToTalk,
            apple_voice_processing: false,
            retain_training_audio: false,
            soft_duck_ms: 60,
            hard_interrupt_ms: 120,
            sleep_gate_enabled: true,
            sleep_after_ms: 2_000,
            wake_word: None,
            wake_window_s: 15,
            chimes_enabled: true,
            zen_mode: false,
            interrupt_log_path: std::env::var("ISR_INTERRUPT_LOG").ok().map(PathBuf::from),
            dump_interrupt_wavs: true,
            speaker_id: 0,
            tts_speed: default_tts_speed_from_env(),
            chunk_schedule: "4,8,16".to_owned(),
            trim_leading_silence: true,
            fast_backend: {
                let url = std::env::var("ISR_FAST_URL")
                    .unwrap_or_else(|_| "http://127.0.0.1:8080/v1".to_owned());
                if url.starts_with("ws://") || url.starts_with("wss://") {
                    FastBackend::WebSocket
                } else {
                    FastBackend::OpenAiCompat
                }
            },
            fast_url: std::env::var("ISR_FAST_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8080/v1".to_owned()),
            ws_bridge: std::env::var("ISR_WS_BRIDGE")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
            fast_model: {
                let resolved = std::env::var("ISR_FAST_MODEL")
                    .map(|s| resolve_fast_model_preset(&s))
                    .unwrap_or_else(|_| DEFAULT_FAST_MODEL_4B.to_owned());
                strip_abliterated_suffix(&resolved).0.to_owned()
            },
            fast_model_abliterated: std::env::var("ISR_ABLITERATED_MODEL")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(|s| resolve_fast_model_preset(&s)),
            abliterated: default_abliterated_from_env(),
            fast_api_key: std::env::var("ISR_FAST_API_KEY").ok(),
            enable_thinking: false,
            fast_max_tokens: 160,
            fast_temperature: 0.6,
            teacher_provider,
            teacher_url: std::env::var("ISR_TEACHER_URL").ok(),
            teacher_model,
            teacher_api_key,
            allow_cloud,
            auto_memory_update: false,
        }
    }
}

impl IsrConfig {
    /// A duplex voice unit always opens both default devices. Reject
    /// conflicting requests before initializing either side of the graph.
    pub fn validate_audio_route(&self) -> Result<(), String> {
        if self.apple_voice_processing {
            if self.no_audio || self.wav_input.is_some() || self.mic_device.is_some() {
                return Err("--apple-voice-processing needs live default devices and conflicts with --device, --wav and --no-audio".into());
            }
            if !cfg!(target_os = "macos") {
                return Err("--apple-voice-processing requires macOS".into());
            }
        }
        Ok(())
    }

    /// Inverse internal duration scale (`1.0 / tts_speed`) for legacy diagnostics.
    #[inline]
    pub fn dur_scale(&self) -> f32 {
        1.0 / self.tts_speed.clamp(MIN_TTS_SPEED, MAX_TTS_SPEED)
    }

    /// Standard (safety-enabled) fast model identifier.
    pub fn standard_fast_model(&self) -> String {
        strip_abliterated_suffix(&self.fast_model).0.to_owned()
    }

    /// Abliterated (safety-removed) fast model identifier.
    pub fn abliterated_fast_model(&self) -> String {
        self.fast_model_abliterated
            .clone()
            .unwrap_or_else(|| default_abliterated_model_for(&self.fast_model))
    }

    /// Currently active fast model identifier based on `self.abliterated`.
    pub fn active_fast_model(&self) -> String {
        if self.abliterated {
            self.abliterated_fast_model()
        } else {
            self.standard_fast_model()
        }
    }
}

fn default_abliterated_from_env() -> bool {
    if let Ok(raw) = std::env::var("ISR_ABLITERATED") {
        let low = raw.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "1" | "true" | "yes" | "on") {
            return true;
        }
        if matches!(low.as_str(), "0" | "false" | "no" | "off") {
            return false;
        }
    }
    if let Ok(model_env) = std::env::var("ISR_FAST_MODEL") {
        let resolved = resolve_fast_model_preset(&model_env);
        return strip_abliterated_suffix(&resolved).1;
    }
    false
}

fn default_allow_cloud_from_env() -> bool {
    std::env::var("ISR_ALLOW_CLOUD")
        .ok()
        .map(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Local-by-default teacher detection (D7): never auto-enables cloud egress merely because an
/// API-key env var exists unless `allow_cloud` is explicitly opted in.
fn auto_detect_teacher(allow_cloud: bool) -> (TeacherProvider, String, Option<String>) {
    if !allow_cloud {
        return (
            TeacherProvider::Disabled,
            std::env::var("ISR_TEACHER_MODEL").unwrap_or_else(|_| "none".to_owned()),
            None,
        );
    }
    if let Ok(key) = std::env::var("ANTHROPIC_API_KEY") {
        if !key.trim().is_empty() {
            return (
                TeacherProvider::Anthropic,
                std::env::var("ISR_TEACHER_MODEL")
                    .unwrap_or_else(|_| "claude-sonnet-4-5".to_owned()),
                Some(key),
            );
        }
    }
    if let Ok(key) = std::env::var("GEMINI_API_KEY") {
        if !key.trim().is_empty() {
            return (
                TeacherProvider::Gemini,
                std::env::var("ISR_TEACHER_MODEL").unwrap_or_else(|_| "gemini-2.5-pro".to_owned()),
                Some(key),
            );
        }
    }
    if let Ok(key) = std::env::var("OPENAI_API_KEY") {
        if !key.trim().is_empty() {
            return (
                TeacherProvider::OpenAiCompat,
                std::env::var("ISR_TEACHER_MODEL").unwrap_or_else(|_| "gpt-5".to_owned()),
                Some(key),
            );
        }
    }
    if let Ok(key) = std::env::var("OPENROUTER_API_KEY") {
        if !key.trim().is_empty() {
            return (
                TeacherProvider::OpenAiCompat,
                std::env::var("ISR_TEACHER_MODEL")
                    .unwrap_or_else(|_| "anthropic/claude-sonnet-4-5".to_owned()),
                Some(key),
            );
        }
    }
    (
        TeacherProvider::Disabled,
        std::env::var("ISR_TEACHER_MODEL").unwrap_or_else(|_| "none".to_owned()),
        None,
    )
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn default_data_dir() -> PathBuf {
    if let Ok(v) = std::env::var("ISR_DATA_DIR") {
        if !v.trim().is_empty() {
            return PathBuf::from(v);
        }
    }
    home_dir().join(".local/share/isr")
}

pub fn discover_jsr_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let mut candidates = Vec::new();
    if let Ok(v) = std::env::var("ISOSYLL_MODEL") {
        if !v.trim().is_empty() {
            candidates.push(PathBuf::from(v));
        }
    }
    let home = home_dir();
    candidates.push(home.join(".local/share/isosyll/model"));
    // Check installed dev checkout under ~/jsr/models if present.
    let jsr_models = home.join("jsr/models");
    if let Ok(entries) = std::fs::read_dir(&jsr_models) {
        for e in entries.flatten() {
            let p = e.path();
            if p.join("int8/arch.json").is_file() {
                candidates.push(p.join("int8"));
            } else if p.join("arch.json").is_file() {
                candidates.push(p);
            }
        }
    }
    candidates
        .into_iter()
        .find(|c| c.join("arch.json").is_file())
}

pub fn discover_xsr_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let mut candidates = Vec::new();
    if let Ok(v) = std::env::var("XSR_MODEL") {
        if !v.trim().is_empty() {
            candidates.push(PathBuf::from(v));
        }
    }
    let home = home_dir();
    candidates.push(home.join(".local/share/xsr/model"));
    // Check installed dev checkout under ~/xsr/models if present (prefer highest versioned bundle).
    let xsr_models = home.join("xsr/models");
    if let Ok(entries) = std::fs::read_dir(&xsr_models) {
        let mut dev_dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.join("MANIFEST.json").is_file() || p.join("arch.json").is_file())
            .collect();
        dev_dirs.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
        candidates.extend(dev_dirs);
    }
    candidates
        .into_iter()
        .find(|c| c.join("MANIFEST.json").is_file() || c.join("arch.json").is_file())
}

/// Parsed `pins.toml` manifest.
#[derive(Debug, Clone, Deserialize)]
pub struct PinsManifest {
    pub schema: PinsSchema,
    pub jsr: RepoPin,
    pub xsr: RepoPin,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PinsSchema {
    pub version: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RepoPin {
    pub repo: String,
    pub git_rev: String,
    pub model_release_tag: String,
    pub default_model_dir: String,
}

impl PinsManifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        toml::from_str(&raw).map_err(|e| format!("invalid {}: {e}", path.display()))
    }

    pub fn verify_compiled_revs(&self) -> Result<(), String> {
        if self.jsr.git_rev != JSR_PIN_REV {
            return Err(format!(
                "pins.toml jsr.git_rev ({}) != compiled JSR_PIN_REV ({JSR_PIN_REV})",
                self.jsr.git_rev
            ));
        }
        if self.jsr.model_release_tag != JSR_PIN_VERSION {
            return Err(format!(
                "pins.toml jsr.model_release_tag ({}) != compiled JSR_PIN_VERSION ({JSR_PIN_VERSION})",
                self.jsr.model_release_tag
            ));
        }
        if self.xsr.git_rev != XSR_PIN_REV {
            return Err(format!(
                "pins.toml xsr.git_rev ({}) != compiled XSR_PIN_REV ({XSR_PIN_REV})",
                self.xsr.git_rev
            ));
        }
        if self.xsr.model_release_tag != XSR_PIN_VERSION {
            return Err(format!(
                "pins.toml xsr.model_release_tag ({}) != compiled XSR_PIN_VERSION ({XSR_PIN_VERSION})",
                self.xsr.model_release_tag
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_resolution_works() {
        assert_eq!(resolve_fast_model_preset("35b"), DEFAULT_FAST_MODEL_35B);
        assert_eq!(resolve_fast_model_preset("30b"), DEFAULT_FAST_MODEL_30B);
        assert_eq!(
            resolve_fast_model_preset("35b:abliterated"),
            format!("{DEFAULT_FAST_MODEL_35B}{ABLITERATED_MODEL_SUFFIX}")
        );
        assert_eq!(
            resolve_fast_model_preset("30b-abliterated"),
            format!("{DEFAULT_FAST_MODEL_30B}{ABLITERATED_MODEL_SUFFIX}")
        );
        assert_eq!(resolve_fast_model_preset("4b"), DEFAULT_FAST_MODEL_4B);
        assert_eq!(resolve_fast_model_preset("2b"), DEFAULT_FAST_MODEL_2B);
        assert_eq!(resolve_fast_model_preset("1.2b"), DEFAULT_FAST_MODEL_1B);
        assert_eq!(
            resolve_fast_model_preset("4b:abliterated"),
            format!("{DEFAULT_FAST_MODEL_4B}{ABLITERATED_MODEL_SUFFIX}")
        );
        assert_eq!(
            resolve_fast_model_preset("4b-abliterated"),
            format!("{DEFAULT_FAST_MODEL_4B}{ABLITERATED_MODEL_SUFFIX}")
        );
        assert_eq!(
            resolve_fast_model_preset("custom/my-lora"),
            "custom/my-lora"
        );
    }

    #[test]
    fn abliterated_model_toggle_resolution() {
        let mut cfg = IsrConfig {
            fast_model: DEFAULT_FAST_MODEL_4B.to_owned(),
            fast_model_abliterated: None,
            abliterated: false,
            ..Default::default()
        };
        assert_eq!(cfg.active_fast_model(), DEFAULT_FAST_MODEL_4B);
        cfg.abliterated = true;
        assert_eq!(
            cfg.active_fast_model(),
            format!("{DEFAULT_FAST_MODEL_4B}{ABLITERATED_MODEL_SUFFIX}")
        );
        cfg.fast_model_abliterated = Some("custom/qwen-ablit".to_owned());
        assert_eq!(cfg.active_fast_model(), "custom/qwen-ablit");
        cfg.abliterated = false;
        assert_eq!(cfg.active_fast_model(), DEFAULT_FAST_MODEL_4B);
    }

    #[test]
    fn barge_in_mode_cycles_completely() {
        let mut m = BargeInMode::Auto;
        m = m.cycle();
        assert_eq!(m, BargeInMode::Headphones);
        m = m.cycle();
        assert_eq!(m, BargeInMode::Strict);
        m = m.cycle();
        assert_eq!(m, BargeInMode::PushToTalk);
        m = m.cycle();
        assert_eq!(m, BargeInMode::Auto);
    }

    #[test]
    fn tts_speed_defaults_steps_and_clamps_cleanly() {
        assert!((DEFAULT_TTS_SPEED - 1.50).abs() < 1e-6);
        assert!((step_tts_speed(1.50, 0.05) - 1.55).abs() < 1e-6);
        assert!((step_tts_speed(1.50, -0.05) - 1.45).abs() < 1e-6);
        assert!((step_tts_speed(2.00, 0.05) - MAX_TTS_SPEED).abs() < 1e-6);
        assert!((step_tts_speed(0.50, -0.05) - MIN_TTS_SPEED).abs() < 1e-6);

        // Repeated 0.05 steps stay drift-free across full range.
        let mut s = 1.50;
        for _ in 0..10 {
            s = step_tts_speed(s, -TTS_SPEED_STEP);
        }
        assert!((s - 1.00).abs() < 1e-6, "expected 1.00, got {s}");

        assert!(validate_tts_speed(1.50).is_ok());
        assert!(validate_tts_speed(0.49).is_err());
        assert!(validate_tts_speed(2.01).is_err());
        assert!(validate_tts_speed(f32::NAN).is_err());
    }

    #[test]
    fn d7_local_by_default_never_enables_cloud_without_opt_in() {
        let (provider, _, key) = auto_detect_teacher(false);
        assert_eq!(provider, TeacherProvider::Disabled);
        assert!(key.is_none());
    }

    #[test]
    fn pins_manifest_verifies_revs_and_release_tags() {
        let valid = PinsManifest {
            schema: PinsSchema {
                version: "isr.pins/v1".to_owned(),
            },
            jsr: RepoPin {
                repo: "https://github.com/neverhuman/jsr".to_owned(),
                git_rev: JSR_PIN_REV.to_owned(),
                model_release_tag: JSR_PIN_VERSION.to_owned(),
                default_model_dir: "~/.local/share/isosyll/model".to_owned(),
            },
            xsr: RepoPin {
                repo: "https://github.com/neverhuman/xsr".to_owned(),
                git_rev: XSR_PIN_REV.to_owned(),
                model_release_tag: XSR_PIN_VERSION.to_owned(),
                default_model_dir: "~/.local/share/xsr/model".to_owned(),
            },
        };
        assert!(valid.verify_compiled_revs().is_ok());

        let mut bad_xsr_tag = valid.clone();
        bad_xsr_tag.xsr.model_release_tag = "v1.1.0".to_owned();
        assert!(bad_xsr_tag.verify_compiled_revs().is_err());

        let mut bad_jsr_tag = valid;
        bad_jsr_tag.jsr.model_release_tag = "v4.0.0".to_owned();
        assert!(bad_jsr_tag.verify_compiled_revs().is_err());
    }
}
