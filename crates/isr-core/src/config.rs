//! Unified configuration, model-bundle auto-discovery, and pin verification metadata.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const JSR_PIN_REV: &str = "eedd37be1e6def74a913542a5dc55312266696a2";
pub const XSR_PIN_REV: &str = "8835980f3fec660c5c1c4a7f3cdd7cc67b75eef9";

pub const DEFAULT_FAST_MODEL_4B: &str = "mlx-community/Qwen3.5-4B-4bit";
pub const DEFAULT_FAST_MODEL_2B: &str = "mlx-community/Qwen3.5-2B-4bit";
pub const DEFAULT_FAST_MODEL_1B: &str = "mlx-community/LFM2.5-1.2B-Instruct-4bit";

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
            "ptt" | "push-to-talk" | "push_to_talk" => Ok(Self::PushToTalk),
            other => Err(format!(
                "unknown --barge-in '{other}' (expected auto|headphones|strict|ptt)"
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
    /// Deterministic streaming local mock for CI, benchmarks, and offline smoke tests.
    Mock,
}

impl FastBackend {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "openai" | "openai-compat" | "mlx" | "llama" | "vllm" | "local" => {
                Ok(Self::OpenAiCompat)
            }
            "mock" => Ok(Self::Mock),
            other => Err(format!(
                "unknown --fast-backend '{other}' (expected openai-compat|mlx|llama|mock)"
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

/// Resolve shorthand presets (`4b`, `2b`, `1b`) to full MLX model IDs.
pub fn resolve_fast_model_preset(spec: &str) -> String {
    match spec.to_ascii_lowercase().as_str() {
        "4b" | "qwen3.5-4b" | "qwen4b" => DEFAULT_FAST_MODEL_4B.to_owned(),
        "2b" | "qwen3.5-2b" | "qwen2b" => DEFAULT_FAST_MODEL_2B.to_owned(),
        "1b" | "1.2b" | "lfm2.5" | "lfm" => DEFAULT_FAST_MODEL_1B.to_owned(),
        _ => spec.to_owned(),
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
    pub soft_duck_ms: u32,
    pub hard_interrupt_ms: u32,
    pub sleep_gate_enabled: bool,
    pub sleep_after_ms: u32,
    pub wake_word: Option<String>,
    pub wake_window_s: u32,
    pub chimes_enabled: bool,
    pub zen_mode: bool,

    // XSR TTS
    pub speaker_id: usize,
    pub dur_scale: f32,
    pub chunk_schedule: String,

    // Fast reasoning LLM
    pub fast_backend: FastBackend,
    pub fast_url: String,
    pub fast_model: String,
    pub fast_api_key: Option<String>,
    pub enable_thinking: bool,
    pub fast_max_tokens: u32,
    pub fast_temperature: f32,

    // Async Teacher LLM
    pub teacher_provider: TeacherProvider,
    pub teacher_url: Option<String>,
    pub teacher_model: String,
    pub teacher_api_key: Option<String>,
    pub auto_memory_update: bool,
}

impl Default for IsrConfig {
    fn default() -> Self {
        let data_dir = default_data_dir();
        let (teacher_provider, teacher_model, teacher_api_key) = auto_detect_teacher();
        Self {
            jsr_model_dir: discover_jsr_model_dir(None),
            xsr_model_dir: discover_xsr_model_dir(None),
            data_dir,
            mic_device: None,
            wav_input: None,
            no_audio: false,
            asr_threads: 1,
            hangover_ms: 320,
            barge_in_mode: BargeInMode::Auto,
            soft_duck_ms: 60,
            hard_interrupt_ms: 120,
            sleep_gate_enabled: true,
            sleep_after_ms: 2_000,
            wake_word: None,
            wake_window_s: 15,
            chimes_enabled: true,
            zen_mode: false,
            speaker_id: 0,
            dur_scale: 1.0,
            chunk_schedule: "4,8,16".to_owned(),
            fast_backend: FastBackend::OpenAiCompat,
            fast_url: std::env::var("ISR_FAST_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8080/v1".to_owned()),
            fast_model: std::env::var("ISR_FAST_MODEL")
                .map(|s| resolve_fast_model_preset(&s))
                .unwrap_or_else(|_| DEFAULT_FAST_MODEL_4B.to_owned()),
            fast_api_key: std::env::var("ISR_FAST_API_KEY").ok(),
            enable_thinking: false,
            fast_max_tokens: 160,
            fast_temperature: 0.6,
            teacher_provider,
            teacher_url: std::env::var("ISR_TEACHER_URL").ok(),
            teacher_model,
            teacher_api_key,
            auto_memory_update: true,
        }
    }
}

fn auto_detect_teacher() -> (TeacherProvider, String, Option<String>) {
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
    candidates.push(PathBuf::from(
        "/mnt/xbabe3-external/xsr/bundles/v1.0.0/int8",
    ));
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
        if self.xsr.git_rev != XSR_PIN_REV {
            return Err(format!(
                "pins.toml xsr.git_rev ({}) != compiled XSR_PIN_REV ({XSR_PIN_REV})",
                self.xsr.git_rev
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
        assert_eq!(resolve_fast_model_preset("4b"), DEFAULT_FAST_MODEL_4B);
        assert_eq!(resolve_fast_model_preset("2b"), DEFAULT_FAST_MODEL_2B);
        assert_eq!(resolve_fast_model_preset("1.2b"), DEFAULT_FAST_MODEL_1B);
        assert_eq!(
            resolve_fast_model_preset("custom/my-lora"),
            "custom/my-lora"
        );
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
}
