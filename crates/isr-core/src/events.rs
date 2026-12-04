//! Core conversation state machine & real-time telemetry event types.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnState {
    Idle,
    Dormant,
    Listening,
    Thinking,
    Speaking,
    SoftDucking,
    Interrupted,
    Muted,
}

impl TurnState {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Idle => "IDLE",
            Self::Dormant => "DORMANT",
            Self::Listening => "LISTENING",
            Self::Thinking => "THINKING",
            Self::Speaking => "SPEAKING",
            Self::SoftDucking => "DUCKING",
            Self::Interrupted => "BARGE-IN",
            Self::Muted => "MUTED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyStats {
    pub asr_live_ms: f64,
    pub asr_commit_ms: Option<f64>,
    pub llm_ttft_ms: f64,
    pub llm_total_ms: f64,
    pub llm_tokens: usize,
    pub tts_ttfa_ms: f64,
    pub e2e_speech_to_audio_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsrWordInfo {
    pub word: String,
    pub confidence: f32,
}
