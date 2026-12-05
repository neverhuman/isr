//! Shared configuration, state-machine types, and append-only training dataset schema for `isr`.

pub mod config;
pub mod dataset;
pub mod events;

pub use config::{
    default_tts_speed_from_env, step_tts_speed, validate_tts_speed, BargeInMode, FastBackend,
    IsrConfig, PinsManifest, TeacherProvider, DEFAULT_TTS_SPEED, JSR_PIN_REV, MAX_TTS_SPEED,
    MIN_TTS_SPEED, TTS_SPEED_STEP, XSR_PIN_REV,
};
pub use dataset::{DatasetEntry, RoutedTool, TeacherReview, TeacherScores, TurnRecord};
pub use events::{AsrWordInfo, ChatMessage, ChatRole, LatencyStats, TurnState};

#[derive(Debug, thiserror::Error)]
pub enum IsrError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("engine error: {0}")]
    Engine(String),
}
