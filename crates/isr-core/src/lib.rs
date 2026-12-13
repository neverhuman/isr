//! Shared pure contracts, state-machine types, and 6-lane Tape schema for `isr`.

pub mod config;
pub mod contracts;
pub mod dataset;
pub mod error;
pub mod events;
pub mod feed;
pub mod tape;

pub use config::{
    default_tts_speed_from_env, step_tts_speed, validate_tts_speed, BargeInMode, FastBackend,
    IsrConfig, PinsManifest, TeacherProvider, DEFAULT_FAST_MODEL_1B, DEFAULT_FAST_MODEL_2B,
    DEFAULT_FAST_MODEL_30B, DEFAULT_FAST_MODEL_35B, DEFAULT_FAST_MODEL_4B, DEFAULT_TTS_SPEED,
    JSR_PIN_REV, JSR_PIN_VERSION, MAX_TTS_SPEED, MIN_TTS_SPEED, TTS_SPEED_STEP, XSR_PIN_REV,
    XSR_PIN_VERSION,
};
pub use contracts::{
    canonical_json_schemas, canonical_typescript_contracts, AdmissionDecision, AgentError,
    AggregateVerdict, AutoMetrics, BrevityBudget, ConfirmTier, CriticCandidate, CriticReviewV2,
    ForgeExample, LatencyClass, PairwiseJudgment, PersonaConfig, PersonaInitiative,
    PersonaSampling, PersonaVoice, SideEffectClass, SpeakabilityCheck, ToolExample, TraceStep,
    VoiceCard, EXAMPLE_SCHEMA_VERSION, PERSONA_SCHEMA_VERSION, REVIEW_V2_SCHEMA_VERSION,
    TOOLCARD_SCHEMA_VERSION,
};
pub use dataset::{
    DatasetEntry, RoutedTool, TeacherReview, TeacherScores, TurnRecord, TURN_SCHEMA_VERSION,
};
pub use error::IsrDiagnosticError;
pub use events::{AsrWordInfo, ChatMessage, ChatRole, LatencyStats, TurnState};
pub use tape::{
    sha256_hex, AttentionLevel, ConsentScope, DeliveryAlignment, DeliveryEvidenceGrade,
    InitiativeDisposition, InputEvidenceLevel, MemoryPromotionState, OverlapClass, TapeEvent,
    TapeLane, TapePayload, TapeWordConfidence, ToolCallSummary, TurnOutcome, TurnView,
    VoiceRiskLevel, TAPE_SCHEMA_VERSION, TURN_V2_SCHEMA_VERSION,
};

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

mod reflex_schema;

/// Checks if a short candidate transcript captured during `SoftDuck` or right after playback
/// is mostly echo from the assistant's currently spoken window.
pub fn is_echo_overlap(candidate: &str, spoken_window: &str) -> bool {
    let norm = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric() && c != '\'')
            .map(|w| w.trim_matches('\'').to_ascii_lowercase())
            .filter(|w| !w.is_empty())
            .collect()
    };
    let cand = norm(candidate);
    if cand.is_empty() {
        return true;
    }
    let ref_words = norm(spoken_window);
    if ref_words.is_empty() {
        return false;
    }
    let matched = cand
        .iter()
        .filter(|w| {
            ref_words.iter().any(|r| {
                r == *w
                    || (w.len() >= 3
                        && r.len() >= 3
                        && (r.starts_with(w.as_str()) || w.starts_with(r.as_str())))
            })
        })
        .count();
    (matched as f32 / cand.len() as f32) >= 0.65
}
