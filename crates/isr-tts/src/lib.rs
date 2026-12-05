//! Dual-streaming XSR (`xsr-engine`) INT8 TTS worker with sub-10 ms interruption cancellation
//! and audio-to-text alignment tracking for accurate `spoken_prefix` history.

pub mod alignment;
pub mod trimmer;
pub mod worker;

pub use alignment::AlignmentTracker;
pub use trimmer::{LeadingSilenceTrimmer, DEFAULT_TRIM_THRESHOLD_DBFS};
pub use worker::{TtsEvent, TtsWorker};
