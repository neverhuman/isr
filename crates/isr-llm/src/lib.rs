//! Ultra-fast streaming LLM client (`enable_thinking: false`), streaming speech sanitizer,
//! route/tool-call interceptor, and local persistent memory store.

pub mod client;
pub mod memory;
pub mod prompt;
pub mod speech_filter;

pub use client::{FastLlmClient, FastLlmMetrics, StreamDelta};
pub use memory::{MemoryFact, MemoryStore};
pub use prompt::{build_fast_messages, format_interrupted_assistant, VOICE_SYSTEM_PROMPT};
pub use speech_filter::{FilterAction, SpeechTextFilter};
