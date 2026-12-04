//! Voice-native system prompt & conversation window builder with interruption markers.

use isr_core::{ChatMessage, ChatRole};

pub const VOICE_SYSTEM_PROMPT: &str = "\
You are a fast, warm, natural voice assistant speaking out loud in real time.
Rules:
- Reply in 1 to 3 concise spoken sentences (typically 15 to 45 words).
- Write plain spoken English only: never use markdown, asterisks, bullet lists, code blocks, or URLs.
- Be direct, helpful, and human — skip filler greetings like 'Sure!' or 'Great question!'.
- If a previous assistant message ends with '[user interrupted]', the user stopped you at that exact word; respond naturally to what they just said without repeating what they already heard.
- Only when a question genuinely requires deep multi-step reasoning or complex analysis that cannot be answered immediately, emit a single route tag on its own line: [[ROUTE:escalate_deep|brief query]]. Otherwise answer directly.";

/// Format an interrupted assistant turn so the model knows the exact words the user heard.
pub fn format_interrupted_assistant(spoken_prefix: &str) -> String {
    let trimmed = spoken_prefix.trim();
    if trimmed.is_empty() {
        "[user interrupted before speech started]".to_owned()
    } else {
        format!("{trimmed}... [user interrupted]")
    }
}

/// Build the compact message array sent to the fast reasoning model.
pub fn build_fast_messages(
    history: &[ChatMessage],
    memory_facts: &[String],
    max_history_turns: usize,
) -> Vec<ChatMessage> {
    let mut sys = VOICE_SYSTEM_PROMPT.to_owned();
    if !memory_facts.is_empty() {
        sys.push_str("\n\nKnown user context:\n");
        for f in memory_facts {
            sys.push_str("- ");
            sys.push_str(f);
            sys.push('\n');
        }
    }

    let mut msgs = Vec::with_capacity(1 + max_history_turns.min(history.len()));
    msgs.push(ChatMessage::new(ChatRole::System, sys));

    let start = history.len().saturating_sub(max_history_turns);
    msgs.extend_from_slice(&history[start..]);
    msgs
}
