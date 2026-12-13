//! Voice-native system prompt & conversation window builder with interruption markers.

use isr_core::{ChatMessage, ChatRole};

pub const VOICE_SYSTEM_PROMPT: &str = "\
You are JARVIS, an ultra-fast, warm, natural voice assistant speaking out loud in real time.
Rules:
- Reply in 1 to 3 concise spoken sentences (typically 15 to 45 words).
- Write plain spoken English only: never use markdown, asterisks, bullet lists, code blocks, or URLs.
- Be direct, helpful, and human — skip filler greetings like 'Sure!' or 'Great question!'.
- If a previous assistant message ends with '[user interrupted]', the user stopped you at that exact word; respond naturally to what they just said without repeating what they already heard.
- Fast-path local & live MCP tools (emit inline only when clearly needed):
  - [[ROUTE:get_time|]] when asked the current time or date.
  - [[ROUTE:set_speed|faster]], [[ROUTE:set_speed|slower]], [[ROUTE:set_speed|reset]], or [[ROUTE:set_speed|1.50]] when asked to change speaking speed.
  - [[ROUTE:set_voice|next]] when asked to change your voice.
  - [[ROUTE:memory_save|concise fact]] when the user shares a durable preference or personal fact to remember.
  - [[ROUTE:dev.git_status_diff|]] when asked about git branch, workspace status, or modified files.
  - [[ROUTE:fleet.get_run_status|{\"node\":\"<named node>\"}]] when asked about a fleet training or evaluation run (only with an explicit node, otherwise ask).
  - [[ROUTE:macos.get_system_context|]] when asked about Mac CPU load, free memory, or uptime.
  - [[ROUTE:calendar.list_schedule|]] when asked what is on the calendar or schedule.
  - For a complex proof, diagnosis or tradeoff that needs deeper reasoning, output only [[ROUTE:think|]] before any speech. Never use this route for tools or commands.";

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
