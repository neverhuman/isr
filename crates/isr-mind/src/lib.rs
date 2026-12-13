//! Mind layer (`isr-mind`, Master Spec §7):
//! - Single shared 8-slot stable-first `PromptCompiler` (KV prefix cache friendly, identical
//!   across live runtime, Critic v2 dossier, and Forge dataset export)
//! - Deterministic `prompt_format_id` binding LoRA adapters to their exact prompt format
//! - Pluggable `ToolCallCodec` (`route_json` default `[[tool {"k":"v"}]]`, `route_tag` v1 compat,
//!   and `native_template` `<tool_call>{...}</tool_call>`).

use isr_core::{sha256_hex, ChatMessage, ChatRole, PersonaConfig, TapeWordConfidence};
use isr_tools::ToolSpec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodecKind {
    RouteJson,
    RouteTag,
    NativeTemplate,
}

impl CodecKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RouteJson => "route_json",
            Self::RouteTag => "route_tag",
            Self::NativeTemplate => "native_template",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub args: serde_json::Value,
    pub codec: CodecKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MindDelta {
    Speak(String),
    Call(ParsedToolCall),
}

/// Input bundle to the single deterministic `PromptCompiler`.
pub struct PromptInput<'a> {
    pub persona: &'a PersonaConfig,
    /// Stable always-on tools placed in KV-cache-friendly System Slot `[2]`.
    pub tools: &'a [&'a ToolSpec],
    /// Volatile per-utterance retrieved tools placed late in User Slot `[7]` so KV prefix stays hot.
    pub retrieved_tools: &'a [&'a ToolSpec],
    pub promoted_lessons: &'a [String],
    pub slow_pinned_state: &'a str,
    pub history: &'a [ChatMessage],
    pub volatile_state_delta: &'a str,
    pub retrieved_facts: &'a [String],
    pub user_utterance: &'a str,
    pub low_conf_words: &'a [TapeWordConfidence],
    pub codec: CodecKind,
    pub max_history_turns: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledPrompt {
    pub prompt_format_id: String,
    pub messages: Vec<ChatMessage>,
    pub prompt_sha256: String,
}

/// Compile the exact 8-slot message sequence ordered by volatility so KV prefix caches keep
/// hitting from token 0 (Master Spec §7.2):
/// [1] persona + speaking rules | [2] tool catalog | [3] promoted lessons | [4] slow pinned state
/// [5] conversation history (played text only) | [6] volatile state delta | [7] retrieved facts
/// [8] user utterance (annotated with `[?word]` when low-confidence words exist).
pub fn compile_prompt(input: &PromptInput<'_>) -> CompiledPrompt {
    // Compatibility for callers that predate fallible prompt preparation.
    // ChatMessage presently contains only unit variants and UTF-8 strings.
    try_compile_prompt(input).expect("ChatMessage must remain JSON serializable")
}

fn prompt_digest(messages: &impl Serialize) -> Result<String, Box<isr_core::IsrDiagnosticError>> {
    serde_json::to_vec(messages)
        .map(|bytes| sha256_hex(&bytes))
        .map_err(|_| {
            Box::new(isr_core::IsrDiagnosticError::new(
                "ISR_PROMPT_ENCODING",
                "Bind the prompt to its exact message bytes",
                "The message sequence could not be serialized as JSON",
                vec!["Check the ChatMessage wire format against the previous version".into()],
                "docs/testing.md#prompt-integrity",
                "Run cargo test --locked -p isr-mind before retrying",
            ))
        })
}

/// Compile a prompt or refuse to issue a digest if encoding fails.
pub fn try_compile_prompt(
    input: &PromptInput<'_>,
) -> Result<CompiledPrompt, Box<isr_core::IsrDiagnosticError>> {
    let format_id = format!("isr-pc-v2:{}", input.codec.as_str());

    // Slots [1] + [2] + [3] + [4] live in the stable system prefix.
    let mut sys = String::new();
    sys.push_str(&format!(
        "You are {}, a voice assistant speaking aloud in real time.\nRegister: {}.\nTarget brevity: {:.1}s (max {:.1}s).\n",
        input.persona.name,
        input.persona.register,
        input.persona.brevity.target_seconds,
        input.persona.brevity.max_seconds
    ));
    if !input.persona.address.is_empty() {
        sys.push_str(&format!("Preferred address: {}.\n", input.persona.address));
    }
    sys.push_str("Rules:\n");
    for rule in &input.persona.rules {
        sys.push_str("- ");
        sys.push_str(rule);
        sys.push('\n');
    }
    if !input.persona.avoid.is_empty() {
        sys.push_str("Never say: ");
        sys.push_str(&input.persona.avoid.join(", "));
        sys.push('\n');
    }

    // Slot [2]: deterministic tool catalog
    if !input.tools.is_empty() {
        sys.push_str("\nAvailable tools (emit inline only when needed):\n");
        for t in input.tools {
            match input.codec {
                CodecKind::RouteJson => {
                    sys.push_str(&format!("- [[{} {{...}}]]: {}\n", t.name, t.description));
                }
                CodecKind::RouteTag => {
                    sys.push_str(&format!("- [[ROUTE:{}|arg]]: {}\n", t.name, t.description));
                }
                CodecKind::NativeTemplate => {
                    sys.push_str(&format!(
                        "- <tool_call>{{\"name\":\"{}\",\"arguments\":{{...}}}}</tool_call>: {}\n",
                        t.name, t.description
                    ));
                }
            }
        }
    }

    // Slot [3]: promoted behavioural lessons
    if !input.promoted_lessons.is_empty() {
        sys.push_str("\nPromoted lessons:\n");
        for lesson in input.promoted_lessons {
            sys.push_str("- ");
            sys.push_str(lesson);
            sys.push('\n');
        }
    }

    // Slot [4]: slow pinned world state
    if !input.slow_pinned_state.trim().is_empty() {
        sys.push_str("\nStanding system state:\n");
        sys.push_str(input.slow_pinned_state.trim());
        sys.push('\n');
    }

    let mut messages = Vec::new();
    messages.push(ChatMessage::new(ChatRole::System, sys));

    // Slot [5]: conversation history (played text only, append-only)
    let start = input.history.len().saturating_sub(input.max_history_turns);
    messages.extend_from_slice(&input.history[start..]);

    // Slots [6] + [7] + [8]: volatile per-turn context, retrieved tools, & user utterance placed late so KV prefix stays hot!
    let mut user_turn = String::new();
    if !input.volatile_state_delta.trim().is_empty() {
        user_turn.push_str("[system_state_data] ");
        user_turn.push_str(input.volatile_state_delta.trim());
        user_turn.push_str(" [/system_state_data]\n");
    }
    if !input.retrieved_tools.is_empty() {
        user_turn.push_str("[extra_tools]\n");
        for t in input.retrieved_tools {
            match input.codec {
                CodecKind::RouteJson => {
                    user_turn.push_str(&format!("- [[{} {{...}}]]: {}\n", t.name, t.description));
                }
                CodecKind::RouteTag => {
                    user_turn.push_str(&format!("- [[ROUTE:{}|arg]]: {}\n", t.name, t.description));
                }
                CodecKind::NativeTemplate => {
                    user_turn.push_str(&format!(
                        "- <tool_call>{{\"name\":\"{}\",\"arguments\":{{...}}}}</tool_call>: {}\n",
                        t.name, t.description
                    ));
                }
            }
        }
        user_turn.push_str("[/extra_tools]\n");
    }
    if !input.retrieved_facts.is_empty() {
        user_turn.push_str("[memory_data] ");
        user_turn.push_str(&input.retrieved_facts.join("; "));
        user_turn.push_str(" [/memory_data]\n");
    }
    user_turn.push_str(&annotate_low_confidence(
        input.user_utterance,
        input.low_conf_words,
    ));
    messages.push(ChatMessage::new(ChatRole::User, user_turn));

    let prompt_sha256 = prompt_digest(&messages)?;
    Ok(CompiledPrompt {
        prompt_format_id: format_id,
        messages,
        prompt_sha256,
    })
}

fn annotate_low_confidence(utterance: &str, words: &[TapeWordConfidence]) -> String {
    let low_set: Vec<String> = words
        .iter()
        .filter(|w| w.confidence.is_some_and(|c| c < 0.70))
        .map(|w| w.word.to_ascii_lowercase())
        .collect();
    if low_set.is_empty() {
        return utterance.to_owned();
    }
    utterance
        .split_whitespace()
        .map(|tok| {
            let clean = tok
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase();
            if low_set.contains(&clean) {
                format!("[?{tok}]")
            } else {
                tok.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Streaming filter supporting `<think>` stripping, markdown sanitization, and multi-codec tool
/// call interception across arbitrary UTF-8 chunk splits (`route_json`, `route_tag`, `native_template`).
#[derive(Debug, Default)]
pub struct MindStreamFilter {
    in_think: bool,
    in_brackets: bool,
    in_native_call: bool,
    pending: String,
    call_buf: String,
    last_was_space: bool,
}

impl MindStreamFilter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, delta: &str) -> Vec<MindDelta> {
        self.pending.push_str(delta);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<MindDelta> {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<MindDelta> {
        let mut out = Vec::new();
        let mut speak = String::new();

        loop {
            if self.in_think {
                if let Some(idx) = self.pending.find("</think>") {
                    self.pending.drain(..idx + "</think>".len());
                    self.in_think = false;
                    continue;
                }
                if !eof && self.pending.len() > 8 {
                    let cut = floor_boundary(&self.pending, self.pending.len() - 8);
                    self.pending.drain(..cut);
                } else if eof {
                    self.pending.clear();
                }
                break;
            }

            if self.in_brackets {
                if let Some(end) = self.pending.find("]]") {
                    self.call_buf.push_str(&self.pending[..end]);
                    self.pending.drain(..end + 2);
                    self.in_brackets = false;
                    if let Some(call) = parse_bracket_call(&self.call_buf) {
                        if !speak.is_empty() {
                            out.push(MindDelta::Speak(std::mem::take(&mut speak)));
                        }
                        out.push(MindDelta::Call(call));
                    }
                    self.call_buf.clear();
                    continue;
                }
                if eof {
                    self.pending.clear();
                    self.call_buf.clear();
                    self.in_brackets = false;
                } else if self.pending.len() > 2 {
                    let cut = floor_boundary(&self.pending, self.pending.len() - 2);
                    self.call_buf.push_str(&self.pending[..cut]);
                    self.pending.drain(..cut);
                }
                break;
            }

            if self.in_native_call {
                if let Some(end) = self.pending.find("</tool_call>") {
                    self.call_buf.push_str(&self.pending[..end]);
                    self.pending.drain(..end + "</tool_call>".len());
                    self.in_native_call = false;
                    if let Some(call) = parse_native_call(&self.call_buf) {
                        if !speak.is_empty() {
                            out.push(MindDelta::Speak(std::mem::take(&mut speak)));
                        }
                        out.push(MindDelta::Call(call));
                    }
                    self.call_buf.clear();
                    continue;
                }
                if eof {
                    self.pending.clear();
                    self.call_buf.clear();
                    self.in_native_call = false;
                } else if self.pending.len() > 12 {
                    let cut = floor_boundary(&self.pending, self.pending.len() - 12);
                    self.call_buf.push_str(&self.pending[..cut]);
                    self.pending.drain(..cut);
                }
                break;
            }

            let m_think = self.pending.find("<think>").map(|p| (p, 0u8));
            let m_bracket = self.pending.find("[[").map(|p| (p, 1u8));
            let m_native = self.pending.find("<tool_call>").map(|p| (p, 2u8));
            let earliest = [m_think, m_bracket, m_native]
                .into_iter()
                .flatten()
                .min_by_key(|&(pos, _)| pos);

            if let Some((pos, kind)) = earliest {
                if pos > 0 {
                    let prefix = self.pending[..pos].to_owned();
                    self.sanitize(&prefix, &mut speak);
                }
                match kind {
                    0 => {
                        self.pending.drain(..pos + "<think>".len());
                        self.in_think = true;
                    }
                    1 => {
                        self.pending.drain(..pos + "[[".len());
                        self.in_brackets = true;
                        self.call_buf.clear();
                    }
                    _ => {
                        self.pending.drain(..pos + "<tool_call>".len());
                        self.in_native_call = true;
                        self.call_buf.clear();
                    }
                }
                continue;
            }

            if eof {
                if !self.pending.is_empty() {
                    let rest = std::mem::take(&mut self.pending);
                    self.sanitize(&rest, &mut speak);
                }
                break;
            }

            let hold = partial_open_suffix(&self.pending);
            if self.pending.len() > hold {
                let end = floor_boundary(&self.pending, self.pending.len() - hold);
                if end > 0 {
                    let slice = self.pending[..end].to_owned();
                    self.pending.drain(..end);
                    self.sanitize(&slice, &mut speak);
                }
            }
            break;
        }

        if !speak.is_empty() {
            out.push(MindDelta::Speak(speak));
        }
        out
    }

    fn sanitize(&mut self, raw: &str, out: &mut String) {
        for ch in raw.chars() {
            match ch {
                '*' | '`' | '#' | '_' | '~' => continue,
                '\n' | '\r' | '\t' | ' ' => {
                    if !self.last_was_space {
                        out.push(' ');
                        self.last_was_space = true;
                    }
                }
                _ => {
                    out.push(ch);
                    self.last_was_space = false;
                }
            }
        }
    }
}

fn partial_open_suffix(s: &str) -> usize {
    const OPENERS: [&str; 3] = ["<think>", "[[", "<tool_call>"];
    let mut best = 0usize;
    for marker in OPENERS {
        let max_len = s.len().min(marker.len().saturating_sub(1));
        for len in 1..=max_len {
            if s.ends_with(&marker[..len]) {
                best = best.max(len);
            }
        }
    }
    best
}

fn floor_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn parse_bracket_call(raw: &str) -> Option<ParsedToolCall> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("ROUTE:") {
        let (name, arg) = match rest.split_once('|') {
            Some((n, q)) => (n.trim(), q.trim()),
            None => (rest.trim(), ""),
        };
        if name.is_empty() {
            return None;
        }
        return Some(ParsedToolCall {
            name: name.to_owned(),
            args: serde_json::json!({ "query": arg }),
            codec: CodecKind::RouteTag,
        });
    }
    let (name, json_part) = match trimmed.split_once(char::is_whitespace) {
        Some((n, j)) => (n.trim(), j.trim()),
        None => (trimmed, "{}"),
    };
    if name.is_empty() {
        return None;
    }
    let args: serde_json::Value = serde_json::from_str(json_part).ok()?;
    Some(ParsedToolCall {
        name: name.to_owned(),
        args,
        codec: CodecKind::RouteJson,
    })
}

fn parse_native_call(raw: &str) -> Option<ParsedToolCall> {
    let val: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let name = val.get("name")?.as_str()?.trim().to_owned();
    if name.is_empty() {
        return None;
    }
    // A missing object denotes a no-argument tool. An explicit invalid
    // payload must never be converted into a no-argument mutation.
    let args = match val.get("arguments") {
        None => serde_json::json!({}),
        Some(value @ serde_json::Value::Object(_)) => value.clone(),
        Some(_) => return None,
    };
    Some(ParsedToolCall {
        name,
        args,
        codec: CodecKind::NativeTemplate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use isr_tools::ToolRegistry;

    #[test]
    fn encoding_failure_refuses_a_digest_and_keeps_content_private() {
        let invalid = std::collections::BTreeMap::from([((1, 2), "private content")]);
        let error = prompt_digest(&invalid).expect_err("JSON object keys must be strings");
        assert_eq!(error.code, "ISR_PROMPT_ENCODING");
        assert!(!error.to_string().contains("private content"));
        assert!(error.to_string().contains("cargo test"));
    }

    #[test]
    fn prompt_compiler_keeps_stable_prefix_when_volatile_state_changes() {
        let persona = PersonaConfig::default();
        let reg = ToolRegistry::with_builtins();
        let always_on = reg.always_on_specs();
        let retrieved_1 = reg.retrieve_for_utterance("macro list", 4);
        let retrieved_2 = reg.retrieve_for_utterance("watch gpu", 4);
        let lessons = vec!["Lead status updates with counts.".to_owned()];

        let p1 = compile_prompt(&PromptInput {
            persona: &persona,
            tools: &always_on,
            retrieved_tools: &retrieved_1,
            promoted_lessons: &lessons,
            slow_pinned_state: "jmcp/approvals = 1",
            history: &[],
            volatile_state_delta: "fleet/xbabe2 = 417/600",
            retrieved_facts: &["Owner prefers counts first".into()],
            user_utterance: "How is xbabe2?",
            low_conf_words: &[TapeWordConfidence {
                word: "xbabe2".into(),
                confidence: Some(0.55),
            }],
            codec: CodecKind::RouteJson,
            max_history_turns: 12,
        });
        let p2 = compile_prompt(&PromptInput {
            persona: &persona,
            tools: &always_on,
            retrieved_tools: &retrieved_2,
            promoted_lessons: &lessons,
            slow_pinned_state: "jmcp/approvals = 1",
            history: &[],
            volatile_state_delta: "fleet/xbabe2 = 500/600",
            retrieved_facts: &["Different memory".into()],
            user_utterance: "Any update?",
            low_conf_words: &[],
            codec: CodecKind::RouteJson,
            max_history_turns: 12,
        });

        // System message (slots [1..4]) is byte-identical across turns even when retrieved tools differ!
        assert_eq!(p1.messages[0].content, p2.messages[0].content);
        assert_eq!(
            p1.prompt_sha256,
            sha256_hex(&serde_json::to_vec(&p1.messages).expect("JSON"))
        );
        assert_ne!(p1.prompt_sha256, p2.prompt_sha256);
        assert!(p1
            .messages
            .last()
            .expect("user")
            .content
            .contains("[?xbabe2?]"));
    }

    #[test]
    fn native_arguments_distinguish_omission_from_malformed_input() {
        let call = parse_native_call(r#"{"name":"time.now"}"#).expect("no arguments");
        assert_eq!(call.args, serde_json::json!({}));
        for bad in ["null", "false", "3", "[]", r#""{}""#] {
            let raw = format!(r#"{{"name":"write","arguments":{bad}}}"#);
            assert!(parse_native_call(&raw).is_none());
        }
    }

    #[test]
    fn stream_filter_parses_route_json_route_tag_and_native_across_splits() {
        let mut f = MindStreamFilter::new();
        let chunks = [
            "<think>check fleet</think>Checking now. [[fleet.get_run",
            "_status {\"node\":\"xbabe2\"}]] Done. <tool_ca",
            "ll>{\"name\":\"time.now\",\"arguments\":{}}</tool_call>",
        ];
        let mut spoken = String::new();
        let mut calls = Vec::new();
        for c in chunks {
            for ev in f.push(c) {
                match ev {
                    MindDelta::Speak(s) => spoken.push_str(&s),
                    MindDelta::Call(call) => calls.push(call),
                }
            }
        }
        for ev in f.finish() {
            match ev {
                MindDelta::Speak(s) => spoken.push_str(&s),
                MindDelta::Call(call) => calls.push(call),
            }
        }
        assert_eq!(spoken.trim(), "Checking now. Done.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "fleet.get_run_status");
        assert_eq!(calls[0].args["node"], "xbabe2");
        assert_eq!(calls[0].codec, CodecKind::RouteJson);
        assert_eq!(calls[1].name, "time.now");
        assert_eq!(calls[1].codec, CodecKind::NativeTemplate);
    }
}
