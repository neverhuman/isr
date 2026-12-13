//! Turn-local speech and control demultiplexer. Buffer only an ambiguous
//! marker suffix, a bounded route frame, or the end of a hidden block.
use isr_core::RoutedTool;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterAction {
    Speak(String),
    Route(RoutedTool),
}

const MAX_ROUTE_BYTES: usize = 4096;
const CLOSE: &str = "</think>";
const MARKERS: &[&str] = &[
    "<think>",
    CLOSE,
    "[[",
    "<tool",
    "</tool",
    "<function",
    "</function",
    "<|",
    "<analysis>",
    "<reasoning>",
];

#[derive(Default)]
pub struct SpeechTextFilter {
    pending: String,
    hidden: bool,
    last_space: bool,
    committed: bool,
    stopped: bool,
    protocol_error: bool,
    forbid_routes: bool,
}

impl std::fmt::Debug for SpeechTextFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeechTextFilter")
            .field("hidden", &self.hidden)
            .field("stopped", &self.stopped)
            .finish_non_exhaustive()
    }
}

impl SpeechTextFilter {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn answer_only() -> Self {
        Self {
            forbid_routes: true,
            ..Self::default()
        }
    }

    pub(crate) fn stopped(&self) -> bool {
        self.stopped
    }

    pub(crate) fn malformed(&self) -> bool {
        self.protocol_error
    }

    pub(crate) fn awaiting_route(&self) -> bool {
        self.pending.starts_with("[[")
    }

    fn reject(&mut self) {
        self.protocol_error = true;
        self.stopped = true;
        self.pending.clear();
    }

    /// A deep vote must precede any text or tool. Ordinary tool frames retain
    /// their legacy inline ordering and still require the runtime policy gate.
    pub fn push(&mut self, delta: &str) -> Vec<FilterAction> {
        let mut actions = Vec::new();
        if self.stopped {
            return actions;
        }
        self.pending.push_str(delta);
        while !self.pending.is_empty() {
            if self.hidden {
                if let Some(i) = self.pending.find(CLOSE) {
                    self.pending.drain(..i + CLOSE.len());
                    self.hidden = false;
                    continue;
                }
                let discard = self.pending.len() - partial_suffix(&self.pending, &[CLOSE]);
                self.pending.drain(..discard);
                break;
            }
            if self.pending.starts_with("<think>") {
                self.pending.drain(.."<think>".len());
                self.hidden = true;
                continue;
            }
            if self.awaiting_route() {
                if self.forbid_routes {
                    self.reject();
                    break;
                }
                let Some(end) = self.pending.find("]]") else {
                    if self.pending.len() > MAX_ROUTE_BYTES {
                        self.reject();
                    }
                    break;
                };
                let Some(tool) = parse_frame(&self.pending[..end]) else {
                    self.reject();
                    break;
                };
                self.pending.drain(..end + 2);
                if matches!(tool.name.as_str(), "think" | "escalate_deep") {
                    // Drop everything after a vote, including a second route
                    // or a speculative answer in the same HTTP chunk.
                    if !self.committed {
                        actions.push(FilterAction::Route(tool));
                    }
                    self.pending.clear();
                    self.stopped = true;
                    break;
                }
                self.committed = true;
                actions.push(FilterAction::Route(tool));
                continue;
            }
            let first = MARKERS.iter().filter_map(|m| self.pending.find(m)).min();
            if first == Some(0) {
                // Native tools, stray closing tags and reserved control tokens
                // are never a spoken answer or an authorized invocation.
                self.reject();
                break;
            }
            let n = first
                .unwrap_or_else(|| self.pending.len() - partial_suffix(&self.pending, MARKERS));
            if n == 0 {
                break;
            }
            let mut speech = String::new();
            for ch in self.pending.drain(..n) {
                if ch.is_whitespace() {
                    if self.committed && !self.last_space {
                        speech.push(' ');
                        self.last_space = true;
                    }
                } else if !ch.is_control() {
                    self.committed = true;
                    if !matches!(ch, '*' | '`' | '#' | '_' | '~') {
                        self.last_space = false;
                        speech.push(ch);
                    }
                }
            }
            if !speech.is_empty() {
                actions.push(FilterAction::Speak(speech));
            }
        }
        actions
    }

    /// Any pending suffix is an incomplete control. Never speak it at EOF.
    pub fn finish(&mut self) -> Vec<FilterAction> {
        if !self.pending.is_empty() || self.hidden {
            self.reject();
        }
        Vec::new()
    }
}

pub(crate) fn partial_suffix(s: &str, markers: &[&str]) -> usize {
    // All markers are ASCII. Never slice incoming text at an arbitrary offset.
    markers
        .iter()
        .map(|m| {
            (1..m.len())
                .rev()
                .find(|&n| s.ends_with(&m[..n]))
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

fn parse_frame(frame: &str) -> Option<RoutedTool> {
    if frame.len() > MAX_ROUTE_BYTES || frame[2..].contains("[[") {
        return None;
    }
    let payload = frame.strip_prefix("[[ROUTE:")?;
    let (name, raw) = payload.split_once('|').unwrap_or((payload, ""));
    if name.is_empty()
        || !name
            .bytes()
            .all(|x| x.is_ascii_alphanumeric() || b"._-".contains(&x))
    {
        return None;
    }
    let arg = raw.trim();
    let arguments = match name {
        // The caller owns the original user request, never a paraphrase.
        "think" if payload != "think|" => return None,
        "escalate_deep" if !payload.contains('|') => return None,
        "think" | "escalate_deep" => serde_json::json!({"query": ""}),
        _ if arg.starts_with('{') => {
            let value: serde_json::Value = serde_json::from_str(arg).ok()?;
            if !value.is_object() {
                return None;
            }
            value
        }
        _ => serde_json::json!({"query": arg}),
    };
    Some(RoutedTool {
        name: name.to_owned(),
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(chunks: &[&str]) -> (String, Vec<RoutedTool>, bool) {
        let mut f = SpeechTextFilter::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        for chunk in chunks {
            for a in f.push(chunk) {
                match a {
                    FilterAction::Speak(s) => text.push_str(&s),
                    FilterAction::Route(tool) => tools.push(tool),
                }
            }
        }
        assert!(f.finish().is_empty());
        (text, tools, f.malformed())
    }

    #[test]
    fn strips_split_think_tags_and_markdown() {
        let (text, tools, bad) = feed(&[
            "<thi",
            "nk>hidden 🚗</th",
            "ink> **Hello**, `world`!\n- Ready.",
        ]);
        assert_eq!(text.trim(), "Hello, world! - Ready.");
        assert!(tools.is_empty() && !bad);
    }

    #[test]
    fn leading_vote_once_for_all_splits() {
        for tag in ["[[ROUTE:think|]]", "[[ROUTE:escalate_deep|replace me]]"] {
            let raw = format!("  \n{tag}[[ROUTE:memory_save|bad]]discard");
            for i in 0..=raw.len() {
                let (text, tools, bad) = feed(&[&raw[..i], &raw[i..]]);
                assert!(text.is_empty() && !bad);
                assert_eq!(tools.len(), 1);
                assert!(matches!(tools[0].name.as_str(), "think" | "escalate_deep"));
                assert_eq!(tools[0].arguments["query"], "");
            }
        }
    }

    #[test]
    fn never_switch_after_speech_or_action() {
        let (text, tools, bad) = feed(&["Answer. [[ROU", "TE:think|]]Another answer"]);
        assert_eq!(text.trim(), "Answer.");
        assert!(tools.is_empty() && !bad);
        let (_, tools, _) = feed(&["[[ROUTE:get_time|]][[ROUTE:think|]]"]);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_time");
    }

    #[test]
    fn parses_inline_json_object_route_arguments() {
        let (text, tools, bad) =
            feed(&["Checking now. [[ROUTE:fleet.get_run_status|{\"node\":\"unit\"}]]"]);
        assert!(!bad);
        assert_eq!(text.trim(), "Checking now.");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "fleet.get_run_status");
        assert_eq!(tools[0].arguments["node"], "unit");
    }

    #[test]
    fn rejects_bad_or_truncated_control() {
        for prefix in [
            "[[ROUTE:think|rewrite]]",
            "[[ROUTE:escalate_deep]]",
            "[[ROU",
            "[[ROUTE:think",
            "[[oops]]",
            "<thi",
            "<tool_call>",
            "<|im_start|>",
            "<think>secret",
        ] {
            let (text, tools, bad) = feed(&[prefix]);
            assert!(bad && text.is_empty() && tools.is_empty());
        }
        let large = format!("[[ROUTE:think|{}", "x".repeat(MAX_ROUTE_BYTES));
        assert!(feed(&[&large]).2);
    }
}
