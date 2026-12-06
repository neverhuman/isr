//! Stateful streaming speech sanitizer & route-tag interceptor.
//!
//! Ensures XSR never speaks raw `<think>...</think>` blocks, markdown syntax (`**`, `` ` ``, `#`),
//! or internal `[[ROUTE:...]]` tags even when tags are split arbitrarily across SSE token deltas.

use isr_core::RoutedTool;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterAction {
    /// Clean spoken text delta ready to feed directly into `XsrStream::push_text`.
    Speak(String),
    /// Fast model requested a route/tool call instead of direct speech.
    Route(RoutedTool),
}

#[derive(Debug, Default)]
pub struct SpeechTextFilter {
    in_think: bool,
    pending: String,
    in_route: bool,
    route_buf: String,
    last_was_space: bool,
}

impl SpeechTextFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a raw streaming delta from the LLM and return 0+ actions.
    pub fn push(&mut self, delta: &str) -> Vec<FilterAction> {
        self.pending.push_str(delta);
        self.drain(false)
    }

    /// Flush any buffered tail at end of stream.
    pub fn finish(&mut self) -> Vec<FilterAction> {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<FilterAction> {
        let mut actions = Vec::new();
        let mut speak_out = String::new();

        loop {
            if self.in_think {
                if let Some(idx) = self.pending.find("</think>") {
                    self.pending.drain(..idx + "</think>".len());
                    self.in_think = false;
                    continue;
                }
                // Keep at most 8 bytes in case `</think>` spans chunks.
                if !eof && self.pending.len() > 8 {
                    let cut = floor_char_boundary(&self.pending, self.pending.len() - 8);
                    self.pending.drain(..cut);
                } else if eof {
                    self.pending.clear();
                }
                break;
            }

            if self.in_route {
                if let Some(end) = self.pending.find("]]") {
                    self.route_buf.push_str(&self.pending[..end]);
                    self.pending.drain(..end + 2);
                    self.in_route = false;
                    if let Some(tool) = parse_route_payload(&self.route_buf) {
                        if !speak_out.is_empty() {
                            actions.push(FilterAction::Speak(std::mem::take(&mut speak_out)));
                        }
                        actions.push(FilterAction::Route(tool));
                    }
                    self.route_buf.clear();
                    continue;
                }
                if eof {
                    // Incomplete route tag at EOF -> drop cleanly rather than speaking brackets.
                    self.pending.clear();
                    self.route_buf.clear();
                    self.in_route = false;
                } else if self.pending.len() > 2 {
                    let cut = floor_char_boundary(&self.pending, self.pending.len() - 2);
                    self.route_buf.push_str(&self.pending[..cut]);
                    self.pending.drain(..cut);
                }
                break;
            }

            // Look for earliest special marker: `<think>` or `[[ROUTE:`
            let next_think = self.pending.find("<think>");
            let next_route = self.pending.find("[[ROUTE:");
            let earliest = match (next_think, next_route) {
                (Some(a), Some(b)) => Some((a.min(b), a <= b)),
                (Some(a), None) => Some((a, true)),
                (None, Some(b)) => Some((b, false)),
                (None, None) => None,
            };

            if let Some((pos, is_think)) = earliest {
                if pos > 0 {
                    let prefix = self.pending[..pos].to_owned();
                    self.sanitize_append(&prefix, &mut speak_out);
                }
                if is_think {
                    self.pending.drain(..pos + "<think>".len());
                    self.in_think = true;
                } else {
                    self.pending.drain(..pos + "[[ROUTE:".len());
                    self.in_route = true;
                    self.route_buf.clear();
                }
                continue;
            }

            if eof {
                if !self.pending.is_empty() {
                    let rest = std::mem::take(&mut self.pending);
                    self.sanitize_append(&rest, &mut speak_out);
                }
                break;
            }

            // Hold back only a short suffix if it could be the start of `<think>` or `[[ROUTE:`.
            let hold = partial_marker_suffix_len(&self.pending);
            if self.pending.len() > hold {
                let emit_end = floor_char_boundary(&self.pending, self.pending.len() - hold);
                if emit_end > 0 {
                    let slice = self.pending[..emit_end].to_owned();
                    self.pending.drain(..emit_end);
                    self.sanitize_append(&slice, &mut speak_out);
                }
            }
            break;
        }

        if !speak_out.is_empty() {
            actions.push(FilterAction::Speak(speak_out));
        }
        actions
    }

    fn sanitize_append(&mut self, raw: &str, out: &mut String) {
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

fn partial_marker_suffix_len(s: &str) -> usize {
    const MARKERS: [&str; 2] = ["<think>", "[[ROUTE:"];
    let mut best = 0usize;
    for marker in MARKERS {
        let max_len = s.len().min(marker.len().saturating_sub(1));
        for len in 1..=max_len {
            if s.ends_with(&marker[..len]) {
                best = best.max(len);
            }
        }
    }
    best
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn parse_route_payload(payload: &str) -> Option<RoutedTool> {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (name, arg) = match trimmed.split_once('|') {
        Some((n, q)) => (n.trim(), q.trim()),
        None => (trimmed, ""),
    };
    if name.is_empty() {
        return None;
    }
    let arguments = if arg.starts_with('{') && arg.ends_with('}') {
        match serde_json::from_str::<serde_json::Value>(arg) {
            Ok(v) if v.is_object() => v,
            _ => serde_json::json!({ "query": arg }),
        }
    } else {
        serde_json::json!({ "query": arg })
    };
    Some(RoutedTool {
        name: name.to_owned(),
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_split_think_tags_and_markdown() {
        let mut f = SpeechTextFilter::new();
        let chunks = [
            "<thi",
            "nk>internal chain of thought</th",
            "ink> **Hello**, `world`!\n- Ready.",
        ];
        let mut spoken = String::new();
        for c in chunks {
            for act in f.push(c) {
                if let FilterAction::Speak(s) = act {
                    spoken.push_str(&s);
                }
            }
        }
        for act in f.finish() {
            if let FilterAction::Speak(s) = act {
                spoken.push_str(&s);
            }
        }
        assert_eq!(spoken.trim(), "Hello, world! - Ready.");
    }

    #[test]
    fn intercepts_split_route_tag_without_speaking_it() {
        let mut f = SpeechTextFilter::new();
        let chunks = [
            "Let me check. [[ROU",
            "TE:escalate_deep|explain quantum error correction]]",
        ];
        let mut spoken = String::new();
        let mut routes = Vec::new();
        for c in chunks {
            for act in f.push(c) {
                match act {
                    FilterAction::Speak(s) => spoken.push_str(&s),
                    FilterAction::Route(r) => routes.push(r),
                }
            }
        }
        for act in f.finish() {
            match act {
                FilterAction::Speak(s) => spoken.push_str(&s),
                FilterAction::Route(r) => routes.push(r),
            }
        }
        assert_eq!(spoken.trim(), "Let me check.");
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].name, "escalate_deep");
        assert_eq!(
            routes[0].arguments["query"],
            "explain quantum error correction"
        );
    }

    #[test]
    fn parses_json_object_route_arguments() {
        let mut f = SpeechTextFilter::new();
        let mut routes = Vec::new();
        for act in f.push("Checking now. [[ROUTE:fleet.get_run_status|{\"node\":\"xbabe2\"}]]") {
            if let FilterAction::Route(r) = act {
                routes.push(r);
            }
        }
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].name, "fleet.get_run_status");
        assert_eq!(routes[0].arguments["node"], "xbabe2");
    }
}
