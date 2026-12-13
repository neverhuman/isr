use super::{SessionAnswer, SessionTurn, VecDeque};

#[derive(PartialEq)]
enum Scope {
    Current,
    Previous,
    Recent,
}

struct Query {
    scope: Scope,
    kind: &'static str,
    term: Option<String>,
}

fn parse(input: &str) -> Option<Query> {
    if input.len() > 256 || input.contains(['\r', '\n', ';', '|']) {
        return None;
    }
    let lower = input
        .trim()
        .trim_end_matches(['?', '!', '.'])
        .to_lowercase()
        .replace(['’', '\''], "");
    let joined = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    let q = joined.strip_prefix("jarvis ").unwrap_or(&joined);
    let q = q.strip_prefix("please ").unwrap_or(q);
    let q = q.strip_suffix(" please").unwrap_or(q);
    let (q, mut scope) = if let Some(q) = q
        .strip_suffix(" last session")
        .or_else(|| q.strip_suffix(" in the previous session"))
        .or_else(|| q.strip_suffix(" last time"))
    {
        (q, Scope::Previous)
    } else if let Some(q) = q.strip_suffix(" this session") {
        (q, Scope::Current)
    } else {
        (q, Scope::Recent)
    };
    let mut term = None;
    let kind = match q {
        "session summary"
        | "recap"
        | "recap the conversation"
        | "summarize our conversation"
        | "give me a session summary"
        | "summarize our session"
        | "recap our session"
        | "session recap"
        | "what did we discuss"
        | "what did we talk about"
        | "what did we do"
        | "what have we been working on"
        | "summarize"
            if q != "summarize" || scope != Scope::Recent =>
        {
            "summary"
        }
        "current session summary"
        | "give me a summary of this session"
        | "summarize the current session"
        | "recap the current session"
        | "summarize the session"
        | "what have we done so far" => {
            scope = Scope::Current;
            "summary"
        }
        "previous session"
        | "previous session summary"
        | "last session"
        | "last session summary"
        | "summarize our last session"
        | "what happened in the last session"
        | "summarize the previous session"
        | "summarize the last session"
        | "recap the last session"
        | "recap the previous session" => {
            scope = Scope::Previous;
            "summary"
        }
        "what are we working on"
        | "what are we working on now"
        | "what are we working on right now"
        | "what are we currently working on"
        | "what is our focus"
        | "whats our focus"
        | "what are we doing"
        | "where were we"
        | "where did we leave off"
        | "pick up where we left off"
        | "where are we"
        | "what were we working on"
        | "what is our current focus" => "focus",
        "what did we decide"
        | "what decisions have we made"
        | "what decisions did we make"
        | "what have we decided"
        | "what were our decisions"
        | "session decisions"
        | "show decisions"
        | "list decisions" => "decisions",
        "whats left"
        | "what do we have left to do"
        | "whats left to do"
        | "what are our next steps"
        | "what is left"
        | "whats still open"
        | "what is still open"
        | "what is pending"
        | "whats pending"
        | "what are the open items"
        | "what are our open items"
        | "show open items"
        | "open items"
        | "list open items"
        | "whats next"
        | "what do we still need to do"
        | "what is next"
        | "next steps" => "open_items",
        "what did i just ask"
        | "what did i ask"
        | "what was my last question"
        | "what did i just say"
        | "what did i say" => "last_input",
        _ => {
            let tail = [
                "what did i say about ",
                "when did we discuss ",
                "when did we talk about ",
                "what did we say about ",
                "what did we discuss about ",
                "find in our sessions ",
            ]
            .iter()
            .find_map(|p| q.strip_prefix(p))?;
            if tail.is_empty()
                || tail
                    .split_whitespace()
                    .any(|t| matches!(t, "then" | "instead" | "and" | "or"))
            {
                return None;
            }
            term = Some(tail.into());
            "find"
        }
    };
    Some(Query { kind, scope, term })
}

pub fn is_session_query(input: &str) -> bool {
    parse(input).is_some()
}

#[derive(Default)]
struct Work<'a> {
    focus: Option<Entry<'a>>,
    decisions: Vec<Entry<'a>>,
    open: Vec<Entry<'a>>,
}

#[derive(Clone, Copy)]
struct Entry<'a> {
    turn: &'a SessionTurn,
    label: &'a str,
    value: &'a str,
}

impl<'a> Work<'a> {
    fn observe(&mut self, turn: &'a SessionTurn) {
        // Explicit owner assertions only. A model suggesting an action, or a
        // receipt for submitting it, never proves that an item is complete.
        // Split on sentence boundaries, preserving decimal points, version
        // strings, domains and filenames such as "v2.1" and "README.md".
        let body = turn.input.as_str();
        let mut start = 0;
        let ends = body
            .match_indices(['.', '?', '!', ';'])
            .filter_map(|(i, _)| {
                body[i + 1..]
                    .starts_with(char::is_whitespace)
                    .then_some(i + 1)
            })
            .chain(std::iter::once(body.len()));
        for end in ends {
            let clause = &body[start..end];
            start = end;
            let value = clause.trim().trim_end_matches(['.', '!', ';']).trim();
            if value.is_empty() || value.ends_with('?') {
                continue;
            }
            let lower = value.to_ascii_lowercase();
            let after = |prefixes: &[&str]| {
                prefixes.iter().find_map(|p| {
                    lower
                        .strip_prefix(p)
                        .map(|_| value[p.len()..].trim())
                        .filter(|v| !v.is_empty())
                })
            };
            if let Some(goal) = after(&[
                "we are working on ",
                "we're working on ",
                "we’re working on ",
                "our goal is ",
                "focus on ",
                "current focus: ",
                "our focus is ",
            ]) {
                self.focus = Some(Entry {
                    turn,
                    label: "Your focus was",
                    value: goal,
                });
            } else if after(&[
                "we're improving ",
                "we are improving ",
                "we're building ",
                "we are building ",
                "we're fixing ",
                "we are fixing ",
            ])
            .is_some()
            {
                self.focus = Some(Entry {
                    turn,
                    label: "You said,",
                    value,
                });
            } else if after(&[
                "we decided ",
                "i decided ",
                "we agreed ",
                "we chose ",
                "decision: ",
                "keep ",
            ])
            .is_some()
            {
                self.decisions.push(Entry {
                    turn,
                    label: "You said,",
                    value,
                });
            } else if let Some(done) = after(&[
                "task done: ",
                "completed: ",
                "we completed ",
                "i finished ",
                "we finished ",
                "cancel task ",
            ]) {
                self.open.retain(|t| !t.value.eq_ignore_ascii_case(done));
            } else if let Some(task) = after(&[
                "we need to ",
                "i need to ",
                "we still need to ",
                "add a task to ",
                "next step: ",
                "task: ",
                "to do: ",
                "we should ",
            ])
            .or_else(|| after(&["compare ", "follow up on "]).map(|_| value))
            {
                self.open.retain(|t| !t.value.eq_ignore_ascii_case(task));
                self.open.push(Entry {
                    turn,
                    label: "One outstanding request was to",
                    value: task,
                });
            }
        }
    }
}

fn compact(s: &str) -> String {
    let mut chars = s.trim_end_matches(['.', '!']).chars();
    let mut prefix: String = chars.by_ref().take(120).collect();
    if chars.next().is_some() {
        prefix.push('…')
    }
    prefix
}

pub(super) fn answer(
    query: &str,
    sid: &str,
    turns: &VecDeque<SessionTurn>,
) -> Option<SessionAnswer> {
    let Query { scope, kind, term } = parse(query)?;
    let mut answer = SessionAnswer {
        kind: kind.into(),
        spoken: String::new(),
        session_id: String::new(),
        turn_ids: Vec::new(),
        source_seqs: Vec::new(),
    };
    let previous = turns
        .iter()
        .rev()
        .find(|t| t.session_id != sid)
        .map(|t| t.session_id.as_str());
    let current = turns.iter().any(|t| t.session_id == sid);
    let selected = match scope {
        Scope::Current => Some(sid),
        Scope::Previous => previous,
        Scope::Recent if current => Some(sid),
        Scope::Recent => previous,
    };
    let all = kind == "find" && scope == Scope::Recent;
    let mut hits = turns
        .iter()
        .rev()
        .filter(|t| all || Some(t.session_id.as_str()) == selected)
        .filter(|t| {
            term.as_ref()
                .is_none_or(|needle| t.input.to_lowercase().contains(needle))
        });
    let Some(last) = hits.next() else {
        answer.spoken = match (kind, scope) {
            ("find", _) => "I couldn't find that in recent sessions.",
            (_, Scope::Previous) => "I don't have a previous recorded session.",
            _ => "I don't have any completed conversation turns to summarize yet.",
        }
        .into();
        return Some(answer);
    };
    answer.session_id = last.session_id.clone();
    let mut entries = Vec::new();
    let latest = Entry {
        turn: last,
        label: "You said,",
        value: &last.input,
    };
    if kind == "find" || kind == "last_input" {
        entries.push(latest);
    } else {
        let mut work = Work::default();
        for t in turns.iter().filter(|t| t.session_id == last.session_id) {
            work.observe(t);
        }
        match kind {
            "decisions" => entries.extend(work.decisions.iter().rev().take(3).copied()),
            "open_items" => entries.extend(work.open.iter().rev().take(3).copied()),
            _ => {
                entries.extend(work.focus);
                if kind == "summary" {
                    entries.extend(work.decisions.last().copied());
                }
                entries.extend(work.open.last().copied());
                if entries.is_empty()
                    || (work.focus.is_none()
                        && entries.iter().all(|e| e.turn.turn_id != last.turn_id))
                {
                    entries.insert(0, latest);
                }
                if kind == "summary" && entries.len() == 1 {
                    entries.extend(hits.take(2).map(|t| Entry {
                        turn: t,
                        label: "Earlier you said,",
                        value: &t.input,
                    }));
                }
            }
        }
    }
    if last.session_id != sid {
        answer.spoken = format!(
            "From the session on {}. ",
            last.at.with_timezone(&chrono::Local).format("%B %-d")
        );
    } else if kind == "find" {
        answer.spoken = format!(
            "This session, at {}. ",
            last.at.with_timezone(&chrono::Local).format("%-I:%M %p")
        );
    }
    if entries.is_empty() {
        answer.spoken.push_str(if kind == "open_items" {
            "I found no explicit open items in the recent record."
        } else {
            "I found no explicit decision in the recent record."
        });
    }
    for e in entries {
        if !answer.turn_ids.contains(&e.turn.turn_id) {
            answer.turn_ids.push(e.turn.turn_id.clone());
            answer.source_seqs.push(e.turn.input_seq);
        }
        let line = format!("{} {}. ", e.label, compact(e.value));
        if !answer.spoken.contains(&line) {
            answer.spoken.push_str(&line);
        }
    }
    answer.spoken.truncate(answer.spoken.trim_end().len());
    Some(answer)
}
