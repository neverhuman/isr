//! Fast commands never interpolate recognized text into a process or a URI.
//! Exact phrases are indexed once. Only vetted actions have implementations.
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub(crate) mod acoustic;
mod admiralty;
mod audit;
mod cli;
mod evaluation;
mod local;
pub(crate) mod practice;
pub(crate) mod store;
pub(crate) mod stream;
pub(crate) use cli::{lookup, run};

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub id: &'static str,
    pub label: &'static str,
    pub phrases: &'static [&'static str],
}

pub const AUDIT: &str = "jankurai.audit";
pub const REPLY: &str = "personal.reply";
const SPECIAL: [Spec; 1] = [Spec {
    id: AUDIT,
    label: "Run Jankurai audit",
    phrases: &[
        "run a jankurai audit",
        "run the jankurai audit",
        "audit this repository",
        "run repository audit",
        "run the repository audit",
        "audit this repo",
        "run code quality audit",
        "run the code quality audit",
    ],
}];
pub fn specs() -> impl Iterator<Item = &'static Spec> {
    SPECIAL.iter().chain(local::SPECS).chain(admiralty::SPECS)
}
pub fn spec(id: &str) -> Option<&'static Spec> {
    specs().find(|s| s.id == id)
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub id: String,
    pub label: String,
    pub action: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reply: String,
    #[serde(default)]
    pub clips: Vec<store::Clip>,
}
impl Entry {
    pub fn seeded() -> Vec<Self> {
        specs()
            .map(|s| Self {
                id: s.id.into(),
                label: s.label.into(),
                action: s.id.into(),
                reply: String::new(),
                clips: Vec::new(),
            })
            .collect()
    }
    pub fn title(&self) -> &str {
        if self.action == REPLY {
            "Speak a saved reply"
        } else {
            spec(&self.action).map_or("Unknown action", |s| s.label)
        }
    }
    pub fn personal(&self) -> bool {
        self.id.starts_with("user.")
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.personal() {
            if self.id.len() != 41 || uuid::Uuid::parse_str(&self.id[5..]).is_err() {
                return Err("Invalid personal ID".into());
            }
            if self.action == REPLY {
                if self.reply.trim().is_empty()
                    || self.reply.len() > 320
                    || self.reply.chars().any(char::is_control)
                {
                    return Err("Supply a short spoken reply (320 bytes maximum)".into());
                }
            } else if spec(&self.action).is_none() || !self.reply.is_empty() {
                return Err("Choose a listed action".into());
            }
        } else if spec(&self.id).is_none_or(|s| s.id != self.action || s.label != self.label)
            || !self.reply.is_empty()
        {
            return Err("Unknown or modified built-in command".into());
        }
        let key = normalize(&self.label);
        if self.label.chars().any(char::is_control)
            || self.label.len() > 120
            || key.is_empty()
            || key.split_whitespace().count() > 18
        {
            return Err("Choose a short phrase, up to 18 words".into());
        }
        if self.personal()
            && (control(&key).is_some()
                || isr_tools::match_reflex(&key).is_some()
                || key.starts_with("draft work for ")
                || key.starts_with("edit personality")
                || key.starts_with("edit mission"))
        {
            return Err("That phrase is reserved for ISR controls".into());
        }
        Ok(())
    }
}

// Whole phrases only. Retain meaningful separators between commands, and
// reject multiple requests instead of finding an action in a longer sentence.
pub fn normalize(text: &str) -> String {
    if text.len() > 512 || text.contains(['\r', '\n', ';', '|']) {
        return String::new();
    }
    let text = text
        .trim()
        .trim_end_matches(['?', '.', '!'])
        .to_lowercase()
        .replace(['’', '\''], "")
        .replace(['-', ','], " ");
    let joined = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let v = joined.strip_prefix("jarvis ").unwrap_or(&joined);
    let v = v.strip_prefix("please ").unwrap_or(v);
    v.strip_suffix(" please").unwrap_or(v).to_owned()
}

pub fn control(key: &str) -> Option<bool> {
    match key {
        "add new command"
        | "add a command"
        | "add a new command"
        | "create a command"
        | "teach a new command" => Some(true),
        "show commands"
        | "show my commands"
        | "list voice commands"
        | "open commands"
        | "train commands" => Some(false),
        _ => None,
    }
}

#[derive(Default)]
pub struct Index(HashMap<String, usize>);
impl Index {
    pub fn build(entries: &[Entry]) -> Result<Self, String> {
        let mut out = Self::default();
        for (i, e) in entries.iter().enumerate() {
            e.validate()?;
            let aliases = spec(&e.id).map_or(&[][..], |s| s.phrases);
            for phrase in std::iter::once(e.label.as_str()).chain(aliases.iter().copied()) {
                let key = normalize(phrase);
                if key.is_empty()
                    || control(&key).is_some()
                    || out.0.insert(key, i).is_some_and(|old| old != i)
                {
                    return Err("Ambiguous phrase. Choose a distinct command.".into());
                }
            }
        }
        Ok(out)
    }
    pub(crate) fn has_continuation(&self, key: &str) -> bool {
        self.0
            .keys()
            .any(|s| s.strip_prefix(key).is_some_and(|t| t.starts_with(' ')))
    }
    pub fn find(&self, key: &str) -> Option<usize> {
        self.0.get(key).copied()
    }
}

pub fn answer(e: &Entry, confirmed: bool) -> Result<String, String> {
    e.validate()?;
    let id = e.action.as_str();
    match id {
        AUDIT if !confirmed => Err("Confirm the repository audit in the Commands tab.".into()),
        AUDIT => audit::execute(),
        REPLY => Ok(e.reply.clone()),
        _ if admiralty::SPECS.iter().any(|s| s.id == id) => admiralty::answer(id),
        _ => local::answer(id),
    }
}
