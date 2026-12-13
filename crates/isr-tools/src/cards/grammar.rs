//! `isr.instant/v1` phrase grammar parser, bounded literal expansion (S0),
//! and typed-slot token trie matcher (S1).
//!
//! Grammar syntax:
//! - literals: `show blockers`
//! - `[optional]` word/group: `[set] [a] timer [for] {duration}`
//! - `(a|b)` alternation: `(show|list) blockers`
//! - typed slots: `{duration}`, `{number}`, `{ordinal}`, `{timeframe}`,
//!   `{setting}`, `{project}`, `{host}`, `{pr}`, `{name:tail}`

use std::collections::{BTreeMap, HashMap};

use super::normalize;

pub const MAX_LITERAL_EXPANSIONS: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SlotKind {
    Duration,
    Number,
    Ordinal,
    Timeframe,
    Setting,
    Entity(String),
    Tail(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PatternToken {
    Literal(String),
    Slot { name: String, kind: SlotKind },
}

#[derive(Debug, Clone, PartialEq)]
pub struct SlotValue {
    pub raw: String,
    pub canonical: String,
    pub numeric: Option<f64>,
    pub spoken: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledPattern {
    pub tokens: Vec<PatternToken>,
    pub has_slots: bool,
}

/// Expand `[optional]` and `(a|b)` expressions into concrete token sequences
/// (capped at `MAX_LITERAL_EXPANSIONS`).
pub fn parse_phrase_patterns(raw: &str) -> Result<Vec<CompiledPattern>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 384 {
        return Err("empty or oversized instant phrase".into());
    }
    let groups = tokenize_grammar(trimmed)?;
    let mut sequences: Vec<Vec<PatternToken>> = vec![Vec::new()];
    for group in groups {
        match group {
            GrammarItem::Token(tok) => {
                for seq in &mut sequences {
                    seq.push(tok.clone());
                }
            }
            GrammarItem::Optional(inner) => {
                let mut next = Vec::with_capacity(sequences.len() * 2);
                for seq in sequences {
                    next.push(seq.clone());
                    let mut with = seq;
                    with.extend(inner.iter().cloned());
                    next.push(with);
                    if next.len() > MAX_LITERAL_EXPANSIONS {
                        return Err("phrase expansion exceeds 64-variant cap".into());
                    }
                }
                sequences = next;
            }
            GrammarItem::Alt(choices) => {
                let mut next = Vec::with_capacity(sequences.len() * choices.len());
                for seq in sequences {
                    for choice in &choices {
                        let mut branch = seq.clone();
                        branch.extend(choice.iter().cloned());
                        next.push(branch);
                        if next.len() > MAX_LITERAL_EXPANSIONS {
                            return Err("phrase alternation exceeds 64-variant cap".into());
                        }
                    }
                }
                sequences = next;
            }
        }
    }

    let mut out = Vec::new();
    for seq in sequences {
        if seq.is_empty() {
            continue;
        }
        let mut tail_seen = false;
        let mut has_slots = false;
        for (idx, tok) in seq.iter().enumerate() {
            if let PatternToken::Slot { kind, .. } = tok {
                has_slots = true;
                if matches!(kind, SlotKind::Tail(_)) {
                    if tail_seen || idx + 1 != seq.len() {
                        return Err("tail slot must appear at the end of a phrase".into());
                    }
                    tail_seen = true;
                }
            }
        }
        out.push(CompiledPattern {
            tokens: seq,
            has_slots,
        });
    }
    if out.is_empty() {
        return Err("phrase expands to empty sequence".into());
    }
    Ok(out)
}

#[derive(Debug, Clone)]
enum GrammarItem {
    Token(PatternToken),
    Optional(Vec<PatternToken>),
    Alt(Vec<Vec<PatternToken>>),
}

fn tokenize_grammar(input: &str) -> Result<Vec<GrammarItem>, String> {
    let mut items = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        match bytes[i] {
            b'[' => {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() && bytes[end] != b']' {
                    end += 1;
                }
                if end >= bytes.len() {
                    return Err("unclosed '[' in phrase grammar".into());
                }
                let inner = parse_flat_tokens(&input[start..end])?;
                if inner.is_empty() {
                    return Err("empty optional group in phrase grammar".into());
                }
                items.push(GrammarItem::Optional(inner));
                i = end + 1;
            }
            b'(' => {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() && bytes[end] != b')' {
                    end += 1;
                }
                if end >= bytes.len() {
                    return Err("unclosed '(' in phrase grammar".into());
                }
                let mut choices = Vec::new();
                for part in input[start..end].split('|') {
                    let parsed = parse_flat_tokens(part)?;
                    if parsed.is_empty() {
                        return Err("empty alternation branch".into());
                    }
                    choices.push(parsed);
                }
                if choices.len() < 2 {
                    return Err("alternation needs at least two branches".into());
                }
                items.push(GrammarItem::Alt(choices));
                i = end + 1;
            }
            b'{' => {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() && bytes[end] != b'}' {
                    end += 1;
                }
                if end >= bytes.len() {
                    return Err("unclosed '{' slot in phrase grammar".into());
                }
                items.push(GrammarItem::Token(parse_slot(&input[start..end])?));
                i = end + 1;
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && !bytes[i].is_ascii_whitespace()
                    && !matches!(bytes[i], b'[' | b']' | b'(' | b')' | b'{' | b'}')
                {
                    i += 1;
                }
                let word = normalize(&input[start..i]).ok_or("invalid literal word in phrase")?;
                for part in word.split_whitespace() {
                    items.push(GrammarItem::Token(PatternToken::Literal(part.to_owned())));
                }
            }
        }
    }
    Ok(items)
}

fn parse_flat_tokens(segment: &str) -> Result<Vec<PatternToken>, String> {
    let mut out = Vec::new();
    for item in tokenize_grammar(segment)? {
        match item {
            GrammarItem::Token(tok) => out.push(tok),
            _ => return Err("nested grammar groups are not supported".into()),
        }
    }
    Ok(out)
}

fn parse_slot(raw: &str) -> Result<PatternToken, String> {
    let raw = raw.trim();
    if let Some((name, spec)) = raw.split_once(':') {
        let name = name.trim();
        let spec = spec.trim();
        if !super::router::safe_id(name) {
            return Err("invalid slot name".into());
        }
        let kind = match spec {
            "tail" => SlotKind::Tail(name.to_owned()),
            "duration" => SlotKind::Duration,
            "number" => SlotKind::Number,
            "ordinal" => SlotKind::Ordinal,
            "timeframe" => SlotKind::Timeframe,
            "setting" => SlotKind::Setting,
            other if super::router::safe_id(other) => SlotKind::Entity(other.to_owned()),
            _ => return Err("unsupported slot type".into()),
        };
        return Ok(PatternToken::Slot {
            name: name.to_owned(),
            kind,
        });
    }
    if !super::router::safe_id(raw) {
        return Err("invalid slot name".into());
    }
    let kind = match raw {
        "duration" => SlotKind::Duration,
        "number" => SlotKind::Number,
        "ordinal" => SlotKind::Ordinal,
        "timeframe" => SlotKind::Timeframe,
        "setting" => SlotKind::Setting,
        other => SlotKind::Entity(other.to_owned()),
    };
    Ok(PatternToken::Slot {
        name: raw.to_owned(),
        kind,
    })
}

/// Match a single typed slot starting at `words[pos]`, returning `(consumed_words, SlotValue)`.
pub fn match_slot(
    kind: &SlotKind,
    words: &[&str],
    pos: usize,
    resolve_entity: &impl Fn(&str, &str) -> Option<String>,
) -> Option<(usize, SlotValue)> {
    if pos >= words.len() {
        return None;
    }
    match kind {
        SlotKind::Duration => parse_duration_at(words, pos),
        SlotKind::Number => parse_number_word(words[pos]).map(|n| {
            (
                1,
                SlotValue {
                    raw: words[pos].to_owned(),
                    canonical: n.to_string(),
                    numeric: Some(n),
                    spoken: Some(words[pos].to_owned()),
                },
            )
        }),
        SlotKind::Ordinal => parse_ordinal_word(words[pos]).map(|ord| {
            (
                1,
                SlotValue {
                    raw: words[pos].to_owned(),
                    canonical: ord.to_string(),
                    numeric: Some(ord as f64),
                    spoken: Some(words[pos].to_owned()),
                },
            )
        }),
        SlotKind::Timeframe => parse_timeframe_at(words, pos),
        SlotKind::Setting => {
            let raw = words[pos];
            (raw.len() >= 2 && raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')).then(
                || {
                    (
                        1,
                        SlotValue {
                            raw: raw.to_owned(),
                            canonical: raw.to_owned(),
                            numeric: None,
                            spoken: Some(raw.to_owned()),
                        },
                    )
                },
            )
        }
        SlotKind::Entity(entity_kind) => {
            // Try longest matching span up to 3 words.
            let max_span = (words.len() - pos).min(3);
            for span in (1..=max_span).rev() {
                let phrase = words[pos..pos + span].join(" ");
                if let Some(resolved) = resolve_entity(entity_kind, &phrase) {
                    return Some((
                        span,
                        SlotValue {
                            raw: phrase,
                            canonical: resolved,
                            numeric: None,
                            spoken: None,
                        },
                    ));
                }
            }
            None
        }
        SlotKind::Tail(_) => {
            let text = words[pos..].join(" ");
            (!text.is_empty()).then(|| {
                (
                    words.len() - pos,
                    SlotValue {
                        raw: text.clone(),
                        canonical: text.clone(),
                        numeric: None,
                        spoken: Some(text),
                    },
                )
            })
        }
    }
}

fn parse_number_word(w: &str) -> Option<f64> {
    if let Ok(v) = w.parse::<f64>() {
        return v.is_finite().then_some(v);
    }
    let val = match w {
        "zero" => 0,
        "one" | "a" | "an" => 1,
        "two" => 2,
        "three" => 3,
        "four" => 4,
        "five" => 5,
        "six" => 6,
        "seven" => 7,
        "eight" => 8,
        "nine" => 9,
        "ten" => 10,
        "eleven" => 11,
        "twelve" => 12,
        "fifteen" => 15,
        "twenty" => 20,
        "thirty" => 30,
        "forty" => 40,
        "forty-five" => 45,
        "fifty" => 50,
        "sixty" => 60,
        "ninety" => 90,
        _ => return None,
    };
    Some(val as f64)
}

fn parse_ordinal_word(w: &str) -> Option<u32> {
    match w {
        "first" | "1st" => Some(1),
        "second" | "2nd" => Some(2),
        "third" | "3rd" => Some(3),
        "fourth" | "4th" => Some(4),
        "fifth" | "5th" => Some(5),
        "sixth" | "6th" => Some(6),
        "seventh" | "7th" => Some(7),
        "eighth" | "8th" => Some(8),
        "ninth" | "9th" => Some(9),
        "tenth" | "10th" => Some(10),
        _ => None,
    }
}

fn parse_duration_at(words: &[&str], pos: usize) -> Option<(usize, SlotValue)> {
    // Compact form like "5m", "30s", "2h"
    let first = words[pos];
    if first.len() >= 2 {
        let (num_part, unit_part) = first.split_at(first.len() - 1);
        if let Ok(n) = num_part.parse::<u64>() {
            let mult = match unit_part {
                "s" => Some((1u64, "seconds")),
                "m" => Some((60u64, "minutes")),
                "h" => Some((3600u64, "hours")),
                _ => None,
            };
            if let Some((m, unit_name)) = mult {
                let secs = n.saturating_mul(m);
                return Some((
                    1,
                    SlotValue {
                        raw: first.to_owned(),
                        canonical: secs.to_string(),
                        numeric: Some(secs as f64),
                        spoken: Some(format!("{n} {unit_name}")),
                    },
                ));
            }
        }
    }
    // Two-word form: "<number> <unit>"
    if pos + 1 < words.len() {
        if let Some(n) = parse_number_word(first) {
            if n > 0.0 {
                let mult = match words[pos + 1] {
                    "second" | "seconds" | "sec" | "secs" => Some((1.0, "seconds")),
                    "minute" | "minutes" | "min" | "mins" => Some((60.0, "minutes")),
                    "hour" | "hours" | "hr" | "hrs" => Some((3600.0, "hours")),
                    _ => None,
                };
                if let Some((m, unit_name)) = mult {
                    let secs = (n * m).round() as u64;
                    let raw = format!("{} {}", words[pos], words[pos + 1]);
                    return Some((
                        2,
                        SlotValue {
                            raw,
                            canonical: secs.to_string(),
                            numeric: Some(secs as f64),
                            spoken: Some(format!("{} {unit_name}", n as u64)),
                        },
                    ));
                }
            }
        }
    }
    None
}

fn parse_timeframe_at(words: &[&str], pos: usize) -> Option<(usize, SlotValue)> {
    let single = match words[pos] {
        "yesterday" => Some("yesterday"),
        "today" => Some("today"),
        "earlier" => Some("earlier"),
        _ => None,
    };
    if let Some(tag) = single {
        return Some((
            1,
            SlotValue {
                raw: words[pos].to_owned(),
                canonical: tag.to_owned(),
                numeric: None,
                spoken: Some(tag.to_owned()),
            },
        ));
    }
    if pos + 1 < words.len() {
        let pair = format!("{} {}", words[pos], words[pos + 1]);
        if matches!(
            pair.as_str(),
            "last hour" | "last week" | "last day" | "this morning" | "this week" | "past hour"
        ) {
            return Some((
                2,
                SlotValue {
                    raw: pair.clone(),
                    canonical: pair.clone(),
                    numeric: None,
                    spoken: Some(pair),
                },
            ));
        }
    }
    if pos + 2 < words.len() && words[pos + 2] == "ago" {
        if let Some((2, dur)) = parse_duration_at(words, pos) {
            let raw = format!("{} ago", dur.raw);
            return Some((
                3,
                SlotValue {
                    raw,
                    canonical: format!("-{}s", dur.canonical),
                    numeric: dur.numeric.map(|v| -v),
                    spoken: dur.spoken.map(|s| format!("{s} ago")),
                },
            ));
        }
    }
    None
}

/// Token + typed-slot trie for sub-50 µs S1 lookup across 5,000+ rows.
#[derive(Debug, Default, Clone)]
pub struct GrammarTrie {
    root: TrieNode,
}

#[derive(Debug, Default, Clone)]
struct TrieNode {
    literals: HashMap<String, TrieNode>,
    slots: Vec<(String, SlotKind, TrieNode)>,
    terminals: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct TrieHit {
    pub row_index: usize,
    pub matched_tokens: usize,
    pub slots: BTreeMap<String, SlotValue>,
}

impl GrammarTrie {
    pub fn insert(&mut self, pattern: &[PatternToken], row_index: usize) {
        let mut node = &mut self.root;
        for tok in pattern {
            node = match tok {
                PatternToken::Literal(w) => node.literals.entry(w.clone()).or_default(),
                PatternToken::Slot { name, kind } => {
                    if let Some(idx) = node
                        .slots
                        .iter()
                        .position(|(n, k, _)| n == name && k == kind)
                    {
                        &mut node.slots[idx].2
                    } else {
                        node.slots
                            .push((name.clone(), kind.clone(), TrieNode::default()));
                        &mut node.slots.last_mut().expect("pushed").2
                    }
                }
            };
        }
        if !node.terminals.contains(&row_index) {
            node.terminals.push(row_index);
        }
    }

    pub fn lookup(
        &self,
        words: &[&str],
        resolve_entity: &impl Fn(&str, &str) -> Option<String>,
    ) -> Vec<TrieHit> {
        let mut out = Vec::new();
        let mut slots = BTreeMap::new();
        walk(&self.root, words, 0, resolve_entity, &mut slots, &mut out);
        out
    }

    /// True when `words` is a strict prefix of at least one longer pattern in the trie.
    pub fn has_longer_extension(&self, words: &[&str]) -> bool {
        let mut node = &self.root;
        for &w in words {
            let Some(next) = node.literals.get(w) else {
                return false;
            };
            node = next;
        }
        !node.literals.is_empty() || !node.slots.is_empty()
    }
}

fn walk(
    node: &TrieNode,
    words: &[&str],
    pos: usize,
    resolve_entity: &impl Fn(&str, &str) -> Option<String>,
    slots: &mut BTreeMap<String, SlotValue>,
    out: &mut Vec<TrieHit>,
) {
    if pos == words.len() {
        for &row_index in &node.terminals {
            out.push(TrieHit {
                row_index,
                matched_tokens: words.len(),
                slots: slots.clone(),
            });
        }
        return;
    }
    if let Some(child) = node.literals.get(words[pos]) {
        walk(child, words, pos + 1, resolve_entity, slots, out);
    }
    for (name, kind, child) in &node.slots {
        if let Some((consumed, val)) = match_slot(kind, words, pos, resolve_entity) {
            let prev = slots.insert(name.clone(), val);
            walk(child, words, pos + consumed, resolve_entity, slots, out);
            match prev {
                Some(old) => {
                    slots.insert(name.clone(), old);
                }
                None => {
                    slots.remove(name);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_optionals_alternations_and_extracts_typed_slots() {
        let patterns =
            parse_phrase_patterns("[set] [a] timer [for] {duration} [called {name:tail}]")
                .expect("parse grammar");
        assert!(patterns.len() >= 8);

        let mut trie = GrammarTrie::default();
        for p in &patterns {
            trie.insert(&p.tokens, 42);
        }
        let words: Vec<&str> = "set a timer for 5 minutes called tea check"
            .split_whitespace()
            .collect();
        let hits = trie.lookup(&words, &|_, _| None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].row_index, 42);
        assert_eq!(hits[0].slots["duration"].canonical, "300");
        assert_eq!(hits[0].slots["name"].canonical, "tea check");
    }
}
