use super::Program;
use std::collections::{HashMap, HashSet};

pub(super) fn normalize(raw: &str) -> Option<String> {
    if raw.len() > 384 || raw.contains(['\n', '\r', '"', '“', '”']) {
        return None;
    }
    let mut s = String::new();
    let mut space = false;
    let input = raw.trim().trim_end_matches(['.', '?', '!']);
    if input.starts_with(['\'', '‘', '’']) || input.ends_with(['\'', '’']) {
        return None;
    }
    for ch in input.chars() {
        if ch.is_whitespace() {
            space = !s.is_empty();
            continue;
        }
        if matches!(ch, '\'' | '’') {
            continue;
        }
        if !ch.is_alphanumeric() && !matches!(ch, '-' | '_') {
            return None;
        }
        if space {
            s.push(' ');
            space = false;
        }
        s.extend(ch.to_lowercase());
    }
    (!s.is_empty() && s.split_whitespace().count() <= 32).then_some(s)
}

pub(super) fn safe_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && !s.starts_with('.')
        && !s.contains("..")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

pub(super) fn reserved(s: &str) -> bool {
    s.split_whitespace().any(|word| {
        matches!(
            word,
            "stop"
                | "undo"
                | "redo"
                | "cancel"
                | "abort"
                | "mute"
                | "unmute"
                | "pause"
                | "quiet"
                | "silence"
                | "private"
                | "privacy"
                | "save"
                | "edit"
                | "apply"
                | "approve"
                | "confirm"
                | "reject"
                | "deny"
                | "deploy"
                | "merge"
                | "publish"
                | "send"
                | "delete"
                | "remove"
                | "erase"
                | "reset"
                | "reboot"
                | "restart"
                | "shutdown"
                | "shut"
                | "disable"
                | "enable"
                | "switch"
                | "off"
                | "discard"
                | "execute"
                | "launch"
                | "run"
                | "install"
                | "restore"
                | "buy"
                | "pay"
                | "grant"
                | "revoke"
                | "write"
                | "say"
        )
    }) || matches!(
        s,
        "yes" | "no" | "hands off" | "hold on" | "new project" | "start over"
    )
}

fn complex(s: &str) -> bool {
    s.split_whitespace().any(|w| {
        matches!(
            w,
            "why"
                | "howcome"
                | "if"
                | "then"
                | "and"
                | "or"
                | "but"
                | "unless"
                | "except"
                | "instead"
                | "dont"
                | "doesnt"
                | "not"
                | "cannot"
                | "couldnt"
                | "never"
                | "no"
                | "without"
                | "isnt"
                | "cant"
                | "wont"
                | "wouldnt"
                | "shouldnt"
                | "yesterday"
                | "tomorrow"
                | "last"
                | "history"
                | "previous"
                | "before"
                | "after"
                | "since"
                | "ago"
                | "changed"
                | "explain"
                | "compared"
                | "compare"
                | "average"
                | "spike"
                | "reduce"
                | "lower"
                | "high"
                | "increase"
                | "higher"
                | "did"
                | "was"
                | "were"
                | "would"
                | "should"
                | "it"
                | "that"
                | "those"
        )
    })
}

// Sparse token cosine. New content in a query can qualify it for context,
// never for the automatic band. Numerals and targets remain distinct.
fn similarity(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.;
    }
    let left = a.split_whitespace().collect::<HashSet<_>>();
    let right = b.split_whitespace().collect::<HashSet<_>>();
    left.intersection(&right).count() as f32 / ((left.len() * right.len()) as f32).sqrt()
}

#[derive(Debug, Clone, Default)]
pub(super) struct Index {
    exact: HashMap<String, usize>,
    slots: HashMap<String, usize>,
    negative: HashMap<String, usize>,
    postings: HashMap<String, Vec<usize>>,
}
pub(super) struct Found {
    pub index: usize,
    pub project: Option<String>,
    pub score: f32,
    pub margin: f32,
    pub abstain: Option<&'static str>,
}

fn prefixes(s: &str) -> impl Iterator<Item = (&str, &str)> {
    s.match_indices(' ')
        .map(move |(i, _)| (&s[..i], &s[i + 1..]))
}

impl Index {
    pub(super) fn occupied(&self, phrase: &str) -> bool {
        self.exact.contains_key(phrase)
            || self.negative.contains_key(phrase)
            || self.slots.contains_key(phrase)
            || prefixes(phrase).any(|(p, _)| self.slots.contains_key(p))
    }

    pub fn insert(&mut self, programs: &[Program], card: &Program, n: usize) -> Result<(), String> {
        if card.negatives.iter().any(|p| {
            self.exact.contains_key(p) || card.exact.contains(p) || card.examples.contains(p)
        }) {
            return Err(format!(
                "positive and negative phrase collision in {}",
                card.id
            ));
        }
        for phrase in card.exact.iter().chain(&card.examples).chain(&card.slots) {
            if reserved(phrase) || crate::match_reflex(phrase).is_some() {
                return Err(format!("{} conflicts with kernel: {phrase}", card.id));
            }
            let existing = self
                .exact
                .get(phrase)
                .or_else(|| self.negative.get(phrase))
                .or_else(|| self.slots.get(phrase))
                .or_else(|| prefixes(phrase).find_map(|(p, _)| self.slots.get(p)));
            if let Some(i) = existing {
                return Err(format!(
                    "phrase collision: {} and {} ({phrase})",
                    programs[*i].id, card.id
                ));
            }
        }
        for prefix in &card.slots {
            if prefixes(prefix).any(|(p, _)| card.slots.iter().any(|x| x == p)) {
                return Err(format!("overlapping slots in {}", card.id));
            }
            let key = format!("{prefix} ");
            if let Some((_, i)) = self
                .exact
                .iter()
                .chain(&self.slots)
                .find(|(s, _)| s.starts_with(&key))
            {
                return Err(format!(
                    "slot collision: {} and {}",
                    programs[*i].id, card.id
                ));
            }
        }
        for p in &card.slots {
            self.slots.insert(p.clone(), n);
        }
        for p in &card.negatives {
            self.negative.insert(p.clone(), n);
        }
        for p in card.exact.iter().chain(&card.examples) {
            self.exact.insert(p.clone(), n);
            for word in p.split_whitespace() {
                let posting = self.postings.entry(word.to_owned()).or_default();
                if posting.last() != Some(&n) {
                    posting.push(n);
                }
            }
        }
        Ok(())
    }

    pub fn lookup(
        &self,
        programs: &[Program],
        s: &str,
        resolve: impl Fn(&str) -> Option<String>,
    ) -> Option<Found> {
        let mut project = None;
        let mut conflict = false;
        let (index, score, margin) =
            if let Some(i) = self.exact.get(s).or_else(|| self.negative.get(s)) {
                (*i, 1., 1.)
            } else if let Some((i, alias)) =
                prefixes(s).find_map(|(prefix, alias)| self.slots.get(prefix).map(|i| (*i, alias)))
            {
                let id = resolve(alias)?;
                if !safe_id(&id) {
                    return None;
                }
                project = Some(id);
                (i, 1., 1.)
            } else {
                let (i, score, margin, extra) = self.score(programs, s)?;
                conflict = extra;
                (i, score, margin)
            };
        let c = &programs[index];
        if project.is_none() && !c.slots.is_empty() {
            return None;
        }
        let abstain = if self.negative.contains_key(s)
            || complex(s)
            || c.veto.iter().any(|v| s.split_whitespace().any(|x| x == v))
        {
            Some("veto")
        } else if conflict || score < c.min_score || margin < c.min_margin {
            Some("weak or ambiguous match")
        } else if c.negatives.iter().any(|n| score - similarity(n, s) < 0.15) {
            Some("hard negative")
        } else {
            None
        };
        Some(Found {
            index,
            project,
            score,
            margin,
            abstain,
        })
    }

    fn score(&self, programs: &[Program], s: &str) -> Option<(usize, f32, f32, bool)> {
        let mut indices = Vec::new();
        for word in s.split_whitespace() {
            if let Some(ids) = self.postings.get(word) {
                if ids.len() > 128 || indices.len() + ids.len() > 512 {
                    return None;
                }
                indices.extend_from_slice(ids);
            }
        }
        indices.sort_unstable();
        indices.dedup();
        let mut best = 0.;
        let mut second = 0.;
        let mut winner = None;
        for index in indices {
            let card = &programs[index];
            let Some((example, value)) = card
                .examples
                .iter()
                .chain(&card.exact)
                .map(|e| (e, similarity(s, e)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
            else {
                continue;
            };
            if value > best {
                second = best;
                best = value;
                winner = Some((index, example));
            } else if value > second {
                second = value;
            }
        }
        let (i, phrase) = winner?;
        if best < 0.78 {
            return None;
        }
        // Keep target, number and order intact. A high overlap alone
        // cannot authorize dropping a target or inverting a relation.
        let content = |w: &&str| !matches!(*w, "please" | "now" | "right");
        let extra = !s
            .split_whitespace()
            .filter(content)
            .eq(phrase.split_whitespace().filter(content));
        Some((i, best, best - second, extra))
    }
}
