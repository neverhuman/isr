//! Local owner review of mined, single-leaf FAQs. Only explicit independent
//! comparisons count. A fresh file load always starts the candidate in shadow.
use super::{normalize, Catalog, Decision, Status};
use serde_json::Value;
use std::collections::HashSet;

#[derive(Debug, Default, Clone)]
pub(super) struct Comparisons {
    total: u32,
    wording: u32,
    distinct: HashSet<String>,
}

impl Catalog {
    /// Consume one pending shadow observation and compare it with an
    /// independent, typed reading. Legacy positive feedback cannot count.
    pub fn compare_shadow(
        &mut self,
        id: &str,
        input: &str,
        expected: &Value,
        equivalent: bool,
    ) -> bool {
        let Some(&i) = self.ids.get(id) else {
            return false;
        };
        let card = &mut self.programs[i];
        if !id.starts_with("faq.mined.")
            || card.status != Status::Shadow
            || card.paths(None).len() != 1
            || card.pending.as_ref().map(|p| &p.0) != normalize(input).as_ref()
        {
            return false;
        }
        let Some((_, digest)) = card.pending.take() else {
            return false;
        };
        let matches = serde_json::to_vec(&[expected])
            .is_ok_and(|bytes| isr_core::sha256_hex(&bytes) == digest);
        if expected.is_null() || !matches {
            card.status = Status::Quarantined;
            card.comparisons = Default::default();
            return false;
        }
        let sample = &mut card.comparisons;
        if sample.total == u32::MAX {
            return false;
        }
        sample.total += 1;
        sample.wording += u32::from(equivalent);
        if sample.distinct.len() < 3 {
            sample.distinct.insert(digest);
        }
        true
    }

    /// Owner-only library boundary. Never exposed to MCP or to model output.
    /// Replay negative probes and mutate the live leaf before activation.
    pub fn approve_mined(&mut self, id: &str) -> Result<(), String> {
        let &i = self.ids.get(id).ok_or("unknown answer")?;
        let card = &self.programs[i];
        let sample = &card.comparisons;
        if !id.starts_with("faq.mined.")
            || card.status != Status::Shadow
            || card.exact.len() != 1
            || !card.examples.is_empty()
            || !card.slots.is_empty()
            || sample.total < 20
            || sample.distinct.len() < 3
            || u64::from(sample.wording) * 100 < 95 * u64::from(sample.total)
            || card
                .negatives
                .iter()
                .take(card.initial_negatives)
                .collect::<HashSet<_>>()
                .len()
                < 20
        {
            return Err("insufficient shadow or negative evidence".into());
        }
        let mut replay = self.clone();
        replay.programs[i].status = Status::Active;
        for negative in &card.negatives {
            if matches!(
                replay.route(negative, |_| None, |_| Some((Value::from(17), 0))),
                Decision::Hit { .. }
            ) {
                return Err("negative probe fired".into());
            }
        }
        let query = &card.exact[0];
        for value in [17, 23, 31] {
            let Decision::Hit { id: hit, text, .. } =
                replay.route(query, |_| None, |_| Some((Value::from(value), 0)))
            else {
                return Err("positive replay failed".into());
            };
            let numbers: Vec<_> = text
                .split(|c: char| !c.is_ascii_digit())
                .filter(|s| !s.is_empty())
                .collect();
            if hit != id || numbers != [value.to_string()] {
                return Err("mutation failed".into());
            }
        }
        for reading in [None, Some((Value::from(17), u64::MAX))] {
            if matches!(
                replay.route(query, |_| None, |_| reading.clone()),
                Decision::Hit { .. }
            ) {
                return Err("missing or stale state fired".into());
            }
        }
        self.programs[i].pending = None;
        self.programs[i].status = Status::Active;
        Ok(())
    }
}
