//! Local owner review of mined, single-leaf FAQs. Only explicit independent
//! comparisons count. A fresh file load always starts the candidate in shadow.
use super::{normalize, Catalog, Decision, Status};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;

pub const CANARY_INITIAL_RATE: f32 = 0.05;
pub const CANARY_DECAYED_RATE: f32 = 0.01;
pub const CANARY_DECAY_THRESHOLD: u32 = 1_000;

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ReviewRecord {
    pub id: String,
    pub status: String,
    pub shadow_comparisons: u32,
    pub wording_matches: u32,
    pub distinct_values: usize,
    pub canary_clean_audits: u32,
    pub consecutive_misses: u8,
    pub approved_by_owner: bool,
}

impl ReviewRecord {
    /// Canary audit rate stays at 5% and decays to 1% only after 1,000 clean audits (N3 / U2-b).
    pub fn canary_audit_rate(&self) -> f32 {
        if self.canary_clean_audits >= CANARY_DECAY_THRESHOLD {
            CANARY_DECAYED_RATE
        } else {
            CANARY_INITIAL_RATE
        }
    }
}

/// Persistent owner-review & canary-audit ledger (`$ISR_DATA_DIR/answers/review-state.json`).
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ReviewLedger {
    pub records: BTreeMap<String, ReviewRecord>,
}

impl ReviewLedger {
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(Self::default());
        }
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        serde_json::from_slice(&bytes).map_err(|e| e.to_string())
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        let mut opts = fs::OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp).map_err(|e| e.to_string())?;
        f.write_all(&bytes).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
        fs::rename(tmp, path).map_err(|e| e.to_string())
    }

    /// Record a canary audit outcome; any disagreement demotes immediately.
    pub fn record_canary_audit(&mut self, id: &str, agreed: bool) -> bool {
        let rec = self
            .records
            .entry(id.to_owned())
            .or_insert_with(|| ReviewRecord {
                id: id.to_owned(),
                status: "active".into(),
                ..Default::default()
            });
        if agreed {
            rec.canary_clean_audits = rec.canary_clean_audits.saturating_add(1);
            true
        } else {
            rec.status = "quarantined".into();
            rec.canary_clean_audits = 0;
            rec.approved_by_owner = false;
            false
        }
    }

    /// Record a required-read miss; the third consecutive miss demotes the program.
    pub fn record_required_miss(&mut self, id: &str) -> bool {
        let rec = self
            .records
            .entry(id.to_owned())
            .or_insert_with(|| ReviewRecord {
                id: id.to_owned(),
                status: "active".into(),
                ..Default::default()
            });
        rec.consecutive_misses = rec.consecutive_misses.saturating_add(1);
        if rec.consecutive_misses >= 3 {
            rec.status = "quarantined".into();
            rec.approved_by_owner = false;
            true
        } else {
            false
        }
    }
}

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

    /// Snapshot every compiled answer program for CLI/Studio review workflows.
    pub fn review_summary(&self) -> Vec<ReviewRecord> {
        self.programs
            .iter()
            .map(|p| ReviewRecord {
                id: p.id.clone(),
                status: match p.status {
                    Status::Shadow => "shadow",
                    Status::Active => "active",
                    Status::Quarantined => "quarantined",
                }
                .into(),
                shadow_comparisons: p.comparisons.total,
                wording_matches: p.comparisons.wording,
                distinct_values: p.comparisons.distinct.len(),
                canary_clean_audits: 0,
                consecutive_misses: p.misses,
                approved_by_owner: p.status == Status::Active,
            })
            .collect()
    }

    pub fn demote_program(&mut self, id: &str) -> Result<(), String> {
        let &i = self.ids.get(id).ok_or("unknown answer")?;
        self.programs[i].status = Status::Quarantined;
        self.programs[i].pending = None;
        Ok(())
    }
}

#[cfg(test)]
mod review_ledger_tests {
    use super::*;

    #[test]
    fn canary_rate_decays_only_after_1000_clean_audits_and_demotes_on_disagreement_or_third_miss() {
        let mut ledger = ReviewLedger::default();
        for _ in 0..999 {
            assert!(ledger.record_canary_audit("faq.a", true));
        }
        assert!((ledger.records["faq.a"].canary_audit_rate() - 0.05).abs() < 1e-6);
        assert!(ledger.record_canary_audit("faq.a", true));
        assert!((ledger.records["faq.a"].canary_audit_rate() - 0.01).abs() < 1e-6);

        // Single disagreement demotes immediately
        assert!(!ledger.record_canary_audit("faq.a", false));
        assert_eq!(ledger.records["faq.a"].status, "quarantined");
        assert!((ledger.records["faq.a"].canary_audit_rate() - 0.05).abs() < 1e-6);

        // Third consecutive required-read miss demotes
        assert!(!ledger.record_required_miss("faq.b"));
        assert!(!ledger.record_required_miss("faq.b"));
        assert!(ledger.record_required_miss("faq.b"));
        assert_eq!(ledger.records["faq.b"].status, "quarantined");
    }
}
