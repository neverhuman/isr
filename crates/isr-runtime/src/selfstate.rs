//! Coalesced `self/*` telemetry publisher (N0 / U2.1).
//!
//! Keeps RAM leaves fresh on every sample (including `host/power/*` migration
//! aliases) while coalescing Tape persistence with a 30 s ceiling and numeric
//! deadband so high-frequency process telemetry never floods The Tape.
//! Never infers system watts from process CPU load.

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use isr_core::{AttentionLevel, TapePayload};
use isr_state::{LeafPersistence, StateLeaf, WorldStateTree};
use serde_json::{json, Value};

pub const SELF_TELEMETRY_PERSIST_CEILING_MS: u64 = 30_000;
pub const SELF_TELEMETRY_DEADBAND: f64 = 1.0;

#[derive(Debug, Default)]
pub struct SelfStateTracker {
    last_persisted: BTreeMap<String, (DateTime<Utc>, Value)>,
}

impl SelfStateTracker {
    /// Publish a process telemetry sample into `world` (both `self/power/*` and
    /// `host/power/*` compatibility aliases) and return any coalesced `StateDelta`
    /// payloads that crossed the deadband or 30 s persistence ceiling.
    pub fn publish_process_sample(
        &mut self,
        world: &mut WorldStateTree,
        now: DateTime<Utc>,
        cpu: Option<f32>,
        rss: Option<f32>,
        sleep: f32,
        wakes: u64,
    ) -> Vec<TapePayload> {
        let mut persist = Vec::new();
        // Per-process watt attribution is unavailable on this path; never infer watts.
        let sample = [
            ("process_watts", Value::Null, LeafPersistence::Ephemeral),
            (
                "provenance",
                json!("unavailable"),
                LeafPersistence::Ephemeral,
            ),
            (
                "cpu_pct",
                json!(cpu),
                LeafPersistence::Coalesced {
                    min_interval_ms: SELF_TELEMETRY_PERSIST_CEILING_MS,
                    deadband: SELF_TELEMETRY_DEADBAND,
                },
            ),
            (
                "rss_mb",
                json!(rss),
                LeafPersistence::Coalesced {
                    min_interval_ms: SELF_TELEMETRY_PERSIST_CEILING_MS,
                    deadband: 4.0,
                },
            ),
            (
                "sleep_duty_pct",
                json!(sleep),
                LeafPersistence::Coalesced {
                    min_interval_ms: SELF_TELEMETRY_PERSIST_CEILING_MS,
                    deadband: 2.0,
                },
            ),
            (
                "wake_count",
                json!(wakes),
                LeafPersistence::Coalesced {
                    min_interval_ms: SELF_TELEMETRY_PERSIST_CEILING_MS,
                    deadband: 1.0,
                },
            ),
        ];

        for (key, value, persistence) in sample {
            let self_path = format!("self/power/{key}");
            let mut leaf = StateLeaf::new(
                self_path.clone(),
                value.clone(),
                "telemetry",
                AttentionLevel::Info,
                Some(2000),
            );
            leaf.updated_at = now;
            leaf.persistence = persistence;
            let last = self.last_persisted.get(&self_path).map(|(t, v)| (*t, v));
            let (_, should_persist) = world.put_with_persistence(leaf, last);
            if should_persist {
                self.last_persisted
                    .insert(self_path.clone(), (now, value.clone()));
                persist.push(TapePayload::StateDelta {
                    path: self_path,
                    value: value.clone(),
                    source: "telemetry".into(),
                    priority: AttentionLevel::Info,
                    ttl_ms: Some(2000),
                });
            }

            // Retain host/power/* compatibility alias in RAM during migration.
            let mut alias = StateLeaf::new(
                format!("host/power/{key}"),
                value,
                "telemetry",
                AttentionLevel::Info,
                Some(2000),
            );
            alias.updated_at = now;
            alias.persistence = LeafPersistence::Ephemeral;
            world.put(alias);
        }

        persist
    }

    /// Update `self/route/*` counters in RAM (ephemeral).
    pub fn record_route_stat(&mut self, world: &mut WorldStateTree, tier: &str, count: u64) {
        let mut leaf = StateLeaf::new(
            format!("self/route/{tier}_hits"),
            json!(count),
            "isr-runtime",
            AttentionLevel::Info,
            None,
        );
        leaf.persistence = LeafPersistence::Ephemeral;
        world.put(leaf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    #[test]
    fn coalesces_within_deadband_and_persists_at_30s_ceiling() {
        let mut tracker = SelfStateTracker::default();
        let mut world = WorldStateTree::new();
        let t0 = Utc::now();

        let first =
            tracker.publish_process_sample(&mut world, t0, Some(10.0), Some(100.0), 50.0, 1);
        assert_eq!(first.len(), 4);
        assert_eq!(
            world.get("self/power/process_watts").unwrap().value,
            Value::Null
        );
        assert_eq!(world.get("host/power/cpu_pct").unwrap().value, json!(10.0));

        // Tiny change 1 second later stays inside deadband -> no Tape writes
        let second = tracker.publish_process_sample(
            &mut world,
            t0 + Duration::seconds(1),
            Some(10.2),
            Some(100.5),
            50.3,
            1,
        );
        assert!(second.is_empty());

        // Large CPU jump triggers only cpu_pct
        let third = tracker.publish_process_sample(
            &mut world,
            t0 + Duration::seconds(2),
            Some(25.0),
            Some(100.5),
            50.3,
            1,
        );
        assert_eq!(third.len(), 1);

        // 31 seconds later crosses ceiling -> persists all coalesced metrics
        let fourth = tracker.publish_process_sample(
            &mut world,
            t0 + Duration::seconds(33),
            Some(25.0),
            Some(100.5),
            50.3,
            1,
        );
        assert_eq!(fourth.len(), 4);
    }
}
