//! Read-only path. No command handlers, HTTP requests or child processes.
use super::*;
use isr_tools::cards::{Catalog, Decision};

impl RuntimeHandle {
    pub fn reload_shortcuts(&self) -> Result<(), String> {
        let path = self
            .state
            .lock()
            .map_err(|_| "runtime lock")?
            .cfg
            .expanded_data_dir()
            .join("reflexes.d");
        let cards = Catalog::load(&path)?;
        self.state.lock().map_err(|_| "runtime lock")?.cards = cards;
        Ok(())
    }

    pub fn publish_power(&self, cpu: f32, rss: f32, sleep: f32, wakes: u64) -> Result<(), String> {
        self.publish_process_sample(Some(cpu), Some(rss), sleep, wakes)
    }

    pub fn publish_process_sample(
        &self,
        cpu: Option<f32>,
        rss: Option<f32>,
        sleep: f32,
        wakes: u64,
    ) -> Result<(), String> {
        let mut g = self.state.lock().map_err(|_| "runtime lock")?;
        // Per-process attribution is unavailable on this path. Never label machine power as process power.
        let sample = [
            ("process_watts", Value::Null),
            ("provenance", json!("unavailable")),
            ("cpu_pct", json!(cpu)),
            ("rss_mb", json!(rss)),
            ("sleep_duty_pct", json!(sleep)),
            ("wake_count", json!(wakes)),
        ];
        for (key, value) in sample {
            for prefix in ["self", "host"] {
                g.world.put(StateLeaf::new(
                    format!("{prefix}/power/{key}"),
                    value.clone(),
                    "telemetry",
                    AttentionLevel::Info,
                    Some(2000),
                ));
            }
        }
        Ok(())
    }
    pub fn shortcut(&self, input: &str) -> Result<Decision, String> {
        let mut g = self.state.lock().map_err(|_| "runtime lock")?;
        let RuntimeState {
            world, hub, cards, ..
        } = &mut *g;
        let now = Utc::now();
        Ok(cards.route(
            input,
            |s| hub.exact_project(s),
            |path| {
                let leaf = world.get(path)?;
                if leaf.is_stale(now)
                    || leaf
                        .source
                        .strip_prefix("feed:")
                        .is_some_and(|src| hub.status(src) != "live")
                    || hub::stale_audit(&leaf.value)
                {
                    return None;
                }
                let age = now
                    .signed_duration_since(leaf.updated_at)
                    .num_milliseconds();
                Some((leaf.value.clone(), u64::try_from(age).ok()?))
            },
        ))
    }

    pub fn shortcut_feedback(&self, id: &str, input: &str, agree: bool) -> Result<bool, String> {
        Ok(self
            .state
            .lock()
            .map_err(|_| "runtime lock")?
            .cards
            .feedback(id, input, agree))
    }
    pub(super) fn local_answer(
        &self,
        input: &str,
        turn: Option<&str>,
        citation: Option<u64>,
    ) -> Result<Option<String>, String> {
        if let Some(reply) = self.recall(input) {
            return Ok(Some(reply));
        }
        let decision = self.shortcut(input)?;
        let (payload, reply) = match decision {
            Decision::Miss => return Ok(None),
            Decision::Assist { id, paths, reason } => {
                let mut state = self.state.lock().map_err(|_| "runtime lock")?;
                state.assist = Some((input.to_owned(), paths));
                (
                    TapePayload::RouteDecision {
                        reason: format!("{id} {reason}"),
                        target_role: "assist".into(),
                        speculative: true,
                    },
                    None,
                )
            }
            Decision::Hit {
                id,
                text,
                score,
                margin,
                paths,
            } => {
                let rev = self
                    .state
                    .lock()
                    .map_err(|_| "runtime lock")?
                    .world
                    .state_rev();
                (
                    TapePayload::ReflexHit {
                        reflex_id: id,
                        score,
                        margin,
                        state_rev: rev,
                        paths,
                        cited_utterance_seq: citation,
                    },
                    Some(text),
                )
            }
        };
        let (sid, cid, gen) = self.current_ids()?;
        self.tape.append(
            sid,
            cid,
            turn.map(str::to_owned),
            gen,
            new_trace_id(),
            "isr-reflex",
            payload,
        )?;
        Ok(reply)
    }
}
