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
        let (sid, cid, gen, deltas) = {
            let mut g = self.state.lock().map_err(|_| "runtime lock")?;
            let RuntimeState {
                world, self_state, ..
            } = &mut *g;
            let deltas =
                self_state.publish_process_sample(world, Utc::now(), cpu, rss, sleep, wakes);
            (
                g.session_id.clone(),
                g.conversation_id.clone(),
                g.generation_id,
                deltas,
            )
        };
        for delta in deltas {
            self.tape.append(
                sid.clone(),
                cid.clone(),
                None,
                gen,
                new_trace_id(),
                "isr-telemetry",
                delta,
            )?;
        }
        Ok(())
    }

    pub fn remove_state_leaf(&self, path: &str, source: &str) -> Result<bool, String> {
        let (removed, sid, cid, gen) = {
            let mut g = self.state.lock().map_err(|_| "runtime lock")?;
            let removed = g.world.remove(path).is_some();
            (
                removed,
                g.session_id.clone(),
                g.conversation_id.clone(),
                g.generation_id,
            )
        };
        if removed {
            self.tape.append(
                sid,
                cid,
                None,
                gen,
                new_trace_id(),
                source,
                TapePayload::StateRemove {
                    path: path.to_owned(),
                    source: source.to_owned(),
                },
            )?;
        }
        Ok(removed)
    }

    pub fn record_clock_anchor(
        &self,
        t_mono_ns: u64,
        mic_sample: u64,
        spk_sample: u64,
        capture_latency_ns: u64,
        playout_latency_ns: u64,
    ) -> Result<TapeEvent, String> {
        let (sid, cid, gen) = self.current_ids()?;
        self.tape.append(
            sid,
            cid,
            None,
            gen,
            new_trace_id(),
            "isr-audio",
            TapePayload::ClockAnchor {
                t_mono_ns,
                mic_sample,
                spk_sample,
                capture_latency_ns,
                playout_latency_ns,
            },
        )
    }

    pub fn record_asr_partial(
        &self,
        turn_id: Option<&str>,
        text: &str,
        mic_sample: u64,
    ) -> Result<TapeEvent, String> {
        let (sid, cid, gen) = self.current_ids()?;
        self.tape.append(
            sid,
            cid,
            turn_id.map(str::to_owned),
            gen,
            new_trace_id(),
            "isr-asr",
            TapePayload::AsrPartial {
                text: text.to_owned(),
                mic_sample,
            },
        )
    }

    pub fn record_tts_duck(
        &self,
        turn_id: Option<&str>,
        gain: f32,
        reason: &str,
    ) -> Result<TapeEvent, String> {
        let (sid, cid, gen) = self.current_ids()?;
        self.tape.append(
            sid,
            cid,
            turn_id.map(str::to_owned),
            gen,
            new_trace_id(),
            "isr-audio",
            TapePayload::TtsDuck {
                gain,
                reason: reason.to_owned(),
            },
        )
    }

    pub fn record_earcon(&self, turn_id: Option<&str>, earcon: &str) -> Result<TapeEvent, String> {
        let (sid, cid, gen) = self.current_ids()?;
        self.tape.append(
            sid,
            cid,
            turn_id.map(str::to_owned),
            gen,
            new_trace_id(),
            "isr-audio",
            TapePayload::Earcon {
                earcon: earcon.to_owned(),
            },
        )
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
        let started = std::time::Instant::now();
        let decision = self.shortcut(input)?;
        let eval_us = started.elapsed().as_micros() as u64;
        let (payload, eval_payload, reply) = match decision {
            Decision::Miss => return Ok(None),
            Decision::Assist { id, paths, reason } => {
                let mut state = self.state.lock().map_err(|_| "runtime lock")?;
                state.assist = Some((input.to_owned(), paths.clone()));
                let count = state.route_counts.entry("assist".into()).or_insert(0);
                *count += 1;
                let c = *count;
                let RuntimeState {
                    world, self_state, ..
                } = &mut *state;
                self_state.record_route_stat(world, "assist", c);
                (
                    TapePayload::RouteDecision {
                        reason: format!("{id} {reason}"),
                        target_role: "assist".into(),
                        speculative: true,
                    },
                    Some(TapePayload::ProgramEvaluated {
                        program_id: id,
                        state: "active".into(),
                        reads: paths
                            .into_iter()
                            .map(|path| isr_core::ProgramReadSample {
                                path,
                                ver: 0,
                                age_ms: 0,
                            })
                            .collect(),
                        outcome: "abstained".into(),
                        eval_us,
                    }),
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
                let (rev, read_samples) = {
                    let mut state = self.state.lock().map_err(|_| "runtime lock")?;
                    let count = state.route_counts.entry("answer".into()).or_insert(0);
                    *count += 1;
                    let c = *count;
                    let now = Utc::now();
                    let samples = paths
                        .iter()
                        .map(|path| {
                            let (ver, age_ms) = state
                                .world
                                .get(path)
                                .map(|leaf| {
                                    (
                                        leaf.ver,
                                        now.signed_duration_since(leaf.updated_at)
                                            .num_milliseconds()
                                            .max(0) as u64,
                                    )
                                })
                                .unwrap_or((0, 0));
                            isr_core::ProgramReadSample {
                                path: path.clone(),
                                ver,
                                age_ms,
                            }
                        })
                        .collect();
                    let rev = state.world.state_rev();
                    let RuntimeState {
                        world, self_state, ..
                    } = &mut *state;
                    self_state.record_route_stat(world, "answer", c);
                    (rev, samples)
                };
                (
                    TapePayload::ReflexHit {
                        reflex_id: id.clone(),
                        score,
                        margin,
                        state_rev: rev,
                        paths,
                        cited_utterance_seq: citation,
                    },
                    Some(TapePayload::ProgramEvaluated {
                        program_id: id,
                        state: "active".into(),
                        reads: read_samples,
                        outcome: "spoke".into(),
                        eval_us,
                    }),
                    Some(text),
                )
            }
        };
        let (sid, cid, gen) = self.current_ids()?;
        if let Some(eval_ev) = eval_payload {
            self.tape.append(
                sid.clone(),
                cid.clone(),
                turn.map(str::to_owned),
                gen,
                new_trace_id(),
                "isr-reflex",
                eval_ev,
            )?;
        }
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
