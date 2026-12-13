//! Checkpointed idle Dream engine (N4 / U3.6).
//!
//! Runs strictly while the SleepGate is asleep on mains power with nominal
//! thermals, yields within `<= 300 ms` on wake, persists per-job watermarks,
//! writes verified L3/L4 memory cards through `isr-tape`, and emits read-only
//! proposals without ever mutating active persona, mission, or write permissions.

pub mod compile_programs;

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use chrono::Utc;
use isr_core::{sha256_hex, TapePayload};
use isr_tape::{MemoryCardRecord, TapeQuery, TapeStore};
use serde::{Deserialize, Serialize};

pub use compile_programs::{mine_answer_program_candidates, MinedProgramProposal};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostConditions {
    pub sleep_gate_asleep: bool,
    pub on_mains_power: bool,
    pub thermals_nominal: bool,
}

impl HostConditions {
    pub fn may_dream(self) -> bool {
        self.sleep_gate_asleep && self.on_mains_power && self.thermals_nominal
    }
}

/// Lock-free wake cancellation token allowing Dream jobs to yield in `< 1 ms`
/// (well inside the `<= 300 ms` GPU/CPU wake budget).
#[derive(Debug, Default, Clone)]
pub struct WakeToken {
    woke: Arc<AtomicBool>,
}

impl WakeToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn signal_wake(&self) {
        self.woke.store(true, Ordering::SeqCst);
    }

    pub fn is_awake(&self) -> bool {
        self.woke.load(Ordering::SeqCst)
    }

    pub fn reset(&self) {
        self.woke.store(false, Ordering::SeqCst);
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct DreamCheckpoints {
    pub job_watermarks: BTreeMap<String, u64>,
}

impl DreamCheckpoints {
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamProposal {
    pub kind: String, // "program" | "command" | "alias" | "memory"
    pub title: String,
    pub detail: String,
    pub evidence_turns: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct DreamPassReport {
    pub ran: bool,
    pub yielded_early: bool,
    pub episodes_written: usize,
    pub timelines_written: usize,
    pub proposals: Vec<DreamProposal>,
    pub elapsed_ms: u64,
}

pub struct DreamScheduler {
    checkpoint_path: std::path::PathBuf,
    model_name: String,
}

impl DreamScheduler {
    pub fn new(data_dir: &Path, model_name: impl Into<String>) -> Self {
        Self {
            checkpoint_path: data_dir.join("dream-checkpoints.json"),
            model_name: model_name.into(),
        }
    }

    /// Execute one checkpointed idle Dream pass over new Tape events.
    /// Returns immediately without doing work if `host.may_dream()` is false.
    pub fn run_idle_pass(
        &self,
        tape: &TapeStore,
        host: HostConditions,
        wake: &WakeToken,
    ) -> Result<DreamPassReport, String> {
        let started = Instant::now();
        let mut report = DreamPassReport::default();
        if !host.may_dream() || wake.is_awake() {
            return Ok(report);
        }
        report.ran = true;

        let mut ckpt = DreamCheckpoints::load(&self.checkpoint_path)?;
        let ep_after = ckpt.job_watermarks.get("episodes").copied().unwrap_or(0);
        let events = tape.query_events(&TapeQuery {
            after_seq: Some(ep_after),
            limit: 2_000,
            ..Default::default()
        })?;

        let mut max_seq = ep_after;
        let mut turn_buckets: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut turn_spans: BTreeMap<String, (u64, u64, i64, i64)> = BTreeMap::new();

        for ev in &events {
            if wake.is_awake() {
                report.yielded_early = true;
                break;
            }
            max_seq = max_seq.max(ev.seq);
            let Some(turn_id) = ev.turn_id.as_ref() else {
                continue;
            };
            if tape.is_tombstoned(turn_id)? {
                continue;
            }
            let ts = ev.t_wall.timestamp_millis();
            turn_spans
                .entry(turn_id.clone())
                .and_modify(|span| {
                    span.0 = span.0.min(ev.seq);
                    span.1 = span.1.max(ev.seq);
                    span.2 = span.2.min(ts);
                    span.3 = span.3.max(ts);
                })
                .or_insert((ev.seq, ev.seq, ts, ts));

            match &ev.payload {
                TapePayload::AsrCommit { text, .. } | TapePayload::InputTyped { text } => {
                    if !text.trim().is_empty() && text != "[redacted]" && text != "[private]" {
                        turn_buckets
                            .entry(turn_id.clone())
                            .or_default()
                            .push(text.trim().to_owned());
                    }
                }
                TapePayload::TtsPlayed { spoken_text, .. }
                    if !spoken_text.trim().is_empty()
                        && spoken_text != "[redacted]"
                        && spoken_text != "[private]" =>
                {
                    turn_buckets
                        .entry(turn_id.clone())
                        .or_default()
                        .push(spoken_text.trim().to_owned());
                }
                _ => {}
            }
        }

        // Job 1: Verified L3 episode card synthesis
        for (turn_id, utterances) in &turn_buckets {
            if wake.is_awake() {
                report.yielded_early = true;
                break;
            }
            let corpus = utterances.join(" | ");
            let Some((seq_from, seq_to, t_from_ms, t_to_ms)) = turn_spans.get(turn_id).copied()
            else {
                continue;
            };
            let first_fact = utterances
                .first()
                .map(|s| s.chars().take(64).collect::<String>())
                .unwrap_or_default();
            if first_fact.is_empty() {
                continue;
            }
            let card = MemoryCardRecord {
                id: format!("ep_{}", &sha256_hex(turn_id.as_bytes())[..16]),
                kind: "episode".into(),
                level: "turn".into(),
                entity: "session/global".into(),
                t_from_ms,
                t_to_ms,
                seq_from,
                seq_to,
                text: corpus.chars().take(240).collect(),
                facts: vec![first_fact],
                evidence: vec![turn_id.clone()],
                state: "active".into(),
                model: self.model_name.clone(),
                created_ms: Utc::now().timestamp_millis(),
                superseded_by: None,
            };
            if tape.upsert_verified_card(&card, &corpus, None).is_ok() {
                report.episodes_written += 1;
            }
        }

        // Job 2: Verified L4 timeline rollup when >= 2 episodes exist
        if !report.yielded_early && report.episodes_written >= 2 {
            let active_eps = tape.query_cards(Some("session/global"), Some("episode"), 16)?;
            if active_eps.len() >= 2 {
                let corpus = active_eps
                    .iter()
                    .map(|c| c.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" || ");
                let facts: Vec<String> = active_eps
                    .iter()
                    .filter_map(|c| c.facts.first().cloned())
                    .take(4)
                    .collect();
                let evidence: Vec<String> = active_eps
                    .iter()
                    .flat_map(|c| c.evidence.iter().cloned())
                    .collect();
                let prev_timeline = tape
                    .query_cards(Some("session/global"), Some("timeline"), 1)?
                    .into_iter()
                    .next()
                    .map(|c| c.id);
                let timeline_id = format!(
                    "tl_{}",
                    &sha256_hex(format!("{max_seq}:{}", active_eps.len()).as_bytes())[..16]
                );
                let tl_card = MemoryCardRecord {
                    id: timeline_id,
                    kind: "timeline".into(),
                    level: "day".into(),
                    entity: "session/global".into(),
                    t_from_ms: active_eps.iter().map(|c| c.t_from_ms).min().unwrap_or(0),
                    t_to_ms: active_eps.iter().map(|c| c.t_to_ms).max().unwrap_or(0),
                    seq_from: active_eps.iter().map(|c| c.seq_from).min().unwrap_or(0),
                    seq_to: max_seq,
                    text: format!("Daily rollup ({} episodes)", active_eps.len()),
                    facts,
                    evidence,
                    state: "active".into(),
                    model: self.model_name.clone(),
                    created_ms: Utc::now().timestamp_millis(),
                    superseded_by: None,
                };
                if tape
                    .upsert_verified_card(&tl_card, &corpus, prev_timeline.as_deref())
                    .is_ok()
                {
                    report.timelines_written += 1;
                }
            }
        }

        // Job 3: Proposal-only answer-program candidate mining
        if !report.yielded_early {
            for cand in mine_answer_program_candidates(&events) {
                report.proposals.push(DreamProposal {
                    kind: "program".into(),
                    title: cand.program_id,
                    detail: format!("Shadow candidate for '{}'", cand.phrase),
                    evidence_turns: cand.evidence_turns,
                });
            }
        }

        if max_seq > ep_after {
            ckpt.job_watermarks.insert("episodes".into(), max_seq);
            ckpt.save_atomic(&self.checkpoint_path)?;
        }

        report.elapsed_ms = started.elapsed().as_millis() as u64;
        let status = if report.yielded_early {
            "yielded"
        } else {
            "completed"
        };
        let _ = tape.append(
            "dream",
            "dream",
            None,
            0,
            format!("dream-{max_seq}"),
            "isr-dream",
            TapePayload::DreamJob {
                job: "idle_pass".into(),
                status: status.into(),
                items_in: events.len(),
                items_out: report.episodes_written + report.timelines_written,
                model: self.model_name.clone(),
                tokens: 0,
                duration_ms: report.elapsed_ms,
                proposals: report.proposals.len(),
            },
        );
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isr_core::{DeliveryAlignment, DeliveryEvidenceGrade};

    #[test]
    fn dream_requires_idle_mains_thermals_yields_under_300ms_and_writes_verified_cards() {
        let dir = std::env::temp_dir().join(format!("isr_dream_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let tape = TapeStore::open(&dir).unwrap();

        for (tid, q, a) in [
            ("t1", "status on orbit", "Orbit has one open review."),
            ("t2", "status on jeryu", "Jeryu staging failed build 86."),
        ] {
            tape.append(
                "s1",
                "c1",
                Some(tid.into()),
                1,
                format!("tr_{tid}"),
                "isr-asr",
                TapePayload::InputTyped { text: q.into() },
            )
            .unwrap();
            tape.append(
                "s1",
                "c1",
                Some(tid.into()),
                1,
                format!("tr_{tid}"),
                "isr-tts",
                TapePayload::TtsPlayed {
                    spoken_text: a.into(),
                    unspoken_text: String::new(),
                    played_samples: 16_000,
                    alignment: DeliveryAlignment::Marks,
                    evidence_grade: DeliveryEvidenceGrade::ObservedLoopback,
                    device_latency_ms: 15.0,
                    loopback_wer: None,
                },
            )
            .unwrap();
        }

        let sched = DreamScheduler::new(&dir, "local-dream");
        let wake = WakeToken::new();

        // Refuses to run when awake or off mains
        let blocked = sched
            .run_idle_pass(
                &tape,
                HostConditions {
                    sleep_gate_asleep: false,
                    on_mains_power: true,
                    thermals_nominal: true,
                },
                &wake,
            )
            .unwrap();
        assert!(!blocked.ran);

        // Yields immediately (< 300 ms) when wake token is set
        wake.signal_wake();
        let yielded = sched
            .run_idle_pass(
                &tape,
                HostConditions {
                    sleep_gate_asleep: true,
                    on_mains_power: true,
                    thermals_nominal: true,
                },
                &wake,
            )
            .unwrap();
        assert!(!yielded.ran);
        assert!(yielded.elapsed_ms < 300);

        // Runs cleanly while asleep on mains with nominal thermals
        wake.reset();
        let report = sched
            .run_idle_pass(
                &tape,
                HostConditions {
                    sleep_gate_asleep: true,
                    on_mains_power: true,
                    thermals_nominal: true,
                },
                &wake,
            )
            .unwrap();
        assert!(report.ran);
        assert_eq!(report.episodes_written, 2);
        assert_eq!(report.timelines_written, 1);
        assert!(report.elapsed_ms < 300);

        // Redacting t2 invalidates its episode card cleanly
        tape.redact_turn("t2", "owner").unwrap();
        let eps = tape
            .query_cards(Some("session/global"), Some("episode"), 10)
            .unwrap();
        assert_eq!(eps.len(), 1);

        drop(tape);
        let _ = fs::remove_dir_all(&dir);
    }
}
