//! The Forge (`isr-forge`, Master Spec §14):
//! - Immutable dataset snapshots (`isr.example/v1`) refusing overwrite
//! - Sealed conversation-hash splits (`H(conversation_id) mod 100`: TRAIN 0-84, DEV 85-94, CONFIRM 95-99)
//! - Exact served-context hydration into trainer-ready `mlx_lm.lora` chat SFT (`sft_train.jsonl`,
//!   `sft_valid.jsonl`) including serialized `[[tool args]]` Call steps, plus real `(chosen, rejected)`
//!   DPO preference pairs (`dpo_preferences.jsonl`)
//! - Registered promotion gates `G1-G7` + atomic `AdapterRegistry` with instant rollback.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use isr_core::{
    sha256_hex, ChatMessage, ChatRole, ForgeExample, TapeLane, TapePayload, TraceStep, TurnOutcome,
    EXAMPLE_SCHEMA_VERSION,
};
use isr_tape::{conversation_split, TapeQuery, TapeStore};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotManifest {
    pub schema: String,
    pub snapshot_id: String,
    pub created_at: DateTime<Utc>,
    pub head_seq: u64,
    pub train_rows: usize,
    pub dev_rows: usize,
    pub confirm_rows: usize,
    pub sft_train_rows: usize,
    pub sft_valid_rows: usize,
    pub dpo_pairs: usize,
    pub excluded_private_or_tombstoned: usize,
    pub file_sha256s: BTreeMap<String, String>,
}

/// Build an immutable dataset snapshot from `TapeStore` into `dest_dir` (refuses overwrite).
/// Emits canonical `train.jsonl` / `dev.jsonl` / `confirm.jsonl` AND hydrated trainer-ready
/// `sft_train.jsonl` / `sft_valid.jsonl` (`mlx_lm.lora` chat format) + `dpo_preferences.jsonl`.
pub fn build_snapshot(
    tape: &TapeStore,
    snapshot_id: &str,
    dest_dir: &Path,
) -> Result<SnapshotManifest, String> {
    let head_seq = tape.head_seq()?;
    if dest_dir.exists() {
        return Err(format!(
            "snapshot destination {} already exists (snapshots are immutable)",
            dest_dir.display()
        ));
    }
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("create snapshot dir {}: {e}", dest_dir.display()))?;

    let turns = tape.recent_turns(100_000)?;
    let selected: HashMap<_, _> = turns.iter().map(|tv| (tv.turn_id.as_str(), tv)).collect();
    let mut sessions = HashMap::new();
    let mut bindings = HashMap::new();
    let mut human_edits = HashMap::new();
    let mut discarded = HashSet::new();
    // Meta events are ascending, while recent_turns selects newest first. Scan the
    // whole cut in pages so late turns never silently lose labels or attribution.
    let mut after_seq = 0;
    while after_seq < head_seq {
        let page = tape.query_events(&TapeQuery {
            after_seq: Some(after_seq),
            lane: Some(TapeLane::Meta),
            limit: 4096,
            ..Default::default()
        })?;
        if page.is_empty() {
            break;
        }
        for ev in page {
            after_seq = ev.seq;
            if ev.seq > head_seq {
                break;
            }
            match ev.payload {
                TapePayload::SessionStart { persona_id, .. } if ev.turn_id.is_none() => {
                    sessions.insert(ev.session_id, (ev.seq, persona_id));
                }
                TapePayload::ProfileBound {
                    persona_sha256,
                    mission_sha256,
                    ..
                } => {
                    // Session defaults may have changed before the turn. Only use
                    // an explicit, same-session turn binding within the turn cut.
                    let Some(id) = ev.turn_id else { continue };
                    let Some(tv) = selected.get(id.as_str()) else {
                        continue;
                    };
                    if ev.session_id != tv.session_id
                        || ev.conversation_id != tv.conversation_id
                        || ev.seq < tv.opened_seq
                        || tv.closed_seq.is_some_and(|end| ev.seq > end)
                    {
                        continue;
                    }
                    if [&persona_sha256, &mission_sha256].iter().any(|hash| {
                        hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit())
                    }) || bindings
                        .insert(id, (persona_sha256, mission_sha256))
                        .is_some()
                    {
                        return Err(format!(
                            "Invalid or ambiguous profile binding at seq {}",
                            ev.seq
                        ));
                    }
                }
                TapePayload::HumanLabel {
                    target_turn_id,
                    decision,
                    edited_text,
                    ..
                } if selected.contains_key(target_turn_id.as_str()) => {
                    let edit = edited_text
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !matches!(*s, "" | "[private]" | "[redacted]"));
                    // Only explicit choices supersede a discard. Studio calibration
                    // votes can arrive later, including from another session.
                    match decision.as_str() {
                        "discarded" | "bad" => {
                            discarded.insert(target_turn_id);
                            continue;
                        }
                        "accepted" | "good" | "edited" => {
                            human_edits.remove(&target_turn_id);
                            if edit.is_none() && (decision == "edited" || edited_text.is_some()) {
                                // An unavailable edit must never select the live reply.
                                discarded.insert(target_turn_id);
                                continue;
                            }
                            discarded.remove(&target_turn_id);
                        }
                        _ => {}
                    }
                    if let Some(clean) = edit {
                        human_edits.insert(target_turn_id, clean.to_owned());
                    }
                }
                _ => {}
            }
        }
    }

    let mut train_rows = Vec::new();
    let mut dev_rows = Vec::new();
    let mut confirm_rows = Vec::new();
    let mut sft_train_lines: Vec<String> = Vec::new();
    let mut sft_valid_lines: Vec<String> = Vec::new();
    let mut dpo_lines: Vec<String> = Vec::new();
    let mut excluded = 0usize;

    for tv in turns {
        if discarded.contains(&tv.turn_id) {
            continue;
        }
        if tv.outcome == Some(TurnOutcome::Private)
            || tape.is_tombstoned(&tv.turn_id)?
            || tv
                .tool_calls
                .iter()
                .any(|tc| tc.ok != Some(true) || tc.outcome_unknown)
        {
            excluded += 1;
            continue;
        }
        // Legacy turns without format evidence cannot be attributed to a
        // specific training prompt. Never fabricate a current format for them.
        let Some(format_id) = tv
            .prompt_format_id
            .as_ref()
            .filter(|s| !s.trim().is_empty())
        else {
            continue;
        };
        let Some(prompt_blob) = tv.prompt_blob_sha256.clone() else {
            continue;
        };
        if matches!(tv.spoken_text.trim(), "" | "[private]" | "[redacted]") {
            continue;
        }

        // Include every successful tool Call step alongside the spoken Say step in the trace!
        let mut live_trace: Vec<TraceStep> = tv
            .tool_calls
            .iter()
            .map(|tc| TraceStep::Call {
                name: tc.tool_name.clone(),
                args: tc.args.clone(),
            })
            .collect();
        live_trace.push(TraceStep::Say {
            text: tv.spoken_text.clone(),
        });

        let (chosen, rejected, margin, agreement) =
            if let Some(edited) = human_edits.get(&tv.turn_id) {
                // A wording edit supplies speech supervision only.
                let edited_trace = vec![TraceStep::Say {
                    text: edited.clone(),
                }];
                live_trace.retain(|step| matches!(step, TraceStep::Say { .. }));
                (edited_trace, Some(live_trace), 0.9, 1.0)
            } else {
                (
                    live_trace,
                    None,
                    0.0,
                    if tv.human_decision.is_some() {
                        1.0
                    } else {
                        0.85
                    },
                )
            };

        let (persona_sha256, mission_sha256) = bindings.remove(&tv.turn_id).unzip();
        let persona_tag = sessions
            .get(&tv.session_id)
            .filter(|(seq, name)| *seq < tv.opened_seq && !name.trim().is_empty())
            .map(|(_, name)| name.clone())
            .or_else(|| persona_sha256.as_ref().map(|hash| format!("sha256:{hash}")))
            .unwrap_or_else(|| "unknown".to_owned());
        let example = ForgeExample {
            schema: EXAMPLE_SCHEMA_VERSION.to_owned(),
            id: format!("ex_{}", tv.turn_id),
            conversation_id: tv.conversation_id.clone(),
            prompt_format_id: format_id.clone(),
            context_messages_blob: prompt_blob.clone(),
            chosen: chosen.clone(),
            rejected: rejected.clone(),
            weight: if rejected.is_some() { 1.5 } else { 1.0 },
            persona_tag,
            persona_sha256,
            mission_sha256,
            interrupted: tv.outcome == Some(TurnOutcome::Interrupted),
            tools: tv.tool_calls.iter().map(|t| t.tool_name.clone()).collect(),
            source: tv
                .human_decision
                .clone()
                .or(tv.critic_status.clone())
                .unwrap_or_else(|| "live_ungraded".to_owned()),
            turn_id: tv.turn_id.clone(),
            margin,
            agreement,
        };

        let split = conversation_split(&tv.conversation_id);

        // Hydrate prompt blob into trainer-ready `mlx_lm.lora` chat SFT & DPO records.
        if let Some(bytes) = tape.get_blob(&prompt_blob)? {
            if sha256_hex(&bytes) != prompt_blob {
                return Err(format!("Prompt digest mismatch for turn {}", tv.turn_id));
            }
            if let Ok(context_msgs) = serde_json::from_slice::<Vec<ChatMessage>>(&bytes) {
                let chosen_str = render_trace_as_assistant_text(&chosen);
                let mut sft_msgs = context_msgs.clone();
                sft_msgs.push(ChatMessage::new(ChatRole::Assistant, chosen_str.clone()));
                if let Ok(sft_line) = serde_json::to_string(&serde_json::json!({
                    "messages": sft_msgs,
                    "turn_id": tv.turn_id,
                    "prompt_format_id": example.prompt_format_id,
                    "persona_tag": example.persona_tag,
                    "persona_sha256": example.persona_sha256,
                    "mission_sha256": example.mission_sha256,
                })) {
                    match split {
                        "train" => sft_train_lines.push(sft_line),
                        "dev" => sft_valid_lines.push(sft_line),
                        _ => {}
                    }
                }
                if let Some(rej) = rejected.as_ref().filter(|_| split != "confirm") {
                    let rej_str = render_trace_as_assistant_text(rej);
                    if let Ok(dpo_line) = serde_json::to_string(&serde_json::json!({
                        "prompt": context_msgs,
                        "chosen": chosen_str,
                        "rejected": rej_str,
                        "turn_id": tv.turn_id,
                        "split": split,
                        "persona_tag": example.persona_tag,
                        "persona_sha256": example.persona_sha256,
                        "mission_sha256": example.mission_sha256,
                    })) {
                        dpo_lines.push(dpo_line);
                    }
                }
            }
        }

        match split {
            "train" => train_rows.push(example),
            "dev" => dev_rows.push(example),
            _ => confirm_rows.push(example),
        }
    }

    if tape.head_seq()? != head_seq {
        return Err("Tape changed during export; retry at a stable cut".into());
    }
    let mut hashes = BTreeMap::new();
    for (fname, rows) in [
        ("train.jsonl", &train_rows),
        ("dev.jsonl", &dev_rows),
        ("confirm.jsonl", &confirm_rows),
    ] {
        let p = dest_dir.join(fname);
        let mut f = File::create(&p).map_err(|e| format!("create {}: {e}", p.display()))?;
        for row in rows {
            let line = serde_json::to_string(row).map_err(|e| e.to_string())?;
            writeln!(f, "{line}").map_err(|e| e.to_string())?;
        }
        let bytes = fs::read(&p).map_err(|e| e.to_string())?;
        hashes.insert(fname.to_owned(), sha256_hex(&bytes));
    }

    for (fname, lines) in [
        ("sft_train.jsonl", &sft_train_lines),
        ("sft_valid.jsonl", &sft_valid_lines),
        ("dpo_preferences.jsonl", &dpo_lines),
    ] {
        let p = dest_dir.join(fname);
        let mut f = File::create(&p).map_err(|e| format!("create {}: {e}", p.display()))?;
        for line in lines {
            writeln!(f, "{line}").map_err(|e| e.to_string())?;
        }
        let bytes = fs::read(&p).map_err(|e| e.to_string())?;
        hashes.insert(fname.to_owned(), sha256_hex(&bytes));
    }

    let manifest = SnapshotManifest {
        schema: "isr.dataset-manifest/v1".to_owned(),
        snapshot_id: snapshot_id.to_owned(),
        created_at: Utc::now(),
        head_seq,
        train_rows: train_rows.len(),
        dev_rows: dev_rows.len(),
        confirm_rows: confirm_rows.len(),
        sft_train_rows: sft_train_lines.len(),
        sft_valid_rows: sft_valid_lines.len(),
        dpo_pairs: dpo_lines.len(),
        excluded_private_or_tombstoned: excluded,
        file_sha256s: hashes,
    };
    let raw = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(dest_dir.join("MANIFEST.json"), raw).map_err(|e| e.to_string())?;
    Ok(manifest)
}

fn render_trace_as_assistant_text(steps: &[TraceStep]) -> String {
    let mut parts = Vec::with_capacity(steps.len());
    for step in steps {
        match step {
            TraceStep::Call { name, args } => {
                parts.push(format!("[[{name} {args}]]"));
            }
            TraceStep::Say { text } => {
                if !text.trim().is_empty() {
                    parts.push(text.trim().to_owned());
                }
            }
        }
    }
    parts.join(" ")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateMetrics {
    pub dev_win_rate: f32,
    pub dev_bootstrap_95_lb: f32,
    pub tools_delta_pp: f32,
    pub golden_regressions: usize,
    pub ttft_regression_pct: f32,
    pub speech_seconds_delta: f32,
    pub hygiene_leaks_per_1000: usize,
    pub avoid_hit_delta: f32,
    pub confirm_bootstrap_95_lb: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateEvaluationReceipt {
    pub passed: bool,
    pub failures: Vec<String>,
    pub evaluated_at: DateTime<Utc>,
    pub metrics: GateMetrics,
}

/// Evaluate registered Forge promotion gates G1-G7 (`docs/forge/gates.toml`).
pub fn evaluate_gates(m: GateMetrics) -> GateEvaluationReceipt {
    let mut failures = Vec::new();
    if m.dev_win_rate < 0.55 || m.dev_bootstrap_95_lb <= 0.50 {
        failures.push(format!(
            "G1_quality failed: win_rate={:.3}, 95_lb={:.3}",
            m.dev_win_rate, m.dev_bootstrap_95_lb
        ));
    }
    if m.tools_delta_pp < -0.5 {
        failures.push(format!("G2_tools failed: delta_pp={:.2}", m.tools_delta_pp));
    }
    if m.golden_regressions > 0 {
        failures.push(format!(
            "G3_golden failed: regressions={}",
            m.golden_regressions
        ));
    }
    if m.ttft_regression_pct > 5.0 || m.speech_seconds_delta > 0.3 {
        failures.push(format!(
            "G4_speed failed: ttft_pct={:.2}, speech_s_delta={:.2}",
            m.ttft_regression_pct, m.speech_seconds_delta
        ));
    }
    if m.hygiene_leaks_per_1000 > 0 {
        failures.push(format!(
            "G5_hygiene failed: leaks={}",
            m.hygiene_leaks_per_1000
        ));
    }
    if m.avoid_hit_delta > 0.0 {
        failures.push(format!(
            "G6_persona failed: avoid_delta={:.3}",
            m.avoid_hit_delta
        ));
    }
    if m.confirm_bootstrap_95_lb <= 0.50 {
        failures.push(format!(
            "G7_confirm failed: confirm_95_lb={:.3}",
            m.confirm_bootstrap_95_lb
        ));
    }
    GateEvaluationReceipt {
        passed: failures.is_empty(),
        failures,
        evaluated_at: Utc::now(),
        metrics: m,
    }
}

/// Verify SFT loss mask covers 0 prompt tokens and 100% of assistant target tokens.
pub fn verify_sft_token_mask(prompt_len: usize, loss_mask: &[bool]) -> Result<(), String> {
    if loss_mask.len() <= prompt_len {
        return Err("loss mask shorter than prompt".to_owned());
    }
    if loss_mask[..prompt_len].iter().any(|&m| m) {
        return Err("prompt token leaked into SFT loss computation".to_owned());
    }
    if !loss_mask[prompt_len..].iter().all(|&m| m) {
        return Err("assistant target token masked out of SFT loss".to_owned());
    }
    Ok(())
}

/// Atomic adapter registry with rollback pointer (`adapters/ACTIVE`).
pub struct AdapterRegistry {
    root: PathBuf,
}

impl AdapterRegistry {
    pub fn open(adapters_dir: &Path) -> Result<Self, String> {
        fs::create_dir_all(adapters_dir).map_err(|e| e.to_string())?;
        Ok(Self {
            root: adapters_dir.to_path_buf(),
        })
    }

    pub fn active(&self) -> Result<Option<String>, String> {
        let p = self.root.join("ACTIVE");
        if !p.is_file() {
            return Ok(None);
        }
        Ok(Some(
            fs::read_to_string(&p)
                .map_err(|e| e.to_string())?
                .trim()
                .to_owned(),
        ))
    }

    pub fn promote(&self, adapter_id: &str, gate: &GateEvaluationReceipt) -> Result<(), String> {
        if !gate.passed {
            return Err(format!(
                "refusing promotion of '{adapter_id}': gates failed ({:?})",
                gate.failures
            ));
        }
        if let Some(prev) = self.active()? {
            fs::write(self.root.join("PREVIOUS"), prev).map_err(|e| e.to_string())?;
        }
        let tmp = self.root.join("ACTIVE.tmp");
        fs::write(&tmp, adapter_id).map_err(|e| e.to_string())?;
        fs::rename(&tmp, self.root.join("ACTIVE")).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn rollback(&self) -> Result<String, String> {
        let prev_path = self.root.join("PREVIOUS");
        let prev = fs::read_to_string(&prev_path)
            .map_err(|_| "no PREVIOUS adapter recorded for rollback".to_owned())?
            .trim()
            .to_owned();
        let tmp = self.root.join("ACTIVE.tmp");
        fs::write(&tmp, &prev).map_err(|e| e.to_string())?;
        fs::rename(&tmp, self.root.join("ACTIVE")).map_err(|e| e.to_string())?;
        Ok(prev)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isr_core::{DeliveryAlignment, DeliveryEvidenceGrade, InputEvidenceLevel, LatencyStats};

    #[test]
    fn gates_block_failing_candidate_and_allow_promote_plus_rollback() {
        let dir = std::env::temp_dir().join(format!("isr-forge-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let reg = AdapterRegistry::open(&dir).expect("open registry");

        let bad = evaluate_gates(GateMetrics {
            dev_win_rate: 0.48,
            dev_bootstrap_95_lb: 0.42,
            tools_delta_pp: 0.0,
            golden_regressions: 1,
            ttft_regression_pct: 1.0,
            speech_seconds_delta: 0.0,
            hygiene_leaks_per_1000: 0,
            avoid_hit_delta: 0.0,
            confirm_bootstrap_95_lb: 0.55,
        });
        assert!(!bad.passed);
        assert!(reg.promote("gen-0001", &bad).is_err());

        let good = evaluate_gates(GateMetrics {
            dev_win_rate: 0.62,
            dev_bootstrap_95_lb: 0.54,
            tools_delta_pp: 0.4,
            golden_regressions: 0,
            ttft_regression_pct: 1.2,
            speech_seconds_delta: -0.2,
            hygiene_leaks_per_1000: 0,
            avoid_hit_delta: -0.01,
            confirm_bootstrap_95_lb: 0.56,
        });
        assert!(good.passed);
        reg.promote("gen-0001", &good).expect("promote v1");
        reg.promote("gen-0002", &good).expect("promote v2");
        assert_eq!(reg.active().expect("active").as_deref(), Some("gen-0002"));
        let rolled = reg.rollback().expect("rollback");
        assert_eq!(rolled, "gen-0001");
        assert_eq!(reg.active().expect("active").as_deref(), Some("gen-0001"));

        assert!(verify_sft_token_mask(3, &[false, false, false, true, true]).is_ok());
        assert!(verify_sft_token_mask(3, &[false, true, false, true, true]).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn speech_edits_cannot_authorize_unresolved_calls() {
        let dir = std::env::temp_dir().join(format!("isr-forge-snap-{}", uuid::Uuid::new_v4()));
        let tape = TapeStore::open(&dir).expect("open tape");
        let persona = sha256_hex(b"current style");
        let mission = sha256_hex(b"current mission");
        tape.append(
            "s1",
            "conv_train_1",
            None,
            0,
            "setup",
            "runtime",
            TapePayload::SessionStart {
                isr_git_sha: String::new(),
                jsr_rev: String::new(),
                xsr_rev: String::new(),
                config_sha256: sha256_hex(b"cfg"),
                persona_id: "Nova".into(),
                mic_label: "mic".into(),
                sink_label: "out".into(),
            },
        )
        .expect("start");
        tape.append(
            "s1",
            "conv_train_1",
            None,
            0,
            "setup",
            "runtime",
            TapePayload::ProfileBound {
                persona_sha256: sha256_hex(b"old style"),
                mission_sha256: sha256_hex(b"old mission"),
                instant_table_sha256: None,
            },
        )
        .expect("session profile");
        tape.append(
            "s1",
            "conv_train_1",
            Some("t1".into()),
            1,
            "tr1",
            "runtime",
            TapePayload::ProfileBound {
                persona_sha256: persona.clone(),
                mission_sha256: mission.clone(),
                instant_table_sha256: None,
            },
        )
        .expect("turn profile");
        let msgs = vec![
            ChatMessage::new(ChatRole::System, "You are Jarvis."),
            ChatMessage::new(ChatRole::User, "Switch to light mode"),
        ];
        let blob = tape
            .put_blob(&serde_json::to_vec(&msgs).expect("enc"))
            .expect("blob");
        tape.append(
            "s1",
            "conv_train_1",
            Some("t1".into()),
            1,
            "tr1",
            "user",
            TapePayload::InputTyped {
                text: "Switch to light mode".into(),
            },
        )
        .expect("in");
        tape.append(
            "s1",
            "conv_train_1",
            Some("t1".into()),
            1,
            "tr1",
            "isr-mind",
            TapePayload::LlmRequest {
                role: "reflex".into(),
                model_id: "4b".into(),
                adapter_gen: None,
                prompt_format_id: "isr-pc-v2:route_json".into(),
                prompt_blob_sha256: blob.clone(),
                catalog_sha256: "c".into(),
                digest_sha256: "d".into(),
                state_digest_preview: "".into(),
                evidence_level: InputEvidenceLevel::IsrRequestExact,
                observed_through_seq: 1,
            },
        )
        .expect("req");
        tape.append(
            "s1",
            "conv_train_1",
            Some("t1".into()),
            1,
            "tr1",
            "isr-tools",
            TapePayload::ToolCall {
                call_id: "call_1".into(),
                operation_id: "op_1".into(),
                tool_name: "ui.mode".into(),
                args: serde_json::json!({"mode": "light"}),
                codec: "route_json".into(),
                card_sha256: "sha".into(),
                tainted: false,
                cited_utterance_seq: Some(1),
            },
        )
        .expect("tc");
        tape.append(
            "s1",
            "conv_train_1",
            Some("t1".into()),
            1,
            "tr1",
            "isr-tts",
            TapePayload::TtsPlayed {
                spoken_text: "I have switched the interface over to light mode for you now.".into(),
                unspoken_text: String::new(),
                played_samples: 24_000,
                alignment: DeliveryAlignment::AsrPrefix,
                evidence_grade: DeliveryEvidenceGrade::HeadlessSilent,
                device_latency_ms: 0.0,
                loopback_wer: Some(0.0),
            },
        )
        .expect("tts");
        tape.append(
            "s1",
            "conv_train_1",
            Some("t1".into()),
            1,
            "tr1",
            "owner",
            TapePayload::HumanLabel {
                target_turn_id: "t1".into(),
                decision: "edited".into(),
                edited_text: Some("Light mode on.".into()),
                blind_pair_choice: Some("B".into()),
            },
        )
        .expect("label");
        tape.append(
            "s1",
            "conv_train_1",
            Some("t1".into()),
            1,
            "tr1",
            "isr-runtime",
            TapePayload::TurnClose {
                outcome: TurnOutcome::Completed,
                latencies: LatencyStats::default(),
                tokens: 12,
                tool_hops: 1,
                segments: 1,
            },
        )
        .expect("close");

        let snap_dir = dir.join("snap-1");
        let manifest = build_snapshot(&tape, "snap-1", &snap_dir).expect("snapshot");
        assert_eq!(manifest.dpo_pairs, 0);
        tape.append(
            "s1",
            "conv_train_1",
            Some("t1".into()),
            1,
            "tr1",
            "tool",
            TapePayload::ToolResult {
                call_id: "call_1".into(),
                operation_id: "op_1".into(),
                ok: true,
                outcome_unknown: false,
                result_blob_sha256: blob,
                preview: "ok".into(),
                latency_ms: 1.,
                state_writes: vec![],
            },
        )
        .expect("receipt");
        let snap_dir = dir.join("snap-2");
        let manifest = build_snapshot(&tape, "snap-2", &snap_dir).expect("snapshot");
        assert_eq!(manifest.dpo_pairs, 1);
        let dpo_raw = fs::read_to_string(snap_dir.join("dpo_preferences.jsonl")).expect("dpo");
        let dpo_json: serde_json::Value =
            serde_json::from_str(dpo_raw.trim()).expect("valid dpo json");
        assert_eq!(dpo_json["chosen"], "Light mode on.");
        assert_eq!(dpo_json["persona_tag"], "Nova");
        assert_eq!(dpo_json["persona_sha256"], persona);
        assert_eq!(dpo_json["mission_sha256"], mission);
        let canonical = snap_dir.join(format!("{}.jsonl", conversation_split("conv_train_1")));
        let row: ForgeExample =
            serde_json::from_str(fs::read_to_string(canonical).unwrap().trim()).unwrap();
        assert_eq!(row.persona_tag, "Nova");
        assert_eq!(row.persona_sha256, Some(persona));
        assert_eq!(row.mission_sha256, Some(mission));
        assert!(dpo_json["rejected"]
            .as_str()
            .unwrap_or("")
            .contains("I have switched the interface"));

        drop(tape);
        let _ = fs::remove_dir_all(&dir);
    }

    fn append_spoken_turn(tape: &TapeStore, push: impl Fn(TapePayload)) {
        push(TapePayload::LlmRequest {
            role: "reflex".into(),
            model_id: "4b".into(),
            adapter_gen: None,
            prompt_format_id: "route_json".into(),
            prompt_blob_sha256: tape.put_blob(b"[]").unwrap(),
            catalog_sha256: "c".into(),
            digest_sha256: "d".into(),
            state_digest_preview: String::new(),
            evidence_level: InputEvidenceLevel::IsrRequestExact,
            observed_through_seq: 1,
        });
        push(TapePayload::TtsPlayed {
            spoken_text: "Complete.".into(),
            unspoken_text: String::new(),
            played_samples: 16000,
            alignment: DeliveryAlignment::Marks,
            evidence_grade: DeliveryEvidenceGrade::ObservedLoopback,
            device_latency_ms: 5.,
            loopback_wer: None,
        });
    }

    #[test]
    fn latest_explicit_label_controls_every_snapshot_file() {
        let dir = std::env::temp_dir().join(format!("isr-forge-label-{}", uuid::Uuid::new_v4()));
        let tape = TapeStore::open(&dir).unwrap();
        let push = |session, payload| {
            tape.append(
                session,
                "conv_train_1",
                Some("t1".into()),
                1,
                "tr",
                "actor",
                payload,
            )
            .unwrap();
        };
        append_spoken_turn(&tape, |payload| push("initial", payload));
        let label = |decision: &str, edit: Option<&str>| {
            push(
                "review",
                TapePayload::HumanLabel {
                    target_turn_id: "t1".into(),
                    decision: decision.into(),
                    edited_text: edit.map(str::to_owned),
                    blind_pair_choice: None,
                },
            );
        };
        let assert_empty = |id: &str| {
            let snap = dir.join(id);
            let manifest = build_snapshot(&tape, id, &snap).unwrap();
            for file in manifest.file_sha256s.keys() {
                assert_eq!(fs::metadata(snap.join(file)).unwrap().len(), 0, "{file}");
            }
        };
        label("edited", Some("Earlier correction."));
        label("discarded", None);
        label("calibrated", None);
        assert_empty("discard");

        label("accepted", None);
        let snap = dir.join("keep");
        let manifest = build_snapshot(&tape, "keep", &snap).unwrap();
        assert_eq!(manifest.sft_train_rows + manifest.sft_valid_rows, 1);
        assert_eq!(manifest.dpo_pairs, 0);
        let canonical = snap.join(format!("{}.jsonl", conversation_split("conv_train_1")));
        let row: ForgeExample =
            serde_json::from_str(fs::read_to_string(canonical).unwrap().trim()).unwrap();
        assert_eq!(row.source, "accepted");
        assert_eq!(render_trace_as_assistant_text(&row.chosen), "Complete.");

        label("discarded", Some("Discard even with text."));
        assert_empty("discard-again");
        label("edited", None);
        assert_empty("missing-target");
        label("edited", Some("[redacted]"));
        assert_empty("masked-target");
        label("edited", Some("Final correction."));
        let manifest = build_snapshot(&tape, "edited", &dir.join("edited")).unwrap();
        assert_eq!(manifest.dpo_pairs, 1);
        drop(tape);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_turn_does_not_inherit_session_hash_and_conflicting_bindings_fail_closed() {
        let dir = std::env::temp_dir().join(format!("isr-forge-profile-{}", uuid::Uuid::new_v4()));
        let tape = TapeStore::open(&dir).unwrap();
        let push = |turn: Option<&str>, payload| {
            tape.append(
                "session",
                "conv_train_1",
                turn.map(str::to_owned),
                1,
                "tr",
                "runtime",
                payload,
            )
            .unwrap();
        };
        let binding = |name: &str| TapePayload::ProfileBound {
            persona_sha256: sha256_hex(name.as_bytes()),
            mission_sha256: sha256_hex(b"mission"),
            instant_table_sha256: None,
        };
        push(None, binding("session-start"));
        append_spoken_turn(&tape, |payload| push(Some("legacy"), payload));
        let snap = dir.join("legacy");
        build_snapshot(&tape, "legacy", &snap).unwrap();
        let canonical = snap.join(format!("{}.jsonl", conversation_split("conv_train_1")));
        let row: ForgeExample =
            serde_json::from_str(fs::read_to_string(canonical).unwrap().trim()).unwrap();
        assert_eq!(row.persona_tag, "unknown");
        assert_eq!(row.persona_sha256, None);
        assert_eq!(row.mission_sha256, None);
        assert_eq!(row.source, "live_ungraded");

        push(Some("next"), binding("first"));
        push(Some("next"), binding("other"));
        let error = build_snapshot(&tape, "bad", &dir.join("bad")).unwrap_err();
        assert!(error.contains("ambiguous profile binding"));
        drop(tape);
        let _ = fs::remove_dir_all(&dir);
    }
}
