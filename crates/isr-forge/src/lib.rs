//! The Forge (`isr-forge`, Master Spec §14):
//! - Immutable dataset snapshots (`isr.example/v1`) refusing overwrite
//! - Sealed conversation-hash splits (`H(conversation_id) mod 100`: TRAIN 0-84, DEV 85-94, CONFIRM 95-99)
//! - Exact served-context preservation (never leaks commit-pass ASR into DPO prompts!)
//! - Registered promotion gates `G1-G7` + atomic `AdapterRegistry` with instant rollback.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use isr_core::{sha256_hex, ForgeExample, TraceStep, TurnOutcome, EXAMPLE_SCHEMA_VERSION};
use isr_tape::{conversation_split, TapeStore};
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
    pub excluded_private_or_tombstoned: usize,
    pub file_sha256s: BTreeMap<String, String>,
}

/// Build an immutable dataset snapshot from `TapeStore` into `dest_dir` (refuses overwrite).
pub fn build_snapshot(
    tape: &TapeStore,
    snapshot_id: &str,
    dest_dir: &Path,
) -> Result<SnapshotManifest, String> {
    if dest_dir.exists() {
        return Err(format!(
            "snapshot destination {} already exists (snapshots are immutable)",
            dest_dir.display()
        ));
    }
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("create snapshot dir {}: {e}", dest_dir.display()))?;

    let turns = tape.recent_turns(100_000)?;
    let mut train_rows = Vec::new();
    let mut dev_rows = Vec::new();
    let mut confirm_rows = Vec::new();
    let mut excluded = 0usize;

    for tv in turns {
        if tv.outcome == Some(TurnOutcome::Private) || tape.is_tombstoned(&tv.turn_id)? {
            excluded += 1;
            continue;
        }
        let Some(prompt_blob) = tv.prompt_blob_sha256.clone() else {
            continue;
        };
        if tv.spoken_text.trim().is_empty() {
            continue;
        }
        let example = ForgeExample {
            schema: EXAMPLE_SCHEMA_VERSION.to_owned(),
            id: format!("ex_{}", tv.turn_id),
            conversation_id: tv.conversation_id.clone(),
            prompt_format_id: tv
                .prompt_format_id
                .clone()
                .unwrap_or_else(|| "isr-pc-v2:route_json".to_owned()),
            context_messages_blob: prompt_blob,
            chosen: vec![TraceStep::Say {
                text: tv.spoken_text.clone(),
            }],
            rejected: None,
            weight: 1.0,
            persona_tag: "jarvis".to_owned(),
            interrupted: tv.outcome == Some(TurnOutcome::Interrupted),
            tools: tv.tool_calls.iter().map(|t| t.tool_name.clone()).collect(),
            source: tv
                .human_decision
                .clone()
                .or(tv.critic_status.clone())
                .unwrap_or_else(|| "live_clean".to_owned()),
            turn_id: tv.turn_id.clone(),
            margin: 0.0,
            agreement: 1.0,
        };

        match conversation_split(&tv.conversation_id) {
            "train" => train_rows.push(example),
            "dev" => dev_rows.push(example),
            _ => confirm_rows.push(example),
        }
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

    let manifest = SnapshotManifest {
        schema: "isr.dataset-manifest/v1".to_owned(),
        snapshot_id: snapshot_id.to_owned(),
        created_at: Utc::now(),
        head_seq: tape.head_seq()?,
        train_rows: train_rows.len(),
        dev_rows: dev_rows.len(),
        confirm_rows: confirm_rows.len(),
        excluded_private_or_tombstoned: excluded,
        file_sha256s: hashes,
    };
    let raw = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(dest_dir.join("MANIFEST.json"), raw).map_err(|e| e.to_string())?;
    Ok(manifest)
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
}
