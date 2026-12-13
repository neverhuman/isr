//! Export collected voice turns + Teacher reviews into `mlx_lm.lora` SFT (`train.jsonl`,
//! `valid.jsonl`) and DPO preference (`preferences.jsonl`) training sets.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use isr_core::{ChatMessage, ChatRole, DatasetEntry, TeacherReview, TurnRecord};
use serde::Serialize;

use crate::store::DatasetStore;

#[derive(Debug, Clone, Default, Serialize)]
pub struct ExportSummary {
    pub total_turns: usize,
    pub reviewed_turns: usize,
    pub interrupted_turns: usize,
    pub sft_train_rows: usize,
    pub sft_valid_rows: usize,
    pub dpo_preference_rows: usize,
    pub mean_e2e_ms: f64,
}

#[derive(Debug, Serialize)]
struct MlxSftRow {
    messages: Vec<ChatMessage>,
}

#[derive(Debug, Serialize)]
struct DpoPreferenceRow {
    prompt: Vec<ChatMessage>,
    chosen: String,
    rejected: String,
    turn_id: String,
    was_interrupted: bool,
}

/// Join append-only ledger entries and export `sft/train.jsonl`, `sft/valid.jsonl`, and
/// `dpo/preferences.jsonl` inside `out_dir`.
pub fn export_mlx_datasets(store: &DatasetStore, out_dir: &Path) -> Result<ExportSummary, String> {
    export_filtered(store, out_dir, |_| Ok(true))
}

/// Consult the owning Tape before emitting any legacy training examples.
pub fn export_filtered(
    store: &DatasetStore,
    out_dir: &Path,
    include: impl Fn(&str) -> Result<bool, String>,
) -> Result<ExportSummary, String> {
    let entries = store.read_all()?;
    let mut turns: Vec<TurnRecord> = Vec::new();
    let mut commits = HashMap::new();
    let mut reviews: HashMap<String, TeacherReview> = HashMap::new();
    let mut overrides: HashMap<String, (bool, Option<String>)> = HashMap::new();

    for entry in entries {
        match entry {
            DatasetEntry::Turn(t) => {
                if include(&t.turn_id)? {
                    turns.push(*t);
                }
            }
            DatasetEntry::AsrCommitUpdate {
                turn_id,
                asr_commit,
                ..
            } => {
                // JSR often finishes before the voice turn is appended.
                commits.insert(turn_id, asr_commit);
            }
            DatasetEntry::TeacherReview(r) => {
                reviews.insert(r.turn_id.clone(), *r);
            }
            DatasetEntry::HumanOverride {
                turn_id,
                train_worthy,
                edited_ideal_response,
            } => {
                overrides.insert(turn_id, (train_worthy, edited_ideal_response));
            }
        }
    }

    let sft_dir = out_dir.join("sft");
    let dpo_dir = out_dir.join("dpo");
    std::fs::create_dir_all(&sft_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&dpo_dir).map_err(|e| e.to_string())?;

    let mut sft_rows = Vec::new();
    let mut dpo_rows = Vec::new();
    let mut interrupted = 0usize;
    let mut e2e_sum = 0.0f64;

    for turn in &turns {
        if turn.was_interrupted {
            interrupted += 1;
        }
        e2e_sum += turn.latencies.e2e_speech_to_audio_ms;

        let rev = reviews.get(&turn.turn_id);
        let ov = overrides.get(&turn.turn_id);
        let train_worthy = match (ov, rev) {
            (Some((tw, _)), _) => *tw,
            (None, Some(r)) => r.train_worthy,
            (None, None) => false,
        };
        if !train_worthy {
            continue;
        }

        // Keeping a turn makes it eligible for review. It does not supply an ideal reply.
        let target_assistant = if let Some((_, Some(edited))) = ov {
            edited.clone()
        } else if let Some(r) = rev {
            if let Some(route) = &r.should_have_routed {
                let q = route
                    .arguments
                    .get("query")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                format!("[[ROUTE:{}|{}]]", route.name, q)
            } else {
                r.ideal_response.clone()
            }
        } else {
            continue;
        };
        if matches!(target_assistant.trim(), "" | "[private]" | "[redacted]") {
            continue;
        }

        // Upgrade the final user message with higher-accuracy commit ASR if available.
        let mut prompt = turn.prompt_messages.clone();
        if let Some(commit_text) = commits.get(&turn.turn_id).or(turn.asr_commit.as_ref()) {
            if let Some(last_user) = prompt.iter_mut().rev().find(|m| m.role == ChatRole::User) {
                // Preserve the exact state, tool and memory prefix that the model saw.
                if !matches!(commit_text.trim(), "" | "[private]" | "[redacted]") {
                    if let Some(prefix) = last_user.content.strip_suffix(&turn.asr_live) {
                        last_user.content = format!("{prefix}{commit_text}");
                    }
                }
            }
        }

        let mut sft_messages = prompt.clone();
        sft_messages.push(ChatMessage::new(ChatRole::Assistant, &target_assistant));
        sft_rows.push(MlxSftRow {
            messages: sft_messages,
        });

        let fast_clean = turn.fast_response_full.trim();
        if !fast_clean.is_empty() && fast_clean != target_assistant.trim() {
            dpo_rows.push(DpoPreferenceRow {
                prompt,
                chosen: target_assistant,
                rejected: fast_clean.to_owned(),
                turn_id: turn.turn_id.clone(),
                was_interrupted: turn.was_interrupted,
            });
        }
    }

    // Deterministic 90/10 train/valid split (keep at least 1 valid row when >= 2 rows).
    let valid_count = if sft_rows.len() >= 2 {
        (sft_rows.len() / 10).max(1)
    } else {
        0
    };
    let train_count = sft_rows.len().saturating_sub(valid_count);

    let mut train_f = File::create(sft_dir.join("train.jsonl")).map_err(|e| e.to_string())?;
    let mut valid_f = File::create(sft_dir.join("valid.jsonl")).map_err(|e| e.to_string())?;
    for (i, row) in sft_rows.iter().enumerate() {
        let line = serde_json::to_string(row).map_err(|e| e.to_string())?;
        if i < train_count {
            writeln!(train_f, "{line}").map_err(|e| e.to_string())?;
        } else {
            writeln!(valid_f, "{line}").map_err(|e| e.to_string())?;
        }
    }

    let mut dpo_f = File::create(dpo_dir.join("preferences.jsonl")).map_err(|e| e.to_string())?;
    for row in &dpo_rows {
        let line = serde_json::to_string(row).map_err(|e| e.to_string())?;
        writeln!(dpo_f, "{line}").map_err(|e| e.to_string())?;
    }

    let summary = ExportSummary {
        total_turns: turns.len(),
        reviewed_turns: reviews.len(),
        interrupted_turns: interrupted,
        sft_train_rows: train_count,
        sft_valid_rows: valid_count,
        dpo_preference_rows: dpo_rows.len(),
        mean_e2e_ms: if turns.is_empty() {
            0.0
        } else {
            e2e_sum / turns.len() as f64
        },
    };
    let summary_json = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
    std::fs::write(out_dir.join("summary.json"), summary_json).map_err(|e| e.to_string())?;

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use isr_core::{LatencyStats, TeacherScores};

    #[test]
    fn human_keep_requires_a_target_and_later_discard_removes_both_exports() {
        let base = std::env::temp_dir().join(format!("isr-export-label-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let store = DatasetStore::open(&base).unwrap();
        let out = base.join("exports");
        let turn = TurnRecord::new(
            "t1".into(),
            "s1".into(),
            "User request".into(),
            vec![ChatMessage::new(ChatRole::User, "User request")],
            vec![],
            "model".into(),
            "Fast reply".into(),
            "Fast reply".into(),
            false,
            None,
            None,
            LatencyStats::default(),
        );
        store.append(&DatasetEntry::Turn(Box::new(turn))).unwrap();
        let label = |train_worthy: bool, edited: Option<&str>| {
            store
                .append(&DatasetEntry::HumanOverride {
                    turn_id: "t1".into(),
                    train_worthy,
                    edited_ideal_response: edited.map(str::to_owned),
                })
                .unwrap();
            let summary = export_mlx_datasets(&store, &out).unwrap();
            (
                summary.sft_train_rows + summary.sft_valid_rows,
                summary.dpo_preference_rows,
            )
        };
        assert_eq!(label(true, None), (0, 0));
        assert_eq!(label(true, Some("[private]")), (0, 0));
        assert_eq!(label(true, Some("Better answer")), (1, 1));
        assert_eq!(label(false, None), (0, 0));
        assert_eq!(label(true, None), (0, 0));
        assert_eq!(label(true, Some("Final answer")), (1, 1));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn exports_mlx_sft_and_dpo_from_append_only_ledger() {
        let base = std::env::temp_dir().join(format!("isr-export-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let store = DatasetStore::open(&base).expect("open store");

        for i in 0..3 {
            let tid = format!("turn-{i}");
            let turn = TurnRecord::new(
                tid.clone(),
                "sess-1".into(),
                format!("live transcript {i}"),
                vec![
                    ChatMessage::new(ChatRole::System, "You are concise."),
                    ChatMessage::new(ChatRole::User, format!("live transcript {i}")),
                ],
                vec![],
                "Qwen3.5-4B-4bit".into(),
                format!("Verbose fast reply number {i} with extra filler."),
                format!("Verbose fast reply {i}"),
                i == 1,
                if i == 1 { Some(1200) } else { None },
                None,
                LatencyStats {
                    e2e_speech_to_audio_ms: 420.0,
                    ..Default::default()
                },
            );
            store
                .append(&DatasetEntry::Turn(Box::new(turn)))
                .expect("append turn");
            store
                .append(&DatasetEntry::AsrCommitUpdate {
                    turn_id: tid.clone(),
                    asr_commit: format!("refined commit transcript {i}"),
                    asr_words: vec![],
                    commit_ms: 45.0,
                })
                .expect("append commit");
            store
                .append(&DatasetEntry::TeacherReview(Box::new(TeacherReview {
                    turn_id: tid,
                    teacher_model: "claude-sonnet-4-5".into(),
                    reviewed_at_utc: Utc::now(),
                    ideal_response: format!("Crisp human spoken answer {i}."),
                    should_have_routed: None,
                    scores: TeacherScores {
                        helpfulness: 5,
                        naturalness: 5,
                        conciseness: 5,
                        interruption_recovery: 5,
                    },
                    critique: "Shorter and more natural.".into(),
                    memory_updates: vec![],
                    train_worthy: true,
                })))
                .expect("append review");
        }

        let out = base.join("exports");
        let summary = export_mlx_datasets(&store, &out).expect("export");
        assert_eq!(summary.total_turns, 3);
        assert_eq!(summary.reviewed_turns, 3);
        assert_eq!(summary.interrupted_turns, 1);
        assert_eq!(summary.sft_train_rows, 2);
        assert_eq!(summary.sft_valid_rows, 1);
        assert_eq!(summary.dpo_preference_rows, 3);

        let train_raw =
            std::fs::read_to_string(out.join("sft/train.jsonl")).expect("read train.jsonl");
        assert!(train_raw.contains("refined commit transcript 0"));
        assert!(train_raw.contains("Crisp human spoken answer 0."));

        // Human override rejecting turn-0 and editing turn-1 takes precedence on re-export.
        store
            .append(&DatasetEntry::HumanOverride {
                turn_id: "turn-0".into(),
                train_worthy: false,
                edited_ideal_response: None,
            })
            .expect("append reject override");
        store
            .append(&DatasetEntry::HumanOverride {
                turn_id: "turn-1".into(),
                train_worthy: true,
                edited_ideal_response: Some("Human-curated gold spoken reply.".into()),
            })
            .expect("append edit override");
        let summary2 = export_mlx_datasets(&store, &out).expect("re-export");
        assert_eq!(summary2.sft_train_rows + summary2.sft_valid_rows, 2);
        let train2 = std::fs::read_to_string(out.join("sft/train.jsonl")).expect("read train2");
        assert!(!train2.contains("Crisp human spoken answer 0."));
        assert!(train2.contains("Human-curated gold spoken reply."));

        let _ = std::fs::remove_dir_all(&base);
    }
}
