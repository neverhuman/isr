//! Append-only JSONL dataset ledger (`~/.local/share/isr/dataset/turns.jsonl`) and non-blocking
//! background Teacher review worker.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use isr_core::{AsrWordInfo, DatasetEntry, TeacherReview, TurnRecord};
use tokio::sync::mpsc;

use crate::providers::TeacherClient;

#[derive(Debug, Clone)]
pub struct DatasetStore {
    turns_path: PathBuf,
}

impl DatasetStore {
    pub fn open(data_dir: &Path) -> Result<Self, String> {
        let ds_dir = data_dir.join("dataset");
        std::fs::create_dir_all(&ds_dir)
            .map_err(|e| format!("failed to create {}: {e}", ds_dir.display()))?;
        Ok(Self {
            turns_path: ds_dir.join("turns.jsonl"),
        })
    }

    pub fn turns_path(&self) -> &Path {
        &self.turns_path
    }

    pub fn append(&self, entry: &DatasetEntry) -> Result<(), String> {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.turns_path)
            .map_err(|e| format!("failed to open {}: {e}", self.turns_path.display()))?;
        let line = serde_json::to_string(entry).map_err(|e| e.to_string())?;
        writeln!(f, "{line}").map_err(|e| e.to_string())
    }

    pub fn read_all(&self) -> Result<Vec<DatasetEntry>, String> {
        if !self.turns_path.is_file() {
            return Ok(Vec::new());
        }
        let file = File::open(&self.turns_path)
            .map_err(|e| format!("failed to read {}: {e}", self.turns_path.display()))?;
        let mut entries = Vec::new();
        for (line_no, line) in BufReader::new(file).lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<DatasetEntry>(trimmed) {
                Ok(e) => entries.push(e),
                Err(e) => {
                    return Err(format!(
                        "corrupt dataset line {} in {}: {e}",
                        line_no + 1,
                        self.turns_path.display()
                    ));
                }
            }
        }
        Ok(entries)
    }
}

#[derive(Debug, Clone)]
pub enum TeacherWorkerEvent {
    Reviewed(Box<TeacherReview>),
    Error { turn_id: String, message: String },
}

enum WorkerJob {
    Turn(Box<TurnRecord>),
    CommitUpdate {
        turn_id: String,
        asr_commit: String,
        asr_words: Vec<AsrWordInfo>,
        commit_ms: f64,
    },
    HumanOverride {
        turn_id: String,
        train_worthy: bool,
        edited_ideal_response: Option<String>,
    },
}

pub struct TeacherWorker {
    tx: mpsc::Sender<WorkerJob>,
    rx: mpsc::Receiver<TeacherWorkerEvent>,
}

impl TeacherWorker {
    pub fn spawn(store: DatasetStore, client: TeacherClient) -> Self {
        let (job_tx, mut job_rx) = mpsc::channel::<WorkerJob>(64);
        let (ev_tx, ev_rx) = mpsc::channel::<TeacherWorkerEvent>(64);

        tokio::spawn(async move {
            let mut commit_cache: std::collections::HashMap<
                String,
                (String, Vec<AsrWordInfo>, f64),
            > = std::collections::HashMap::new();

            while let Some(job) = job_rx.recv().await {
                match job {
                    WorkerJob::CommitUpdate {
                        turn_id,
                        asr_commit,
                        asr_words,
                        commit_ms,
                    } => {
                        let _ = store.append(&DatasetEntry::AsrCommitUpdate {
                            turn_id: turn_id.clone(),
                            asr_commit: asr_commit.clone(),
                            asr_words: asr_words.clone(),
                            commit_ms,
                        });
                        commit_cache.insert(turn_id, (asr_commit, asr_words, commit_ms));
                    }
                    WorkerJob::HumanOverride {
                        turn_id,
                        train_worthy,
                        edited_ideal_response,
                    } => {
                        let _ = store.append(&DatasetEntry::HumanOverride {
                            turn_id,
                            train_worthy,
                            edited_ideal_response,
                        });
                    }
                    WorkerJob::Turn(mut turn) => {
                        if let Some((commit_text, words, ms)) = commit_cache.remove(&turn.turn_id) {
                            turn.asr_commit = Some(commit_text);
                            turn.asr_words = words;
                            turn.latencies.asr_commit_ms = Some(ms);
                        }
                        if let Err(e) = store.append(&DatasetEntry::Turn(turn.clone())) {
                            let _ = ev_tx
                                .send(TeacherWorkerEvent::Error {
                                    turn_id: turn.turn_id.clone(),
                                    message: format!("dataset write error: {e}"),
                                })
                                .await;
                            continue;
                        }
                        if !client.is_enabled() {
                            continue;
                        }
                        match client.review_turn(&turn).await {
                            Ok(Some(review)) => {
                                let _ = store
                                    .append(&DatasetEntry::TeacherReview(Box::new(review.clone())));
                                let _ = ev_tx
                                    .send(TeacherWorkerEvent::Reviewed(Box::new(review)))
                                    .await;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                let _ = ev_tx
                                    .send(TeacherWorkerEvent::Error {
                                        turn_id: turn.turn_id.clone(),
                                        message: e,
                                    })
                                    .await;
                            }
                        }
                    }
                }
            }
        });

        Self {
            tx: job_tx,
            rx: ev_rx,
        }
    }

    /// Submit a completed turn without ever blocking the voice loop.
    pub fn submit_turn(&self, turn: TurnRecord) {
        let _ = self.tx.try_send(WorkerJob::Turn(Box::new(turn)));
    }

    pub fn submit_commit_update(
        &self,
        turn_id: String,
        asr_commit: String,
        asr_words: Vec<AsrWordInfo>,
        commit_ms: f64,
    ) {
        let _ = self.tx.try_send(WorkerJob::CommitUpdate {
            turn_id,
            asr_commit,
            asr_words,
            commit_ms,
        });
    }

    pub fn submit_human_override(
        &self,
        turn_id: String,
        train_worthy: bool,
        edited_ideal_response: Option<String>,
    ) {
        let _ = self.tx.try_send(WorkerJob::HumanOverride {
            turn_id,
            train_worthy,
            edited_ideal_response,
        });
    }

    pub fn poll_event(&mut self) -> Option<TeacherWorkerEvent> {
        self.rx.try_recv().ok()
    }
}
