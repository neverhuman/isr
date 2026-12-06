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
        writeln!(f, "{line}").map_err(|e| e.to_string())?;
        f.sync_data().map_err(|e| e.to_string())
    }

    pub fn read_all(&self) -> Result<Vec<DatasetEntry>, String> {
        if !self.turns_path.is_file() {
            return Ok(Vec::new());
        }
        let file = File::open(&self.turns_path)
            .map_err(|e| format!("failed to read {}: {e}", self.turns_path.display()))?;
        let raw_lines: Vec<String> = BufReader::new(file)
            .lines()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let last_non_empty = raw_lines.iter().rposition(|l| !l.trim().is_empty());
        let mut entries = Vec::new();
        for (line_no, line) in raw_lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<DatasetEntry>(trimmed) {
                Ok(e) => entries.push(e),
                Err(e) if Some(line_no) == last_non_empty => {
                    // F2 / D5: Tolerate a single truncated trailing line from a crash mid-write.
                    eprintln!(
                        "[isr-store] warning: ignoring truncated trailing line {} in {}: {e}",
                        line_no + 1,
                        self.turns_path.display()
                    );
                }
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
}

pub struct TeacherWorker {
    store: DatasetStore,
    tx: mpsc::Sender<WorkerJob>,
    rx: mpsc::Receiver<TeacherWorkerEvent>,
}

impl TeacherWorker {
    pub fn spawn(store: DatasetStore, client: TeacherClient) -> Self {
        let (job_tx, mut job_rx) = mpsc::channel::<WorkerJob>(256);
        let (ev_tx, ev_rx) = mpsc::channel::<TeacherWorkerEvent>(256);
        let store_bg = store.clone();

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
                        commit_cache.insert(turn_id, (asr_commit, asr_words, commit_ms));
                    }
                    WorkerJob::Turn(mut turn) => {
                        if let Some((commit_text, words, ms)) = commit_cache.remove(&turn.turn_id) {
                            turn.asr_commit = Some(commit_text);
                            turn.asr_words = words;
                            turn.latencies.asr_commit_ms = Some(ms);
                        }
                        if !client.is_enabled() {
                            continue;
                        }
                        match client.review_turn(&turn).await {
                            Ok(Some(review)) => {
                                if let Err(e) = store_bg
                                    .append(&DatasetEntry::TeacherReview(Box::new(review.clone())))
                                {
                                    let _ = ev_tx
                                        .send(TeacherWorkerEvent::Error {
                                            turn_id: turn.turn_id.clone(),
                                            message: format!("review persist error: {e}"),
                                        })
                                        .await;
                                    continue;
                                }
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
            store,
            tx: job_tx,
            rx: ev_rx,
        }
    }

    /// Persist the completed turn durably BEFORE enqueueing async Teacher review (D5 / F2).
    pub fn submit_turn(&self, turn: TurnRecord) {
        if let Err(e) = self
            .store
            .append(&DatasetEntry::Turn(Box::new(turn.clone())))
        {
            eprintln!("[isr-store] failed to persist turn {}: {e}", turn.turn_id);
        }
        let _ = self.tx.try_send(WorkerJob::Turn(Box::new(turn)));
    }

    pub fn submit_commit_update(
        &self,
        turn_id: String,
        asr_commit: String,
        asr_words: Vec<AsrWordInfo>,
        commit_ms: f64,
    ) {
        if let Err(e) = self.store.append(&DatasetEntry::AsrCommitUpdate {
            turn_id: turn_id.clone(),
            asr_commit: asr_commit.clone(),
            asr_words: asr_words.clone(),
            commit_ms,
        }) {
            eprintln!("[isr-store] failed to persist commit update {turn_id}: {e}");
        }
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
        if let Err(e) = self.store.append(&DatasetEntry::HumanOverride {
            turn_id: turn_id.clone(),
            train_worthy,
            edited_ideal_response,
        }) {
            eprintln!("[isr-store] failed to persist human override {turn_id}: {e}");
        }
    }

    pub fn poll_event(&mut self) -> Option<TeacherWorkerEvent> {
        self.rx.try_recv().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isr_core::{ChatMessage, ChatRole, LatencyStats};

    #[test]
    fn d5_tolerates_truncated_trailing_jsonl_line() {
        let base = std::env::temp_dir().join(format!("isr-d5-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let store = DatasetStore::open(&base).expect("open store");
        let turn = TurnRecord::new(
            "t1".into(),
            "s1".into(),
            "hello".into(),
            vec![ChatMessage::new(ChatRole::User, "hello")],
            vec![],
            "mock".into(),
            "hi there".into(),
            "hi there".into(),
            false,
            None,
            None,
            LatencyStats::default(),
        );
        store
            .append(&DatasetEntry::Turn(Box::new(turn)))
            .expect("append valid turn");
        let mut f = OpenOptions::new()
            .append(true)
            .open(store.turns_path())
            .expect("open raw");
        writeln!(f, "{{\"kind\":\"turn\",\"truncated\":").expect("write torn tail");

        let entries = store.read_all().expect("read_all tolerates torn tail");
        assert_eq!(entries.len(), 1);
        let _ = std::fs::remove_dir_all(&base);
    }
}
