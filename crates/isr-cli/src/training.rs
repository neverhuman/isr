//! Local, turn-keyed review of the evidence collected by ISR.
use isr_core::{
    sha256_hex, ChatMessage, ChatRole, DatasetEntry, DeliveryEvidenceGrade, TapePayload,
    TurnOutcome, TurnView,
};
use isr_tape::{TapeQuery, TapeStore};
use isr_teacher::DatasetStore;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

mod handoff;
pub(crate) use handoff::{export, import};

const WINDOW: usize = 48;
type Rows = Result<Vec<TrainingRow>, String>;

#[derive(Clone, Debug, Default)]
pub(crate) struct ReviewFeed {
    pub rows: Vec<TrainingRow>,
    pub selected: Option<String>,
    pub scroll: u16,
    pub error: Option<String>,
    pub retain_audio: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct TrainingRow {
    pub turn_id: String,
    pub time: String,
    pub status: String,
    pub route: String,
    pub audio: String,
    pub live: String,
    pub refined: String,
    pub state: String,
    pub persona: String,
    pub goals: String,
    pub model: String,
    pub generated: String,
    pub spoken: String,
    pub target: String,
    pub reviewer: String,
    pub critique: String,
    pub label: Option<bool>,
    pub latency_ms: Option<f64>,
    pub interrupted: bool,
    pub clip_sha: Option<String>,
    pub offline_asr: String,
    pub active: bool,
}

impl ReviewFeed {
    pub fn current(&self) -> Option<&TrainingRow> {
        match &self.selected {
            None => self.rows.first(),
            Some(id) => self.rows.iter().find(|row| row.turn_id == *id),
        }
    }

    fn select(&mut self, delta: isize) {
        let i = self
            .selected
            .as_ref()
            .and_then(|id| self.rows.iter().position(|row| row.turn_id == *id))
            .unwrap_or(0);
        if let Some(row) = self.rows.get(
            i.saturating_add_signed(delta)
                .min(self.rows.len().saturating_sub(1)),
        ) {
            self.selected = Some(row.turn_id.clone());
            self.scroll = 0;
        }
    }
    pub fn older(&mut self) {
        self.select(1);
    }
    pub fn newer(&mut self) {
        self.select(-1);
    }
    pub fn follow(&mut self) {
        self.selected = None;
        self.scroll = 0;
    }
}

#[derive(Default)]
pub(crate) struct ReviewLoader {
    observed: Option<u64>,
    privacy: u64,
    pending: Option<oneshot::Receiver<Rows>>,
    next: Option<Instant>,
}

impl ReviewLoader {
    pub fn invalidate(&mut self) {
        self.observed = None;
        self.pending = None;
        self.next = None;
    }

    /// On the TUI thread only inspect atomics and poll the result. No file reads per frame.
    pub fn tick(&mut self, feed: &mut ReviewFeed, tape: &TapeStore, dataset: &DatasetStore) {
        let (revision, privacy) = tape.turn_revisions();
        if self.privacy != privacy {
            self.privacy = privacy;
            self.invalidate();
            feed.rows.clear();
            feed.follow();
        }
        if let Some(rx) = &mut self.pending {
            let result = match rx.try_recv() {
                Ok(rows) => rows,
                Err(oneshot::error::TryRecvError::Empty) => return,
                Err(oneshot::error::TryRecvError::Closed) => Err("Review reader stopped".into()),
            };
            self.pending = None;
            match result {
                Ok(rows) => {
                    feed.error = None;
                    if feed.selected.is_none()
                        && feed.rows.first().map(|r| &r.turn_id) != rows.first().map(|r| &r.turn_id)
                    {
                        feed.scroll = 0;
                    }
                    feed.rows = rows;
                    if feed.current().is_none() {
                        feed.follow();
                    }
                }
                Err(e) => {
                    feed.rows.clear();
                    feed.error = Some(e);
                    self.observed = None;
                    self.next = Some(Instant::now() + Duration::from_secs(2));
                }
            }
        }
        if self.observed == Some(revision) || self.next.is_some_and(|at| Instant::now() < at) {
            return;
        }
        self.next = Some(Instant::now() + Duration::from_millis(300));
        self.observed = Some(revision);
        let (tx, rx) = oneshot::channel();
        self.pending = Some(rx);
        let tape = tape.clone();
        let dataset = dataset.clone();
        tokio::task::spawn_blocking(move || {
            let _ = tx.send(load_rows(&tape, &dataset));
        });
    }
}

#[derive(Default)]
struct Supplement {
    teacher: Option<Box<isr_core::TeacherReview>>,
    record: Option<Box<isr_core::TurnRecord>>,
    label: Option<bool>,
    edit: Option<String>,
}

// Only supplement Tape-backed turns. Bound the legacy ledger read regardless of recording age.
fn supplements(dataset: &DatasetStore) -> Result<HashMap<String, Supplement>, String> {
    let mut map = HashMap::<String, Supplement>::new();
    let file = match std::fs::File::open(dataset.turns_path()) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(map),
        other => other.map_err(|e| e.to_string())?,
    };
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut reader = BufReader::new(file);
    const TAIL: u64 = 4 * 1024 * 1024;
    if len > TAIL {
        reader
            .seek(SeekFrom::Start(len - TAIL - 1))
            .map_err(|e| e.to_string())?;
        reader.skip_until(b'\n').map_err(|e| e.to_string())?;
    }
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<DatasetEntry>(&line) {
            Ok(DatasetEntry::TeacherReview(review)) => {
                let id = review.turn_id.clone();
                map.entry(id).or_default().teacher = Some(review);
            }
            Ok(DatasetEntry::Turn(record)) => {
                let id = record.turn_id.clone();
                map.entry(id).or_default().record = Some(record);
            }
            Ok(DatasetEntry::HumanOverride {
                turn_id,
                edited_ideal_response,
                train_worthy,
            }) => {
                let item = map.entry(turn_id).or_default();
                item.edit = edited_ideal_response;
                item.label = Some(train_worthy);
            }
            Ok(DatasetEntry::AsrCommitUpdate { .. }) => {}
            Err(_) if !line.ends_with('\n') => break,
            Err(_) => return Err("Invalid training ledger entry".into()),
        }
    }
    Ok(map)
}

fn load_rows(tape: &TapeStore, dataset: &DatasetStore) -> Rows {
    let privacy = tape.turn_revisions().1;
    let ids = tape.recent_model_ids(WINDOW)?;
    if ids.is_empty() {
        return Ok(vec![]);
    }
    let mut extras = supplements(dataset)?;
    let mut rows = Vec::new();
    for id in ids {
        if rows.iter().any(|row: &TrainingRow| row.turn_id == id) {
            continue;
        }
        if let Some(evidence) = Evidence::read(tape, &id, extras.remove(&id).unwrap_or_default())? {
            rows.push(evidence.row);
        }
    }
    if tape.turn_revisions().1 != privacy || tape.is_private_mode()? {
        rows.clear();
    }
    Ok(rows)
}

struct Evidence {
    row: TrainingRow,
    view: TurnView,
    messages: Vec<ChatMessage>,
    profile: Option<(String, String)>,
    pcm: Option<Vec<u8>>,
    extent: Option<(u64, u64)>,
}

fn verified_blob(tape: &TapeStore, sha: &str) -> Result<Vec<u8>, String> {
    let bytes = tape.get_blob(sha)?.ok_or("missing blob")?;
    if sha256_hex(&bytes) != sha {
        return Err("digest mismatch".into());
    }
    Ok(bytes)
}

fn guidance(messages: &[ChatMessage], preview: Option<&str>) -> (String, String, String) {
    let sys = messages
        .first()
        .filter(|m| m.role == ChatRole::System)
        .map_or("", |m| m.content.as_str());
    let (prefix, standing) = sys
        .split_once("\nStanding system state:\n")
        .unwrap_or((sys, ""));
    let guide = prefix
        .split("\nAvailable tools (")
        .next()
        .unwrap_or_default()
        .split("\nPromoted lessons:")
        .next()
        .unwrap_or_default();
    let (persona, goals) = guide.split_once("\nRules:\n").unwrap_or((guide, ""));
    let state = [standing.trim(), preview.unwrap_or_default().trim()]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    (persona.trim().into(), goals.trim().into(), state)
}

/// Dataset rows are append-only and may outlive the matching Tape evidence.
pub(crate) fn export_dataset(
    tape: &TapeStore,
    dataset: &DatasetStore,
    out: &std::path::Path,
) -> Result<isr_teacher::ExportSummary, String> {
    if tape.is_private_mode()? {
        return Err("Exit private mode to export".into());
    }
    isr_teacher::export::export_filtered(dataset, out, |id| {
        if tape.is_tombstoned(id)? {
            return Ok(false);
        }
        Ok(tape.project_turn(id)?.is_none_or(|v| {
            v.outcome != Some(TurnOutcome::Private)
                && !matches!(v.human_decision.as_deref(), Some("discarded" | "bad"))
        }))
    })
}

fn eligible(view: &TurnView) -> bool {
    !matches!(view.asr_live_raw.as_str(), "" | "[private]" | "[redacted]")
        && matches!(
            view.outcome,
            None | Some(TurnOutcome::Completed | TurnOutcome::Interrupted)
        )
        && view
            .prompt_blob_sha256
            .as_deref()
            .is_some_and(|h| h != sha256_hex(b"[private]") && h != sha256_hex(b"[redacted]"))
}

pub fn reviewable(tape: &TapeStore, id: &str) -> Result<(), String> {
    if tape.is_private_mode()?
        || tape.is_tombstoned(id)?
        || !tape
            .project_turn(id)?
            .is_some_and(|v| eligible(&v) && v.closed_seq.is_some())
    {
        return Err("Turn unavailable for review".into());
    }
    Ok(())
}

impl Evidence {
    fn read(tape: &TapeStore, id: &str, extra: Supplement) -> Result<Option<Self>, String> {
        if tape.is_private_mode()? || tape.is_tombstoned(id)? {
            return Ok(None);
        }
        let events = tape.query_events(&TapeQuery {
            turn_id: Some(id.into()),
            limit: 10000,
            ..Default::default()
        })?;
        let Some(view) = TurnView::project(id, &events).filter(eligible) else {
            return Ok(None);
        };
        let mut extent = None;
        let mut clip = None;
        let mut profile = None;
        let mut route = String::new();
        let mut report = None;
        let mut edit = extra.edit;
        let mut label = extra.label;
        for event in &events {
            match &event.payload {
                TapePayload::AsrEndpoint {
                    mic_sample_start,
                    mic_sample_end,
                    ..
                } => extent = Some((*mic_sample_start, *mic_sample_end)),
                TapePayload::AudioClipRef {
                    channel,
                    sha256,
                    sample_start,
                    sample_end,
                    ..
                } if channel == "mic-pcm16le-16000" => {
                    clip = Some((*sample_start, *sample_end, sha256))
                }
                TapePayload::ProfileBound {
                    persona_sha256,
                    mission_sha256,
                    ..
                } => profile = Some((persona_sha256.clone(), mission_sha256.clone())),
                TapePayload::RouteDecision {
                    target_role,
                    speculative: false,
                    ..
                } => route = target_role.clone(),
                TapePayload::TrainingReview { report_blob_sha256 } => {
                    report = Some(report_blob_sha256)
                }
                TapePayload::HumanLabel {
                    target_turn_id,
                    decision,
                    edited_text,
                    ..
                } if target_turn_id == id => {
                    match decision.as_str() {
                        "accepted" | "good" | "edited" => label = Some(true),
                        "discarded" | "bad" => label = Some(false),
                        _ => continue,
                    }
                    edit = edited_text.clone();
                }
                _ => {}
            }
        }
        let prompt_sha = view.prompt_blob_sha256.as_deref().unwrap_or_default();
        let messages: Vec<ChatMessage> = verified_blob(tape, prompt_sha)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        let (persona, goals, state) = guidance(&messages, view.state_digest_preview.as_deref());
        let latency = view.latencies.e2e_speech_to_audio_ms;
        let mut row = TrainingRow {
            turn_id: id.into(),
            time: view
                .opened_at
                .with_timezone(&chrono::Local)
                .format("%H:%M:%S")
                .to_string(),
            status: match (view.closed_seq, messages.is_empty(), extent) {
                (_, true, _) => "Prompt unavailable",
                (None, ..) => "Open",
                (_, _, None) => "Typed",
                _ => "Recorded",
            }
            .into(),
            active: view.closed_seq.is_none() || messages.is_empty(),
            route,
            persona,
            goals,
            state,
            model: view.model_id.clone().unwrap_or_default(),
            live: view.asr_live_raw.clone(),
            refined: view.asr_commit.clone().unwrap_or_default(),
            latency_ms: (latency > 0.).then_some(latency),
            interrupted: view.outcome == Some(TurnOutcome::Interrupted),
            label,
            generated: format!("{} {}", view.spoken_text, view.unspoken_text)
                .trim()
                .into(),
            spoken: match view.evidence_grade {
                Some(DeliveryEvidenceGrade::PipeBuffered) => "Buffered only · unconfirmed".into(),
                Some(DeliveryEvidenceGrade::HeadlessSilent) => "No device playback".into(),
                _ if view.played_samples > 0 => format!(
                    "{}  ({} ms rendered)",
                    view.spoken_text,
                    view.played_samples / 16
                ),
                _ => String::new(),
            },
            ..Default::default()
        };
        if let Some(record) = extra.record.filter(|r| {
            !messages.is_empty() && r.session_id == view.session_id && r.prompt_messages == messages
        }) {
            row.generated = record.fast_response_full;
            if let Some(state) = record.served_state.filter(|s| !s.trim().is_empty()) {
                row.state = state.trim().to_owned();
            }
        }
        if let Some(t) = extra.teacher {
            row.target = t.ideal_response;
            row.reviewer = format!(
                "{} · suggests {}",
                t.teacher_model,
                if t.train_worthy { "keep" } else { "skip" }
            );
            row.critique = t.critique;
        }
        let mut pcm = None;
        row.audio = match clip {
            None if extent.is_none() => "Typed input".into(),
            None => "No ASR clip retained".into(),
            Some((a, b, sha)) => match verified_blob(tape, sha) {
                Ok(bytes)
                    if extent == Some((a, b))
                        && a < b
                        && (b - a).checked_mul(2) == Some(bytes.len() as u64) =>
                {
                    pcm = Some(bytes);
                    row.clip_sha = Some(sha.clone());
                    format!(
                        "ASR input · {:.2} s · 16 kHz · {}",
                        (b - a) as f64 / 16000.,
                        &sha[..12]
                    )
                }
                Err(e) if e == "missing blob" => "Missing ASR clip".into(),
                _ => "Invalid ASR clip".into(),
            },
        };
        if let Some(hash) = report {
            let valid = verified_blob(tape, hash)
                .ok()
                .and_then(|b| serde_json::from_slice::<handoff::Report>(&b).ok())
                .filter(|r| {
                    !messages.is_empty()
                        && row
                            .clip_sha
                            .as_deref()
                            .is_some_and(|sha| r.validate(id, sha, prompt_sha).is_ok())
                });
            if let Some(r) = valid {
                row.offline_asr = format!("{}  ·  {}", r.transcript, r.asr_model);
                row.target = r.target;
                row.critique = r.critique;
                row.reviewer = format!("{} · offline proposal", r.reviewer);
            } else {
                row.status = "Invalid offline review".into();
                row.active = true;
            }
        }
        if let Some(text) = edit.filter(|s| !s.trim().is_empty()) {
            if text == row.target && !row.offline_asr.is_empty() {
                row.reviewer = row
                    .reviewer
                    .replace(" · offline proposal", " · human approved");
            } else {
                row.target = text;
                row.reviewer = "Human edit".into();
            }
        }
        Ok(Some(Self {
            row,
            view,
            messages,
            profile,
            pcm,
            extent,
        }))
    }
}

#[cfg(test)]
mod tests;
