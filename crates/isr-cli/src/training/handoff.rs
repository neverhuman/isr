//! Explicit local handoff of a single retained ASR input and its original context.
//! Imported suggestions stay on Tape and never produce an approval or dataset override.

use super::{supplements, Evidence};
use isr_core::{sha256_hex, ChatRole, TapePayload, TurnOutcome};
use isr_tape::TapeStore;
use isr_teacher::DatasetStore;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

const MAX_REPORT_BYTES: usize = 64 * 1024;

#[derive(Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(super) struct Report {
    turn_id: String,
    clip_sha256: String,
    prompt_sha256: String,
    pub(super) asr_model: String,
    pub(super) transcript: String,
    pub(super) reviewer: String,
    pub(super) critique: String,
    pub(super) target: String,
}

impl Report {
    fn read(file: &Path) -> Result<(Self, Vec<u8>), String> {
        if !file.is_file() {
            return Err("Expected a local JSON review file".into());
        }
        let mut bytes = Vec::new();
        File::open(file)
            .map_err(|e| e.to_string())?
            .take((MAX_REPORT_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() > MAX_REPORT_BYTES {
            return Err("Review exceeds 64 KiB".into());
        }
        let report: Report = serde_json::from_slice(&bytes).map_err(|e| {
            format!(
                "Invalid review JSON at line {}, column {}",
                e.line(),
                e.column()
            )
        })?;
        Ok((report, bytes))
    }

    pub(super) fn validate(
        &self,
        turn: &str,
        clip_sha256: &str,
        prompt_sha256: &str,
    ) -> Result<(), String> {
        if self.turn_id != turn
            || self.clip_sha256 != clip_sha256
            || self.prompt_sha256 != prompt_sha256
        {
            return Err(
                "Review does not match this turn, retained audio and original prompt".into(),
            );
        }
        for (name, text, limit) in [
            ("turn_id", &self.turn_id, 512),
            ("asr_model", &self.asr_model, 512),
            ("reviewer", &self.reviewer, 512),
            ("transcript", &self.transcript, 32 * 1024),
            ("critique", &self.critique, 32 * 1024),
            ("target", &self.target, 32 * 1024),
        ] {
            if text.len() > limit
                || matches!(text.trim(), "" | "[private]" | "[redacted]")
                || text
                    .chars()
                    .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
            {
                return Err(format!("Invalid or missing review field {name}"));
            }
        }
        Ok(())
    }
}

fn eligible(store: &TapeStore, dataset: &DatasetStore, turn: &str) -> Result<Evidence, String> {
    if store.is_private_mode()? || store.is_tombstoned(turn)? {
        return Err("Training evidence is unavailable".into());
    }
    let extra = supplements(dataset)?.remove(turn).unwrap_or_default();
    let data = Evidence::read(store, turn, extra)?.ok_or("Missing or unavailable training turn")?;
    if !matches!(
        data.view.outcome,
        Some(TurnOutcome::Completed | TurnOutcome::Interrupted)
    ) || data.row.label == Some(false)
        || matches!(
            data.view.human_decision.as_deref(),
            Some("discarded" | "bad")
        )
    {
        return Err(
            "Review requires a completed or interrupted turn that has not been discarded".into(),
        );
    }
    if !data.messages.iter().any(|m| {
        m.role == ChatRole::User && !matches!(m.content.trim(), "" | "[private]" | "[redacted]")
    }) {
        return Err("Original prompt unavailable".into());
    }
    Ok(data)
}

// Only the PCM payload participates in the clip digest. WAV headers are for the ASR reader.
fn pins(data: &Evidence) -> Result<(&str, &str), String> {
    let clip = data
        .row
        .clip_sha
        .as_deref()
        .ok_or("No verified retained audio")?;
    let prompt = data
        .view
        .prompt_blob_sha256
        .as_deref()
        .ok_or("No original prompt")?;
    let pcm = data.pcm.as_deref().ok_or("Missing retained audio")?;
    let (start, end) = data.extent.ok_or("Missing sample extent")?;
    if start >= end
        || (end - start).checked_mul(2) != Some(pcm.len() as u64)
        || sha256_hex(pcm) != clip
    {
        return Err("Retained audio failed verification".into());
    }
    Ok((clip, prompt))
}

fn private_file(path: &Path) -> Result<File, String> {
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
        .open(path)
        .map_err(|e| format!("Create {}: {e}", path.display()))
}

pub(crate) fn export(
    store: &TapeStore,
    dataset: &DatasetStore,
    turn: &str,
    out: &Path,
) -> Result<(), String> {
    if !cfg!(unix) {
        return Err("Private training export requires Unix file permissions".into());
    }
    let revision = store.turn_revisions();
    let data = eligible(store, dataset, turn)?;
    let (clip_sha256, prompt_sha256) = pins(&data)?;
    let (start, end) = data.extent.ok_or("Missing sample extent")?;
    let pcm: Vec<i16> = data
        .pcm
        .as_deref()
        .ok_or("Missing retained audio")?
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let template = Report {
        turn_id: turn.to_owned(),
        clip_sha256: clip_sha256.to_owned(),
        prompt_sha256: prompt_sha256.to_owned(),
        ..Default::default()
    };
    let (persona, mission) = data.profile.as_ref().map(|(p, m)| (p, m)).unzip();
    let record = serde_json::json!({
        "schema": "isr.training-review-input/v1",
        "turn_id": turn,
        "turn": data.view,
        "prompt_messages": data.messages,
        "prompt_sha256": prompt_sha256,
        "persona_sha256": persona,
        "mission_sha256": mission,
        "persona": data.row.persona,
        "goals": data.row.goals,
        "state": data.row.state,
        "route": data.row.route,
        "generated": data.row.generated,
        "spoken": data.row.spoken,
        "clip_sha256": clip_sha256,
        "clip_format": "ASR input, mono PCM16LE, SHA-256 excludes WAV header",
        "sample_rate_hz": 16000,
        "sample_start": start,
        "sample_end": end,
        "status": data.row.status,
        "reviewer": data.row.reviewer,
        "critique": data.row.critique,
        "target": data.row.target,
        "offline_asr": data.row.offline_asr,
    });
    let mut dir = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        dir.mode(0o700);
    }
    dir.create(out)
        .map_err(|e| format!("Create new private review directory {}: {e}", out.display()))?;
    let wav = out.join("clip.wav");
    let result = (|| {
        // Reserve the WAV with owner-only permissions before XSR reopens it.
        drop(private_file(&wav)?);
        xsr_audio::write_wav_pcm16(&wav, 16_000, &pcm).map_err(|e| e.to_string())?;
        serde_json::to_writer_pretty(private_file(&out.join("record.json"))?, &record)
            .map_err(|e| e.to_string())?;
        serde_json::to_writer_pretty(private_file(&out.join("review.json"))?, &template)
            .map_err(|e| e.to_string())?;
        if store.turn_revisions() != revision
            || store.is_private_mode()?
            || store.is_tombstoned(turn)?
        {
            return Err("Turn changed during export. Retry with current evidence".to_owned());
        }
        Ok(())
    })();
    if result.is_err() {
        for name in ["clip.wav", "record.json", "review.json"] {
            let _ = fs::remove_file(out.join(name));
        }
        let _ = fs::remove_dir(out);
    }
    result
}

pub(crate) fn import(store: &TapeStore, dataset: &DatasetStore, file: &Path) -> Result<(), String> {
    let (report, bytes) = Report::read(file)?;
    let revision = store.turn_revisions();
    let data = eligible(store, dataset, &report.turn_id)?;
    let (clip, prompt) = pins(&data)?;
    report.validate(&data.view.turn_id, clip, prompt)?;
    if store.turn_revisions() != revision
        || store.is_private_mode()?
        || store.is_tombstoned(&report.turn_id)?
    {
        return Err("Turn changed during review import".into());
    }
    let report_blob_sha256 = store.put_blob(&bytes)?;
    if report_blob_sha256 != sha256_hex(&bytes) {
        return Err("Review persistence unavailable".into());
    }
    store.append(
        data.view.session_id,
        data.view.conversation_id,
        Some(report.turn_id),
        0,
        uuid::Uuid::new_v4().to_string(),
        "isr-cli::training",
        TapePayload::TrainingReview { report_blob_sha256 },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn review_cannot_supply_approval_or_bypass_evidence_and_size_checks() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let clip = sha256_hex(b"clip");
        let prompt = sha256_hex(b"prompt");
        let mut json = serde_json::json!({
            "turn_id": "turn",
            "clip_sha256": clip,
            "prompt_sha256": prompt,
            "asr_model": "local-asr",
            "transcript": "What did you hear?",
            "reviewer": "local-reviewer",
            "critique": "Avoid repetition.",
            "target": "I heard your question."
        });
        let read = |value: &serde_json::Value| {
            fs::write(file.path(), serde_json::to_vec(value).unwrap()).unwrap();
            Report::read(file.path()).map(|(report, _)| report)
        };
        let report = read(&json).unwrap();
        report.validate("turn", &clip, &prompt).unwrap();
        assert!(report.validate("other", &clip, &prompt).is_err());
        assert!(report.validate("turn", &prompt, &prompt).is_err());
        assert!(report.validate("turn", &clip, &clip).is_err());
        for bad in [" ", "[redacted]", "escape\x1b", &"x".repeat(32769)] {
            json["target"] = bad.into();
            assert!(read(&json)
                .unwrap()
                .validate("turn", &clip, &prompt)
                .is_err());
        }
        json["target"] = "x".repeat(MAX_REPORT_BYTES).into();
        assert!(read(&json).is_err());
        json["target"] = "Valid".into();
        json["train_worthy"] = true.into();
        assert!(read(&json).is_err());
    }
}
