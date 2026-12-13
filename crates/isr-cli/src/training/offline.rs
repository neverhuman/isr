//! Local second-pass ASR. Only model installation may access the network.
//! Never give the recognizer the live answer, state or provisional transcript.
use super::{
    queue::{self, Queue, Stage},
    supplements, Evidence, Supplement, WaveWord,
};
use isr_tape::{offline_transcript_path, training::TrainingReader};
use isr_teacher::DatasetStore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const MODEL: &str = "Whisper large-v3";
const WEIGHTS: &str = "ggml-large-v3.bin";
const DIGEST: &str = "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2";
const RECIPE: &str = "whisper.cpp-v1.9.6/en/beam5/word-v1";
const SETUP: &str = "Run bash ops/install-training-asr.sh from the ISR checkout";

#[derive(Serialize, Deserialize)]
pub(super) struct Transcript {
    turn_id: String,
    clip_sha256: String,
    prompt_sha256: String,
    pub(super) asr_model: String,
    model_sha256: String,
    recipe: String,
    decoded_at_utc: String,
    pub(super) transcript: String,
    pub(super) words: Vec<WaveWord>,
}

pub(super) fn cached(root: &Path, id: &str, clip: &str, prompt: &str) -> Option<Transcript> {
    let file = File::open(offline_transcript_path(root, id)).ok()?;
    if file.metadata().ok()?.len() > 65536 {
        return None;
    }
    let result: Transcript = serde_json::from_reader(file).ok()?;
    (result.turn_id == id
        && result.clip_sha256 == clip
        && result.prompt_sha256 == prompt
        && result.asr_model == MODEL
        && result.model_sha256 == DIGEST
        && result.recipe == RECIPE
        && result
            .words
            .iter()
            .map(|w| w.text.as_str())
            .eq(result.transcript.split_whitespace())
        && result
            .words
            .iter()
            .all(|w| w.confidence.is_none_or(|p| (0.0..=1.0).contains(&p)))
        && valid_text(&result.transcript))
    .then_some(result)
}

fn valid_text(text: &str) -> bool {
    !matches!(
        text.trim(),
        "" | "[private]" | "[redacted]" | "[BLANK_AUDIO]"
    ) && text.len() <= 32768
        && !text.chars().any(char::is_control)
}

struct Recognizer {
    cli: PathBuf,
    model: tempfile::NamedTempFile,
}
impl Recognizer {
    fn locate() -> Result<Self, String> {
        let home = std::env::var_os("HOME").ok_or("Missing HOME")?;
        let cache = PathBuf::from(home).join(".cache/isr/training-asr");
        let cli = cache.join("bin/whisper-cli");
        let external = Path::new("/Volumes/playground/isr/training-asr").join(WEIGHTS);
        let model = if let Some(dir) =
            std::env::var_os("ISR_TRAINING_MODEL_DIR").filter(|s| !s.is_empty())
        {
            PathBuf::from(dir).join(WEIGHTS)
        } else if external.is_file() {
            external
        } else {
            cache.join(WEIGHTS)
        };
        if !cli.is_file() || !model.is_file() {
            return Err(format!(
                "Missing local Whisper model or executable. {SETUP}"
            ));
        }
        let mut file = File::open(&model).map_err(|e| e.to_string())?;
        // Check and stage in one sequential read. A removable drive can take over
        // a minute per load. Every decoder sees the same verified bytes.
        let mut model = tempfile::NamedTempFile::new().map_err(|e| e.to_string())?;
        let mut sha = Sha256::new();
        let mut buf = vec![0u8; 1024 * 1024];
        loop {
            let n = file.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            sha.update(&buf[..n]);
            model
                .write_all(&buf[..n])
                .map_err(|e| format!("Stage model: {e}"))?;
        }
        if format!("{:x}", sha.finalize()) != DIGEST {
            return Err(format!(
                "Whisper large-v3 weight checksum mismatch. {SETUP}"
            ));
        }
        Ok(Self { cli, model })
    }

    fn decode(&self, pcm: &[u8]) -> Result<(String, Vec<WaveWord>), String> {
        // The child only receives an anonymous WAV on stdin. Keep text in a
        // private temporary directory and never forward user speech to logs.
        let header =
            xsr_audio::wav::wav_pcm16_header(16000, pcm.len() / 2).map_err(|e| e.to_string())?;
        let mut wav = tempfile::tempfile().map_err(|e| e.to_string())?;
        wav.write_all(&header)
            .and_then(|()| wav.write_all(pcm))
            .and_then(|()| wav.rewind())
            .map_err(|e| e.to_string())?;
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let out = dir.path().join("decoded");
        let status = Command::new(&self.cli)
            .arg("-m")
            .arg(self.model.path())
            .args([
                "-l", "en", "-bs", "5", "-t", "4", "-np", "-ojf", "-ml", "1", "-sow", "-of",
            ])
            .arg(&out)
            .args(["-f", "-"])
            .stdin(Stdio::from(wav))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|e| format!("Start local whisper-cli: {e}"))?;
        if !status.success() {
            return Err(format!("whisper-cli exited with {status}"));
        }
        let json = fs::read(out.with_extension("json"))
            .map_err(|e| format!("Read Whisper output: {e}"))?;
        parse_output(&json, (pcm.len() as u64).div_ceil(32))
    }
}

#[derive(Deserialize)]
struct WhisperOutput {
    transcription: Vec<Segment>,
}
#[derive(Deserialize)]
struct Segment {
    text: String,
    offsets: Offsets,
    tokens: Vec<Token>,
}
#[derive(Deserialize)]
struct Offsets {
    from: i64,
    to: i64,
}
#[derive(Deserialize)]
struct Token {
    id: i64,
    text: String,
    p: Option<f32>,
}

pub(super) fn parse_output(
    json: &[u8],
    duration_ms: u64,
) -> Result<(String, Vec<WaveWord>), String> {
    let output: WhisperOutput =
        serde_json::from_slice(json).map_err(|_| "Invalid Whisper result")?;
    let mut text = String::new();
    let mut words = Vec::new();
    for seg in output.transcription {
        text.push_str(&seg.text);
        let word = seg.text.trim();
        if word.is_empty() {
            continue;
        }
        // -ml 1 -sow returns one segment per word. Special timestamp and
        // punctuation tokens must not depress the lexical confidence.
        let confidence = seg
            .tokens
            .iter()
            .filter(|t| t.id >= 0 && t.id < 50257 && t.text.chars().any(char::is_alphanumeric))
            .filter_map(|t| t.p.filter(|p| (0.0..=1.0).contains(p)))
            .reduce(f32::min);
        let from = seg.offsets.from;
        let end = seg.offsets.to.min(duration_ms as i64);
        let timed = from >= 0 && end > from;
        words.push(WaveWord {
            text: word.to_owned(),
            confidence,
            start_ms: timed.then_some(from as u64),
            end_ms: timed.then_some(end as u64),
        });
    }
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if !valid_text(&text) {
        return Err("No usable speech in ASR result".into());
    }
    // Do not project a confidence onto the wrong word if the decoder ever
    // splits a token differently from the transcript.
    if !words
        .iter()
        .map(|w| w.text.as_str())
        .eq(text.split_whitespace())
    {
        words = super::untimed(&text);
    }
    Ok((text, words))
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct Summary {
    pub decoded: usize,
    pub cached: usize,
    pub skipped: usize,
    pub failed: usize,
    pub last_error: Option<String>,
}

fn read_turn(
    reader: &TrainingReader,
    root: &Path,
    id: &str,
    extra: Supplement,
) -> Result<Option<Evidence>, String> {
    let events = reader.events(id)?;
    let evidence = Evidence::from_events(root, id, &events, extra, |sha| reader.blob(sha))?;
    Ok(
        evidence
            .filter(|e| !e.row.active && e.row.label != Some(false) && e.row.clip_sha.is_some()),
    )
}

fn persist(root: &Path, reader: &TrainingReader, result: &Transcript) -> Result<bool, String> {
    let id = &result.turn_id;
    let dest = offline_transcript_path(root, id);
    let mut f = tempfile::NamedTempFile::new_in(root.join("dataset/offline-asr"))
        .map_err(|e| e.to_string())?;
    serde_json::to_writer(&mut f, result).map_err(|e| e.to_string())?;
    f.as_file().sync_data().map_err(|e| e.to_string())?;
    // The voice process can complete, skip or redact a turn during decoding.
    let unchanged = || -> Result<bool, String> {
        Ok(
            read_turn(reader, root, id, Supplement::default())?.is_some_and(|e| {
                e.view.prompt_blob_sha256.as_ref() == Some(&result.prompt_sha256)
                    && e.row.clip_sha.as_ref() == Some(&result.clip_sha256)
                    && !e.row.offline_proposal
            }),
        )
    };
    if !unchanged()? {
        return Ok(false);
    }
    f.persist(&dest).map_err(|e| e.to_string())?;
    let check = unchanged();
    if !matches!(check, Ok(true)) {
        if let Err(e) = fs::remove_file(&dest) {
            if e.kind() != std::io::ErrorKind::NotFound {
                return Err(e.to_string());
            }
        }
    }
    check
}

pub(crate) fn run(root: &Path, turn: Option<&str>) -> Result<Summary, String> {
    process(root, turn, || {
        Recognizer::locate().map(|model| move |pcm: &[u8]| model.decode(pcm))
    })
}

#[cfg(test)]
pub(super) fn batch(
    root: &Path,
    turn: Option<&str>,
    decode: impl FnMut(&[u8]) -> Result<(String, Vec<WaveWord>), String>,
) -> Result<Summary, String> {
    process(root, turn, || Ok(decode))
}

fn process<D>(
    root: &Path,
    turn: Option<&str>,
    setup: impl FnOnce() -> Result<D, String>,
) -> Result<Summary, String>
where
    D: FnMut(&[u8]) -> Result<(String, Vec<WaveWord>), String>,
{
    let reader = TrainingReader::open(root)?;
    let _guard = queue::lock(root)?;
    let mut q = Queue {
        stage: Stage::Scanning,
        ..Default::default()
    };
    q.publish(root)?;
    let store = DatasetStore::open(root)?;
    let mut summary = Summary::default();
    let mut seen = std::collections::HashSet::new();
    let mut setup = Some(setup);
    let mut decoder = None;
    loop {
        // Drain a snapshot, then pick up newly arrived clips. No SQLite reader
        // or corpus-sized buffer stays live during model setup or decoding.
        let ids = match turn {
            Some(id) => vec![id.to_owned()],
            None => reader.ids()?,
        };
        let mut pending = Vec::new();
        let mut extras = supplements(&store)?;
        for id in ids {
            if !seen.insert(id.clone()) {
                continue;
            }
            match read_turn(&reader, root, &id, extras.remove(&id).unwrap_or_default())? {
                None => summary.skipped += 1,
                Some(e) if !e.row.offline_asr.is_empty() => summary.cached += 1,
                Some(_) => pending.push(id),
            }
        }
        if pending.is_empty() {
            break;
        }
        q.waiting = pending.len();
        if let Some(init) = setup.take() {
            q.stage = Stage::Loading;
            q.publish(root)?;
            fs::create_dir_all(root.join("dataset/offline-asr")).map_err(|e| e.to_string())?;
            decoder = Some(init()?);
        }
        let decode = decoder.as_mut().ok_or("Missing local decoder")?;
        for id in pending {
            q.waiting -= 1;
            // Recheck privacy and eligibility after potentially slow model I/O.
            let Some(e) = read_turn(&reader, root, &id, Supplement::default())?
                .filter(|e| e.row.offline_asr.is_empty())
            else {
                summary.skipped += 1;
                continue;
            };
            q.stage = Stage::Decoding;
            q.current = Some(queue::key(&id));
            q.publish(root)?;
            let (transcript, words) = match decode(e.pcm.as_deref().ok_or("Missing audio")?) {
                Ok(text) => text,
                Err(error) => {
                    summary.failed += 1;
                    q.failed.push(queue::key(&id));
                    summary.last_error = Some(error);
                    continue;
                }
            };
            let result = Transcript {
                turn_id: id,
                clip_sha256: e.row.clip_sha.ok_or("Missing clip hash")?,
                prompt_sha256: e.view.prompt_blob_sha256.ok_or("Missing prompt hash")?,
                asr_model: MODEL.into(),
                model_sha256: DIGEST.into(),
                recipe: RECIPE.into(),
                decoded_at_utc: chrono::Utc::now().to_rfc3339(),
                transcript,
                words,
            };
            if persist(root, &reader, &result)? {
                summary.decoded += 1;
            } else {
                summary.skipped += 1;
            }
            q.done = summary.decoded;
        }
        if turn.is_some() {
            break;
        }
        q.stage = Stage::Scanning;
        q.current = None;
        q.publish(root)?;
    }
    q.stage = Stage::Idle;
    q.current = None;
    q.publish(root)?;
    Ok(summary)
}
