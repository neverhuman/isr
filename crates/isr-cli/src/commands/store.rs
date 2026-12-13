//! Publish the label manifest last. An interrupted save can leave an orphan
//! WAV, never a live command referencing an unfinished recording.
use super::{acoustic, Entry, Index};
use isr_core::sha256_hex;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const MAX_BYTES: u64 = 8 * 1024 * 1024;
pub const LIMIT: usize = 16000 * 6;
pub const WINDOW: usize = 10;
const VOLUME: &str = "/Volumes/playground";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    pub sha256: String,
    pub session: String,
    pub recorded_utc: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    version: u32,
    pub(crate) revision: u64,
    pub entries: Vec<Entry>,
}
impl Default for Manifest {
    fn default() -> Self {
        Self {
            version: 1,
            revision: 0,
            entries: Entry::seeded(),
        }
    }
}

#[derive(Clone)]
pub struct Store {
    base: PathBuf,
    name: String,
    // Only live across this TUI's background saves. No derived voice data on disk.
    features: Arc<Mutex<HashMap<String, acoustic::Features>>>,
}
pub struct Library {
    pub manifest: Manifest,
    pub index: Index,
    pub classifier: acoustic::Classifier,
    pub sample_count: usize,
    pub(super) training_time: Duration,
}
impl Library {
    pub fn builtin() -> Self {
        let manifest = Manifest::default();
        Self {
            index: Index::build(&manifest.entries).expect("unambiguous built-ins"),
            manifest,
            classifier: acoustic::Classifier::default(),
            sample_count: 0,
            training_time: Duration::ZERO,
        }
    }
}
pub enum Update {
    Load,
    Init,
    Edit(Entry),
    Record { label: String, takes: Vec<Vec<i16>> },
    Remove(String),
}

impl Store {
    pub fn configured() -> Result<Self, String> {
        let name = std::env::var("ISR_COMMAND_SET").unwrap_or_else(|_| "personal".into());
        if name.is_empty()
            || name.len() > 48
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return Err("Invalid ISR_COMMAND_SET".into());
        }
        Ok(Self {
            base: PathBuf::from(VOLUME),
            name,
            features: Default::default(),
        })
    }
    pub fn root(&self) -> PathBuf {
        self.base.join("isr/commands").join(&self.name)
    }
    fn prepare(&self, create: bool) -> Result<PathBuf, String> {
        #[cfg(unix)]
        if self.base == Path::new(VOLUME) {
            use std::os::unix::fs::MetadataExt;
            if !fs::symlink_metadata(&self.base).is_ok_and(|v| {
                v.is_dir() && fs::metadata("/Volumes").is_ok_and(|vol| v.dev() != vol.dev())
            }) {
                return Err("Connect the playground drive to use voice training.".into());
            }
        }
        let mut path = self.base.clone();
        for component in ["isr", "commands", &self.name, "clips"] {
            path.push(component);
            if create && !path.try_exists().map_err(io)? {
                fs::create_dir(&path).map_err(io)?;
            }
            if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
                return Err("Mount playground and run isr commands init.".into());
            }
        }
        Ok(self.root())
    }
    fn manifest(&self, create: bool) -> Result<Manifest, String> {
        let path = self.prepare(create)?.join("commands.json");
        let mut m: Manifest = if create && !path.try_exists().map_err(io)? {
            Manifest::default()
        } else {
            serde_json::from_slice(&read(&path, MAX_BYTES)?)
                .map_err(|_| "Invalid command manifest")?
        };
        if m.version != 1 || m.entries.len() > 256 {
            return Err("Unsupported command manifest".into());
        }
        let mut ids = HashSet::new();
        let mut hashes = HashSet::new();
        for e in &m.entries {
            if !ids.insert(e.id.as_str()) {
                return Err("Duplicate command ID".into());
            }
            for clip in &e.clips {
                if clip.sha256.len() != 64
                    || !clip.sha256.bytes().all(|b| b.is_ascii_hexdigit())
                    || !hashes.insert(&clip.sha256)
                {
                    return Err("Duplicate or invalid command recording".into());
                }
            }
        }
        let new: Vec<_> = Entry::seeded()
            .into_iter()
            .filter(|e| !ids.contains(e.id.as_str()))
            .collect();
        m.entries.extend(new);
        Index::build(&m.entries)?;
        Ok(m)
    }
    pub fn labels(&self) -> Result<Vec<Entry>, String> {
        self.manifest(false).map(|m| m.entries)
    }
    pub(crate) fn recording(&self, clip: &Clip) -> Result<Vec<i16>, String> {
        unpack(&verified_wave(&self.prepare(false)?, clip)?)
    }
    /// Verify each active recording even on a cache hit. Rebuild the cache
    /// from the current window so removed and superseded features drop out.
    pub(crate) fn samples(
        &self,
        manifest: &Manifest,
    ) -> Result<Vec<(String, acoustic::Features)>, String> {
        let mut cache = self
            .features
            .lock()
            .map_err(|_| "Command feature cache unavailable")?;
        let mut previous = std::mem::take(&mut *cache);
        let mut samples = Vec::new();
        let root = self.prepare(false)?;
        for e in &manifest.entries {
            for c in e.clips.iter().rev().take(WINDOW) {
                let features = match previous.remove(&c.sha256) {
                    Some(features) => {
                        verified_wave(&root, c)?;
                        features
                    }
                    None => acoustic::features(&self.recording(c)?),
                };
                cache.insert(c.sha256.clone(), features.clone());
                samples.push((e.id.clone(), features));
            }
        }
        Ok(samples)
    }
    fn library(&self, manifest: Manifest) -> Result<Library, String> {
        let index = Index::build(&manifest.entries)?;
        let samples = self.samples(&manifest)?;
        let sample_count = samples.len();
        let start = Instant::now();
        let classifier = acoustic::Classifier::train(samples);
        Ok(Library {
            index,
            manifest,
            sample_count,
            classifier,
            training_time: start.elapsed(),
        })
    }
    pub fn apply(&self, expected: &Manifest, update: Update) -> Result<Library, String> {
        if matches!(update, Update::Load) {
            return self.library(self.manifest(false)?);
        }
        let init = matches!(update, Update::Init);
        let root = self.prepare(init)?;
        let guard = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(root.join(".lock"))
            .map_err(io)?;
        guard
            .try_lock()
            .map_err(|_| "Another command edit is in progress")?;
        let mut m = self.manifest(init)?;
        if !init && &m != expected {
            return Err("Commands changed on disk. Reload before editing.".into());
        }
        let mut removed = vec![];
        let mut staged = vec![];
        match update {
            Update::Load => unreachable!(),
            Update::Init => {}
            Update::Remove(id) => {
                let e = m
                    .entries
                    .iter_mut()
                    .find(|e| e.id == id)
                    .ok_or("Unknown command")?;
                removed = std::mem::take(&mut e.clips);
                if e.personal() {
                    m.entries.retain(|e| e.id != id);
                }
            }
            Update::Edit(mut e) => {
                if !e.personal() || !e.clips.is_empty() {
                    return Err("Expected a personal label".into());
                }
                if let Some(item) = m.entries.iter_mut().find(|x| x.id == e.id) {
                    if item.action != e.action {
                        return Err("Add a new command to change its action".into());
                    }
                    e.clips = std::mem::take(&mut item.clips);
                    *item = e;
                } else {
                    m.entries.insert(0, e);
                }
            }
            Update::Record { label, takes } => {
                if !(5..=10).contains(&takes.len()) {
                    return Err("Save 5–10 takes together".into());
                }
                let session = uuid::Uuid::new_v4();
                let mut seen: HashSet<_> = m
                    .entries
                    .iter()
                    .flat_map(|e| e.clips.iter().map(|c| c.sha256.clone()))
                    .collect();
                let item = m
                    .entries
                    .iter_mut()
                    .find(|e| e.id == label)
                    .ok_or("Unknown command")?;
                for pcm in takes {
                    if pcm.len() > LIMIT || !acoustic::usable(&acoustic::features(&pcm)) {
                        return Err("Unusable take. Record this command again.".into());
                    }
                    let mut data = xsr_audio::wav::wav_pcm16_header(16000, pcm.len())
                        .map_err(|e| e.to_string())?
                        .to_vec();
                    data.extend(pcm.into_iter().flat_map(i16::to_le_bytes));
                    let sha = sha256_hex(&data);
                    if !seen.insert(sha.clone()) {
                        return Err("Identical take. Record distinct repetitions.".into());
                    }
                    staged.push((clip_path(&root, &sha), data));
                    item.clips.push(Clip {
                        sha256: sha,
                        session: session.to_string(),
                        recorded_utc: chrono::Utc::now().to_rfc3339(),
                    });
                }
            }
        }
        if m.entries.len() > 256 {
            return Err("Maximum number of labels reached".into());
        }
        Index::build(&m.entries)?;
        m.revision = m.revision.checked_add(1).ok_or("Invalid revision")?;
        let bytes = serde_json::to_vec_pretty(&m).map_err(|e| e.to_string())?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("Command manifest is full".into());
        }
        for (path, data) in staged {
            publish(&path, &data)?;
        }
        let lib = self.library(m)?;
        publish(&root.join("commands.json"), &bytes)?;
        let mut cleanup_failed = false;
        for old in removed {
            if let Err(e) = fs::remove_file(clip_path(&root, &old.sha256)) {
                cleanup_failed |= e.kind() != std::io::ErrorKind::NotFound;
            }
        }
        if cleanup_failed {
            return Err("Command removed. Inspect clips for an orphaned WAV.".into());
        }
        Ok(lib)
    }
}
fn io(e: std::io::Error) -> String {
    format!("Command storage · {e}")
}
fn verified_wave(root: &Path, clip: &Clip) -> Result<Vec<u8>, String> {
    if clip.sha256.len() != 64 || !clip.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Invalid command recording".into());
    }
    let wav = read(&clip_path(root, &clip.sha256), (LIMIT * 2 + 44) as u64)?;
    if sha256_hex(&wav) != clip.sha256 {
        return Err("Recording failed checksum verification".into());
    }
    Ok(wav)
}
fn clip_path(root: &Path, sha: &str) -> PathBuf {
    root.join("clips").join(format!("{sha}.wav"))
}
fn read(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    if !fs::symlink_metadata(path).map_err(io)?.is_file() {
        return Err("Expected a regular command file".into());
    }
    let mut buf = Vec::new();
    File::open(path)
        .map_err(io)?
        .take(limit + 1)
        .read_to_end(&mut buf)
        .map_err(io)?;
    if buf.len() as u64 > limit {
        return Err("Command file too large".into());
    }
    Ok(buf)
}
fn publish(path: &Path, data: &[u8]) -> Result<(), String> {
    let mut f =
        tempfile::NamedTempFile::new_in(path.parent().ok_or("Missing directory")?).map_err(io)?;
    f.write_all(data).map_err(io)?;
    f.as_file().sync_all().map_err(io)?;
    f.persist(path).map_err(|e| e.to_string())?;
    Ok(())
}
fn unpack(wav: &[u8]) -> Result<Vec<i16>, String> {
    if wav.len() <= 44
        || !wav.len().is_multiple_of(2)
        || wav[..44]
            != xsr_audio::wav::wav_pcm16_header(16000, (wav.len() - 44) / 2)
                .map_err(|e| e.to_string())?
    {
        return Err("Expected a mono 16 kHz command WAV".into());
    }
    Ok(wav[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect())
}

#[cfg(test)]
mod tests;
