//! Retained input lives alongside the dataset. Tape references stay immutable:
//! their digest, never an event-supplied relative path, locates the bytes.
use super::{get_blob_locked, put_blob_locked, sha256_hex, TapeStore};
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub(super) fn directory(root: &Path) -> Result<PathBuf, String> {
    let dataset = root.join("dataset");
    // Distinguish a new local installation from a disconnected external drive.
    // Keep the symlink in the path so mkdir cannot recreate its target locally.
    match fs::symlink_metadata(&dataset) {
        Ok(meta) if meta.is_dir() || (meta.is_symlink() && dataset.is_dir()) => {}
        Ok(_) => {
            return Err(format!(
                "Dataset unavailable at {}. Reconnect the drive.",
                dataset.display()
            ))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(format!("Inspect dataset {}: {e}", dataset.display())),
    }
    Ok(dataset.join("audio/sha256"))
}

pub(super) fn read(root: &Path, digest: &str) -> Result<Option<Vec<u8>>, String> {
    let bytes = match get_blob_locked(&root.join("blobs/sha256"), digest)? {
        Some(bytes) => Some(bytes),
        None => get_blob_locked(&directory(root)?, digest)?,
    };
    if bytes.as_deref().is_some_and(|b| sha256_hex(b) != digest) {
        return Err("Tape blob digest mismatch".into());
    }
    Ok(bytes)
}

pub(super) fn remove(path: &Path) -> Result<usize, String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(1),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(0),
        Err(e) => Err(format!("Remove {}: {e}", path.display())),
    }
}

impl TapeStore {
    pub fn put_training_clip(&self, bytes: &[u8]) -> Result<String, String> {
        let _clips = self
            .clip_mutations
            .lock()
            .map_err(|_| "clip lock poisoned")?;
        let guard = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
        if guard.private_mode {
            return Ok(sha256_hex(b"[private]"));
        }
        put_blob_locked(&directory(&guard.root)?, bytes)
    }

    /// Explicit, resumable relocation under the store's writer lease. Copy and
    /// verify the entire set before retiring any source. Serialize with clip
    /// writes and redaction, without holding the Tape writer during file reads.
    pub fn migrate_training_clips(&self) -> Result<usize, String> {
        let _clips = self
            .clip_mutations
            .lock()
            .map_err(|_| "clip lock poisoned")?;
        let (root, digests) = {
            let guard = self.inner.lock().map_err(|_| "tape store mutex poisoned")?;
            if guard.private_mode {
                return Err("Training unavailable in private mode".into());
            }
            let mut stmt = guard.conn.prepare(
                "SELECT DISTINCT json_extract(raw_json, '$.payload.sha256') FROM events e
                 WHERE kind='audio.clip_ref'
                   AND json_extract(raw_json, '$.payload.channel') NOT IN ('[private]', '[redacted]')
                   AND NOT EXISTS (SELECT 1 FROM tombstones WHERE target_id=e.turn_id)"
            ).map_err(|e| e.to_string())?;
            let digests = stmt
                .query_map([], |r| r.get::<_, String>(0))
                .map_err(|e| e.to_string())?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            (guard.root.clone(), digests)
        };
        let legacy = root.join("blobs/sha256");
        let audio = directory(&root)?;
        let mut copied = Vec::new();
        for sha in digests {
            let Some(bytes) = get_blob_locked(&legacy, &sha)? else {
                continue;
            };
            if sha256_hex(&bytes) != sha {
                return Err(format!("Legacy audio digest mismatch: {sha}"));
            }
            put_blob_locked(&audio, &bytes)?;
            let subdir = audio.join(&sha[..2]);
            let dest = subdir.join(&sha);
            let source = legacy.join(&sha[..2]).join(&sha);
            if fs::canonicalize(&dest).map_err(|e| e.to_string())?
                == fs::canonicalize(&source).map_err(|e| e.to_string())?
            {
                return Err("Dataset clip resolves to its legacy source".into());
            }
            let verified = fs::read(&dest).map_err(|e| format!("Read copied clip: {e}"))?;
            if sha256_hex(&verified) != sha {
                return Err(format!("Copied audio digest mismatch: {sha}"));
            }
            File::open(&dest)
                .and_then(|file| file.sync_all())
                .map_err(|e| format!("Sync copied clip: {e}"))?;
            #[cfg(unix)]
            File::open(&subdir)
                .and_then(|dir| dir.sync_all())
                .map_err(|e| format!("Sync clip directory: {e}"))?;
            copied.push((source, dest));
        }
        if self.is_private_mode()? {
            return Err("Training unavailable in private mode".into());
        }
        for (source, dest) in &copied {
            // A removable volume can disappear between the two phases.
            if !dest.is_file() {
                return Err(format!(
                    "Verified clip no longer available: {}",
                    dest.display()
                ));
            }
            remove(source)?;
        }
        Ok(copied.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{offline_transcript_path, training::TrainingReader};
    use isr_core::TapePayload;

    fn record(store: &TapeStore, id: &str, digest: &str) {
        store
            .append(
                "s",
                "c",
                Some(id.into()),
                0,
                "trace",
                "test",
                TapePayload::AudioClipRef {
                    channel: "mic-pcm16le-16000".into(),
                    relpath: "never-follow-event-paths".into(),
                    sha256: digest.to_owned(),
                    sample_start: 0,
                    sample_end: 1,
                },
            )
            .unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn disconnected_dataset_fails_before_redaction_and_never_falls_back() {
        let root = std::env::temp_dir().join(format!("isr-clip-{}", uuid::Uuid::new_v4()));
        let store = TapeStore::open(&root).unwrap();
        let drive = root.join("mounted");
        let gone = root.join("unmounted");
        fs::create_dir(&drive).unwrap();
        std::os::unix::fs::symlink(&drive, root.join("dataset")).unwrap();
        let reader = TrainingReader::open(&root).unwrap();
        let digest = store.put_training_clip(&[3, 4]).unwrap();
        record(&store, "test", &digest);
        let audio = drive.join("audio/sha256").join(&digest[..2]).join(&digest);
        assert_eq!(fs::read(&audio).unwrap(), [3, 4]);
        assert!(get_blob_locked(&root.join("blobs/sha256"), &digest)
            .unwrap()
            .is_none());
        let receipt = offline_transcript_path(&root, "test");
        fs::create_dir(receipt.parent().unwrap()).unwrap();
        fs::write(&receipt, b"receipt").unwrap();
        let head = store.verify_chain().unwrap().head_sha256;
        fs::rename(&drive, &gone).unwrap();
        assert!(store.get_blob(&digest).is_err());
        assert!(reader.blob(&digest).is_err());
        assert!(store.put_training_clip(&[7, 8]).is_err());
        assert!(store.migrate_training_clips().is_err());
        assert!(store.redact_turn("test", "request").is_err());
        assert!(!store.is_tombstoned("test").unwrap());
        assert_eq!(store.verify_chain().unwrap().head_sha256, head);
        assert!(!drive.exists());
        store.set_private_mode(true).unwrap();
        assert_eq!(
            store.put_training_clip(&[1, 2]).unwrap(),
            sha256_hex(b"[private]")
        );
        store.set_private_mode(false).unwrap();
        fs::rename(&gone, &drive).unwrap();
        assert_eq!(store.get_blob(&digest).unwrap().unwrap(), [3, 4]);
        assert_eq!(reader.blob(&digest).unwrap().unwrap(), [3, 4]);
        assert!(store.get_blob(&sha256_hex(&[7, 8])).unwrap().is_none());
        assert!(store.get_blob(&sha256_hex(&[1, 2])).unwrap().is_none());
        assert_eq!(store.redact_turn("test", "request").unwrap(), 1);
        assert!(!audio.exists() && !receipt.exists());
        assert!(store.verify_chain().unwrap().valid);
        drop(reader);
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn migration_resumes_verified_copies_and_preserves_sources_on_corruption() {
        let root = std::env::temp_dir().join(format!("isr-move-{}", uuid::Uuid::new_v4()));
        let store = TapeStore::open(&root).unwrap();
        let reader = TrainingReader::open(&root).unwrap();
        let a = store.put_blob(&[1, 2]).unwrap();
        let b = store.put_blob(&[3, 4]).unwrap();
        let unrelated = store.put_blob(b"prompt").unwrap();
        record(&store, "a", &a);
        record(&store, "a", &a);
        record(&store, "b", &b);
        let head = store.verify_chain().unwrap().head_sha256;
        let legacy = root.join("blobs/sha256");
        let src = legacy.join(&b[..2]).join(&b);
        let dest = directory(&root).unwrap().join(&b[..2]).join(&b);
        fs::write(&src, [0, 0]).unwrap();
        assert!(store.migrate_training_clips().is_err());
        assert!(legacy.join(&a[..2]).join(&a).exists() && src.exists());
        fs::write(&src, [3, 4]).unwrap();
        // A previously interrupted copy must be checked before reuse.
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(&dest, [5, 6]).unwrap();
        assert!(store.migrate_training_clips().is_err());
        assert!(legacy.join(&a[..2]).join(&a).exists() && src.exists());
        fs::write(&dest, [3, 4]).unwrap();
        assert_eq!(store.migrate_training_clips().unwrap(), 2);
        assert_eq!(store.migrate_training_clips().unwrap(), 0);
        assert!(!src.exists() && !legacy.join(&a[..2]).join(&a).exists());
        assert_eq!(
            get_blob_locked(&legacy, &unrelated).unwrap().unwrap(),
            b"prompt"
        );
        assert_eq!(store.get_blob(&a).unwrap().unwrap(), [1, 2]);
        assert_eq!(reader.blob(&b).unwrap().unwrap(), [3, 4]);
        assert_eq!(store.verify_chain().unwrap().head_sha256, head);
        fs::write(&dest, [0, 0]).unwrap();
        assert!(reader.blob(&b).is_err());
        assert!(store.get_blob(&b).is_err());
        drop(reader);
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }
}
