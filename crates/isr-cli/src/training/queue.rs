//! Progress for a single local decoder. No utterances, prompts or raw IDs.
use isr_core::sha256_hex;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::Path;
use std::time::SystemTime;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Stage {
    #[default]
    Idle,
    Scanning,
    Loading,
    Decoding,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Queue {
    pub stage: Stage,
    pub current: Option<String>,
    pub waiting: usize,
    pub done: usize,
    pub failed: Vec<String>,
}

pub fn key(id: &str) -> String {
    sha256_hex(id.as_bytes())
}

const LOCK: &str = ".training-asr.lock";
const FILE: &str = ".training-asr.progress";

impl Queue {
    pub fn running(&self) -> bool {
        self.stage != Stage::Idle
    }
    pub(super) fn publish(&self, root: &Path) -> Result<(), String> {
        let mut f = tempfile::NamedTempFile::new_in(root).map_err(|e| e.to_string())?;
        serde_json::to_writer(&mut f, self).map_err(|e| e.to_string())?;
        f.persist(root.join(FILE)).map_err(|e| e.to_string())?;
        Ok(())
    }
}

pub(super) fn lock(root: &Path) -> Result<File, String> {
    let guard = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join(LOCK))
        .map_err(|e| format!("Cannot open Whisper queue: {e}"))?;
    guard
        .try_lock()
        .map_err(|e| format!("Whisper queue is busy: {e}"))?;
    Ok(guard)
}

#[derive(Default)]
pub(super) struct Snapshot {
    pub queue: Queue,
    pub changed: Option<SystemTime>,
}

pub(super) fn snapshot(root: &Path) -> Snapshot {
    let changed = root
        .join("dataset/offline-asr")
        .metadata()
        .and_then(|m| m.modified())
        .ok();
    let mut queue: Queue = File::open(root.join(FILE))
        .ok()
        .and_then(|f| serde_json::from_reader(f).ok())
        .unwrap_or_default();
    // Ignore a stale running indicator if the worker exited unexpectedly.
    if queue.running()
        && !File::open(root.join(LOCK))
            .is_ok_and(|f| matches!(f.try_lock_shared(), Err(std::fs::TryLockError::WouldBlock)))
    {
        queue.stage = Stage::Idle;
        queue.current = None;
        queue.waiting = 0;
    }
    Snapshot { queue, changed }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worker_crash_releases_queue_and_never_exposes_a_turn_id() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        let guard = lock(root).unwrap();
        assert!(lock(root).is_err());
        let queue = Queue {
            stage: Stage::Decoding,
            current: Some(key("private-id")),
            waiting: 12,
            ..Default::default()
        };
        queue.publish(root).unwrap();
        let snapshot1 = snapshot(root);
        assert!(snapshot1.queue.running());
        assert_eq!(snapshot1.queue.waiting, 12);
        assert!(!std::fs::read_to_string(root.join(FILE))
            .unwrap()
            .contains("private-id"));
        drop(guard);
        assert!(!snapshot(root).queue.running());
        assert!(snapshot(root).queue.current.is_none());
    }
}
