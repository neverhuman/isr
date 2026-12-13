//! Move a verified dataset across filesystems while Tape and offline ASR are idle.
//! The Tape index, writer lease and ASR lock always remain in the original root.

#[cfg(not(unix))]
pub(crate) fn move_dataset(_: &std::path::Path, _: &std::path::Path) -> Result<usize, String> {
    Err("Moving the training dataset requires Unix symlinks".into())
}

#[cfg(unix)]
pub(crate) use unix::move_dataset;

#[cfg(unix)]
mod unix {
    use isr_tape::TapeStore;
    use nix::libc;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use std::fs::{self, File};
    use std::io::{self, Error};
    use std::os::unix::fs::{symlink, DirBuilderExt, MetadataExt, OpenOptionsExt};
    use std::path::{Component, Path, PathBuf};

    // Sorted relative names put each directory before its children, including empty ones.
    type Manifest = BTreeMap<PathBuf, Option<[u8; 32]>>;

    fn read_file(path: &Path) -> io::Result<File> {
        let file = File::options()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.nlink() != 1 {
            return Err(Error::other(
                "Dataset files must be regular files without hard links",
            ));
        }
        Ok(file)
    }

    fn inventory(dir: &Path, hash_files: bool) -> io::Result<Manifest> {
        let root = fs::symlink_metadata(dir)?;
        if !root.is_dir() {
            return Err(Error::other("Expected an existing dataset directory"));
        }
        let mut entries = Manifest::new();
        let mut dirs = vec![PathBuf::new()];
        while let Some(relative) = dirs.pop() {
            for entry in fs::read_dir(dir.join(&relative))? {
                let entry = entry?;
                let name = relative.join(entry.file_name());
                let meta = entry.metadata()?;
                if meta.dev() != root.dev()
                    || !(meta.is_dir() || (meta.is_file() && meta.nlink() == 1))
                {
                    return Err(Error::other(format!(
                        "Unsafe dataset entry {}",
                        name.display()
                    )));
                }
                let hash = if meta.is_dir() {
                    dirs.push(name.clone());
                    None
                } else if !hash_files {
                    continue;
                } else {
                    let mut digest = Sha256::new();
                    io::copy(&mut read_file(&entry.path())?, &mut digest)?;
                    Some(digest.finalize().into())
                };
                entries.insert(name, hash);
            }
        }
        Ok(entries)
    }

    // macOS creates AppleDouble metadata on exFAT, including for directories.
    // Exempt only new sidecars with a matching copied entry and AppleDouble header.
    // Never filter the original directory or its backup.
    fn copied_entries(dest: &Path, files: &Manifest) -> io::Result<Manifest> {
        let entries = inventory(dest, true)?;
        #[cfg(target_os = "macos")]
        {
            use std::ffi::OsStr;
            use std::io::Read;
            use std::os::unix::ffi::OsStrExt;
            let mut entries = entries;
            entries.retain(|path, hash| {
                if hash.is_none() || files.contains_key(path) {
                    return true;
                }
                let Some(name) = path
                    .file_name()
                    .and_then(|n| n.as_bytes().strip_prefix(b"._"))
                else {
                    return true;
                };
                let mut header = [0; 8];
                !files.contains_key(&path.with_file_name(OsStr::from_bytes(name)))
                    || read_file(&dest.join(path))
                        .and_then(|mut f| f.read_exact(&mut header))
                        .is_err()
                    || header != [0, 5, 22, 7, 0, 2, 0, 0]
            });
            Ok(entries)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = files;
            Ok(entries)
        }
    }

    fn copy_tree(source: &Path, dest: &Path, files: &Manifest) -> io::Result<()> {
        for (name, hash) in files {
            let path = dest.join(name);
            if hash.is_none() {
                fs::DirBuilder::new().mode(0o700).create(path)?;
            } else {
                let mut file = File::options()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(path)?;
                io::copy(&mut read_file(&source.join(name))?, &mut file)?;
                file.sync_all()?;
            }
        }
        for (name, hash) in files.iter().rev() {
            if hash.is_none() {
                File::open(dest.join(name))?.sync_all()?;
            }
        }
        File::open(dest)?.sync_all()?;
        if copied_entries(dest, files)? != *files {
            return Err(Error::other("Dataset copy failed SHA-256 verification"));
        }
        Ok(())
    }

    // Swap the link and original directory in one local namespace operation. A reader
    // cannot see an absent dataset and accidentally create a fresh ledger in the gap.
    #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
    fn swap(a: &Path, b: &Path) -> io::Result<()> {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let a = CString::new(a.as_os_str().as_bytes())?;
        let b = CString::new(b.as_os_str().as_bytes())?;
        // SAFETY: Both C strings are NUL-terminated and live for the syscall.
        #[cfg(target_os = "macos")]
        let rc = unsafe { libc::renamex_np(a.as_ptr(), b.as_ptr(), libc::RENAME_SWAP) };
        #[cfg(target_os = "linux")]
        let rc = unsafe {
            libc::renameat2(
                libc::AT_FDCWD,
                a.as_ptr(),
                libc::AT_FDCWD,
                b.as_ptr(),
                libc::RENAME_EXCHANGE,
            )
        };
        if rc != 0 {
            return Err(Error::last_os_error());
        }
        Ok(())
    }

    #[cfg(not(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
    fn swap(a: &Path, b: &Path) -> io::Result<()> {
        let temp = a.with_file_name(format!(".swap-{}", uuid::Uuid::new_v4()));
        fs::rename(a, &temp)?;
        if let Err(err) = fs::rename(b, a) {
            fs::rename(&temp, a)?;
            return Err(err);
        }
        if let Err(err) = fs::rename(&temp, b) {
            fs::rename(a, b)?;
            fs::rename(&temp, a)?;
            return Err(err);
        }
        Ok(())
    }

    fn install(root: &Path, dest: &Path, files: &Manifest) -> io::Result<()> {
        let source = root.join("dataset");
        let backup = root.join(format!(".dataset-backup-{}", uuid::Uuid::new_v4()));
        let directory = File::open(root)?;
        symlink(dest, &backup)?;
        if let Err(e) = swap(&source, &backup) {
            let _ = fs::remove_file(&backup);
            return Err(e);
        }
        let verify = || -> io::Result<()> {
            directory.sync_all()?;
            if source.canonicalize()? != dest
                || copied_entries(dest, files)? != *files
                || inventory(&backup, true)? != *files
            {
                return Err(Error::other(
                    "Dataset changed while copying. Original ledger preserved",
                ));
            }
            Ok(())
        };
        if let Err(e) = verify() {
            swap(&source, &backup).map_err(|rollback| {
                Error::other(format!(
                    "{e}. Restore {} manually: {rollback}",
                    backup.display()
                ))
            })?;
            fs::remove_file(&backup)?;
            directory.sync_all()?;
            return Err(e);
        }
        // Never recursively delete newly arrived files outside the verified manifest.
        for (name, hash) in files.iter().rev() {
            if hash.is_some() {
                fs::remove_file(backup.join(name))?;
            } else {
                fs::remove_dir(backup.join(name))?;
            }
        }
        fs::remove_dir(&backup)?;
        directory.sync_all()
    }

    fn relocate(root: &Path, destination: &Path) -> io::Result<()> {
        if !destination.is_absolute() || destination.components().any(|c| c == Component::ParentDir)
        {
            return Err(Error::other("Expected an absolute destination without .."));
        }
        let parent = destination
            .parent()
            .ok_or_else(|| Error::other("Missing destination parent"))?
            .canonicalize()?;
        let dest = parent.join(
            destination
                .file_name()
                .ok_or_else(|| Error::other("Missing destination name"))?,
        );
        if dest.starts_with(root) || root.starts_with(&dest) {
            return Err(Error::other(
                "Destination must be separate from the ISR data directory",
            ));
        }
        #[cfg(target_os = "macos")]
        if let Ok(rel) = dest.strip_prefix("/Volumes") {
            let volumes = Path::new("/Volumes");
            let volume = volumes.join(
                rel.components()
                    .next()
                    .ok_or_else(|| Error::other("Missing volume"))?,
            );
            if fs::metadata(volume)?.dev() == fs::metadata(volumes)?.dev() {
                return Err(Error::other("Destination volume is not mounted"));
            }
        }
        let source = root.join("dataset");
        if fs::symlink_metadata(&source)?.is_symlink() {
            if source.canonicalize()? != dest {
                return Err(Error::other("Dataset already points elsewhere"));
            }
            // A retry only needs to reject unsafe paths. Rehashing every
            // previously moved recording can take hours on an external disk.
            inventory(&dest, false)?;
            return Ok(());
        }
        let files = inventory(&source, true)?;
        let destination_parent = File::open(parent)?;
        fs::DirBuilder::new().mode(0o700).create(&dest)?;
        let result = copy_tree(&source, &dest, &files)
            .and_then(|()| destination_parent.sync_all())
            .and_then(|()| install(root, &dest, &files));
        if result.is_err()
            && fs::symlink_metadata(&source).is_ok_and(|m| m.is_dir())
            && copied_entries(&dest, &files)
                .is_ok_and(|entries| entries.iter().all(|(k, v)| files.get(k) == Some(v)))
        {
            let _ = fs::remove_dir_all(&dest);
        }
        result
    }

    pub(crate) fn move_dataset(root: &Path, destination: &Path) -> Result<usize, String> {
        let root = root.canonicalize().map_err(|e| e.to_string())?;
        let tape = TapeStore::open(&root)?;
        let _batch = crate::training::queue::lock(&root)?;
        relocate(&root, destination)
            .map_err(|e| format!("Move dataset to {}: {e}", destination.display()))?;
        // Only move legacy clips once the destination is durable. Some clips may
        // already live there on a retry, so never revert the link from this point.
        tape.migrate_training_clips()
            .map_err(|e| format!("Dataset linked. Rerun to finish migrating audio: {e}"))
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        use isr_core::TapePayload;

        fn fixture() -> (tempfile::TempDir, PathBuf, PathBuf) {
            let temp = tempfile::tempdir().unwrap();
            let base = temp.path().canonicalize().unwrap();
            let root = base.join("local");
            let dest = base.join("drive/dataset");
            fs::create_dir_all(root.join("dataset/offline-asr")).unwrap();
            fs::create_dir_all(dest.parent().unwrap()).unwrap();
            fs::write(root.join("dataset/turns.jsonl"), b"one\n").unwrap();
            fs::write(root.join("dataset/offline-asr/report.json"), b"{}").unwrap();
            (temp, root, dest)
        }

        fn legacy_clip(root: &Path, bytes: [u8; 2]) -> String {
            let tape = TapeStore::open(root).unwrap();
            let sha256 = tape.put_blob(&bytes).unwrap();
            let clip = TapePayload::AudioClipRef {
                channel: "mic-pcm16le-16000".into(),
                relpath: "unused".into(),
                sha256: sha256.clone(),
                sample_start: 0,
                sample_end: 1,
            };
            tape.append("s", "c", Some("voice".into()), 1, "trace", "test", clip)
                .unwrap();
            sha256
        }

        #[test]
        fn verified_move_preserves_ledger_and_receipts_and_can_resume_audio() {
            let (_temp, root, dest) = fixture();
            // Exercise an actual external volume only when explicitly requested.
            let external = std::env::var_os("ISR_TEST_DATASET_PARENT")
                .map(|p| tempfile::tempdir_in(p).unwrap());
            let dest = external
                .as_ref()
                .map_or(dest, |dir| dir.path().join("dataset"));
            let digest = legacy_clip(&root, [1, 2]);
            assert_eq!(move_dataset(&root, &dest).unwrap(), 1);
            let link = root.join("dataset");
            assert_eq!(link.read_link().unwrap(), dest);
            assert_eq!(fs::read(dest.join("turns.jsonl")).unwrap(), b"one\n");
            assert_eq!(
                fs::read(dest.join("offline-asr/report.json")).unwrap(),
                b"{}"
            );
            let blob = Path::new(&digest[..2]).join(&digest);
            assert_eq!(
                fs::read(dest.join("audio/sha256").join(&blob)).unwrap(),
                [1, 2]
            );
            assert!(!root.join("blobs/sha256").join(&blob).exists());
            assert!(root.join("index.sqlite").is_file());
            if external.is_none() {
                assert_eq!(dest.metadata().unwrap().mode() & 0o077, 0);
                assert_eq!(
                    dest.join("turns.jsonl").metadata().unwrap().mode() & 0o077,
                    0
                );
            }
            assert!(fs::read_dir(&root).unwrap().all(|entry| !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".dataset-backup")));
            legacy_clip(&root, [3, 4]);
            assert_eq!(move_dataset(&root, &dest).unwrap(), 1);
            assert_eq!(move_dataset(&root, &dest).unwrap(), 0);
            assert!(move_dataset(&root, &dest.with_file_name("different")).is_err());
            fs::rename(&dest, dest.with_file_name("disconnected")).unwrap();
            assert!(move_dataset(&root, &dest).is_err());
            assert!(!dest.exists());
            assert_eq!(link.read_link().unwrap(), dest);
        }

        #[test]
        fn live_writer_or_active_asr_prevents_migration() {
            let (_temp, root, dest) = fixture();
            let tape = TapeStore::open(&root).unwrap();
            assert!(move_dataset(&root, &dest).is_err());
            drop(tape);
            let _asr = crate::training::queue::lock(&root).unwrap();
            assert!(move_dataset(&root, &dest).is_err());
            assert!(!dest.exists());
            assert!(!root.join("dataset").is_symlink());
        }

        #[test]
        fn refuses_overwrites_nested_paths_and_links_inside_dataset() {
            let (_temp, root, dest) = fixture();
            let dataset = root.join("dataset");
            let alias = dest.with_file_name("alias");
            symlink(&dataset, &alias).unwrap();
            for path in [
                PathBuf::from("relative"),
                dest.join("missing"),
                root.join("copy"),
                dataset.join("inside"),
                alias.join("copy"),
            ] {
                assert!(relocate(&root, &path).is_err());
            }
            symlink(&root, dataset.join("offline-asr/unsafe")).unwrap();
            assert!(relocate(&root, &dest).is_err());
            assert!(!dest.exists());
            fs::remove_file(dataset.join("offline-asr/unsafe")).unwrap();
            fs::create_dir(&dest).unwrap();
            fs::write(dest.join("turns.jsonl"), b"other").unwrap();
            assert!(relocate(&root, &dest).is_err());
            assert_eq!(fs::read(dest.join("turns.jsonl")).unwrap(), b"other");
            assert_eq!(fs::read(dataset.join("turns.jsonl")).unwrap(), b"one\n");
        }

        #[test]
        fn late_ledger_write_rolls_back_switch_without_losing_updates() {
            let (_temp, root, dest) = fixture();
            let source = root.join("dataset");
            let files = inventory(&source, true).unwrap();
            fs::create_dir(&dest).unwrap();
            copy_tree(&source, &dest, &files).unwrap();
            fs::write(dest.join("turns.jsonl"), b"bad\n").unwrap();
            assert!(install(&root, &dest, &files).is_err());
            assert!(!source.is_symlink());
            assert_eq!(fs::read(source.join("turns.jsonl")).unwrap(), b"one\n");
            fs::write(dest.join("turns.jsonl"), b"one\n").unwrap();
            fs::write(source.join("turns.jsonl"), b"one\ntwo\n").unwrap();
            assert!(install(&root, &dest, &files).is_err());
            assert!(!source.is_symlink());
            assert_eq!(fs::read(source.join("turns.jsonl")).unwrap(), b"one\ntwo\n");
        }
    }
}
