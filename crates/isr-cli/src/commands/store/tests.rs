use super::*;
use crate::commands::{normalize, AUDIT};

fn fixture() -> (tempfile::TempDir, Store, Library) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store {
        base: dir.path().to_owned(),
        name: "test".into(),
    };
    let seed = Manifest::default();
    assert!(store.apply(&seed, Update::Load).is_err());
    assert!(!store.root().exists());
    let library = store.apply(&seed, Update::Init).unwrap();
    (dir, store, library)
}

fn alias(label: &str) -> Entry {
    Entry {
        id: format!("user.{}", uuid::Uuid::new_v4()),
        label: label.into(),
        action: AUDIT.into(),
        reply: String::new(),
        clips: vec![],
    }
}

// A half-second frequency sweep with varying amplitude and small, seeded
// perturbations. These are reproducible waveforms, never microphone samples.
fn take(seed: u32) -> Vec<i16> {
    let mut state = seed;
    (0..8000)
        .map(|i| {
            let t = i as f32 / 16000.;
            let phase = std::f32::consts::TAU * t * (200. + seed as f32 * 0.6 + 2300. * t);
            let amplitude = 0.7 + 0.25 * (std::f32::consts::TAU * 5. * t).sin();
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (state >> 28) as f32 - 8.;
            (amplitude * (11000. * phase.sin() + 3500. * (2. * phase).sin()) + noise) as i16
        })
        .collect()
}
fn record(id: &str, seeds: std::ops::Range<u32>) -> Update {
    Update::Record {
        label: id.into(),
        takes: seeds.map(take).collect(),
    }
}
fn entry<'a>(lib: &'a Library, label: &str) -> &'a Entry {
    &lib.manifest.entries[lib.index.find(&normalize(label)).unwrap()]
}
fn manifest_bytes(store: &Store) -> Vec<u8> {
    fs::read(store.root().join("commands.json")).unwrap()
}

#[test]
fn initialization_aliases_reservations_and_stale_edits() {
    let (_tmp, store, initial) = fixture();
    assert_eq!(initial.manifest.entries, Entry::seeded());
    assert_eq!(entry(&initial, "please run the jankurai audit").id, AUDIT);
    let added = alias("Jankurai quality sweep");
    let current = store
        .apply(&initial.manifest, Update::Edit(added.clone()))
        .unwrap();
    assert_eq!(entry(&current, "Jarvis, Jankurai quality sweep!"), &added);
    let saved = manifest_bytes(&store);
    assert!(store
        .apply(&initial.manifest, Update::Remove(added.id.clone()))
        .is_err());
    for label in [
        "stop",
        "Add new command",
        "JANKURAI QUALITY SWEEP",
        "run the jankurai audit",
    ] {
        assert!(store
            .apply(&current.manifest, Update::Edit(alias(label)))
            .is_err());
    }
    let mut changed = added.clone();
    changed.action = "admiralty.status".into();
    assert!(store
        .apply(&current.manifest, Update::Edit(changed))
        .is_err());
    let lock = File::options()
        .write(true)
        .open(store.root().join(".lock"))
        .unwrap();
    lock.try_lock().unwrap();
    assert!(store
        .apply(&current.manifest, Update::Remove(added.id.clone()))
        .is_err());
    drop(lock);
    assert_eq!(manifest_bytes(&store), saved);
    let reopened = store.apply(&Manifest::default(), Update::Init).unwrap();
    assert_eq!(entry(&reopened, &added.label), &added);
}

#[test]
fn failed_batches_publish_neither_labels_nor_partial_takes() {
    let (_tmp, store, initial) = fixture();
    let saved = manifest_bytes(&store);
    for bad in [vec![0; 160], vec![0; 8000], vec![0; LIMIT + 1], take(1)] {
        let mut takes: Vec<_> = (1..5).map(take).collect();
        takes.push(bad);
        assert!(store
            .apply(
                &initial.manifest,
                Update::Record {
                    label: AUDIT.into(),
                    takes
                }
            )
            .is_err());
    }
    for range in [1..5, 1..12] {
        assert!(store
            .apply(&initial.manifest, record(AUDIT, range))
            .is_err());
    }
    assert_eq!(manifest_bytes(&store), saved);
    assert_eq!(fs::read_dir(store.root().join("clips")).unwrap().count(), 0);
    let trained = store.apply(&initial.manifest, record(AUDIT, 1..6)).unwrap();
    let saved = manifest_bytes(&store);
    // The last take duplicates existing audio on a different label.
    let mut takes: Vec<_> = (6..10).map(take).collect();
    takes.push(take(1));
    assert!(store
        .apply(
            &trained.manifest,
            Update::Record {
                label: "admiralty.status".into(),
                takes
            }
        )
        .is_err());
    assert_eq!(manifest_bytes(&store), saved);
    assert_eq!(fs::read_dir(store.root().join("clips")).unwrap().count(), 5);
    let reset = store
        .apply(&trained.manifest, Update::Remove(AUDIT.into()))
        .unwrap();
    assert!(entry(&reset, "run jankurai audit").clips.is_empty());
    assert_eq!(reset.sample_count, 0);
    assert_eq!(fs::read_dir(store.root().join("clips")).unwrap().count(), 0);
}

#[test]
fn retrain_rename_reload_and_delete_a_personal_command() {
    let (_tmp, store, initial) = fixture();
    let mut user = alias("Run junker eye review");
    let added = store
        .apply(&initial.manifest, Update::Edit(user.clone()))
        .unwrap();
    let first = store
        .apply(&added.manifest, record(&user.id, 1..6))
        .unwrap();
    assert_eq!(first.sample_count, 5);
    assert!(first.classifier.contains(&user.id));
    let trained = store
        .apply(&first.manifest, record(&user.id, 6..12))
        .unwrap();
    assert_eq!(trained.sample_count, WINDOW);
    let clips = &entry(&trained, &user.label).clips;
    assert_eq!(clips.len(), 11);
    assert!(clips[..5].iter().all(|c| c.session == clips[0].session));
    assert!(clips[5..].iter().all(|c| c.session == clips[5].session));
    assert_ne!(clips[0].session, clips[5].session);
    let previous = std::mem::replace(&mut user.label, "Run Jankurai review".into());
    let edited = store
        .apply(&trained.manifest, Update::Edit(user.clone()))
        .unwrap();
    assert!(edited.index.find(&normalize(&previous)).is_none());
    let restored = store.apply(&Manifest::default(), Update::Load).unwrap();
    assert_eq!(&entry(&restored, &user.label).clips, clips);
    let prediction = restored
        .classifier
        .predict(&acoustic::features(&take(0)))
        .unwrap();
    assert!(prediction.accepted && prediction.label == user.id);
    for (seed, c) in (1..).zip(clips) {
        let bytes = fs::read(clip_path(&store.root(), &c.sha256)).unwrap();
        assert_eq!(sha256_hex(&bytes), c.sha256);
        assert_eq!(unpack(&bytes).unwrap(), take(seed));
    }
    let removed = store
        .apply(&restored.manifest, Update::Remove(user.id.clone()))
        .unwrap();
    assert!(removed.index.find(&normalize(&user.label)).is_none());
    assert!(!removed.classifier.contains(&user.id));
    assert_eq!(store.labels().unwrap(), Entry::seeded());
    assert!(clips
        .iter()
        .all(|c| !clip_path(&store.root(), &c.sha256).exists()));
}

#[test]
fn load_rejects_corrupt_bytes_and_wrong_wav_format_even_with_matching_digest() {
    let (_tmp, store, initial) = fixture();
    let mut saved = store
        .apply(&initial.manifest, record(AUDIT, 1..6))
        .unwrap()
        .manifest;
    let c = &mut saved
        .entries
        .iter_mut()
        .find(|e| e.id == AUDIT)
        .unwrap()
        .clips[0];
    let path = clip_path(&store.root(), &c.sha256);
    let mut data = fs::read(&path).unwrap();
    data[44] ^= 1;
    fs::write(&path, &data).unwrap();
    assert!(store.apply(&Manifest::default(), Update::Load).is_err());
    data[24..28].copy_from_slice(&8000u32.to_le_bytes());
    c.sha256 = sha256_hex(&data);
    fs::write(clip_path(&store.root(), &c.sha256), &data).unwrap();
    fs::write(
        store.root().join("commands.json"),
        serde_json::to_vec(&saved).unwrap(),
    )
    .unwrap();
    assert!(store.apply(&Manifest::default(), Update::Load).is_err());
}

#[cfg(unix)]
#[test]
fn reject_symlinks_even_when_their_targets_have_the_expected_contents() {
    use std::os::unix::fs::symlink;
    let (tmp, store, initial) = fixture();
    let trained = store.apply(&initial.manifest, record(AUDIT, 1..6)).unwrap();
    let clip = clip_path(
        &store.root(),
        &entry(&trained, "Run Jankurai audit").clips[0].sha256,
    );
    for path in [
        clip,
        store.root().join("commands.json"),
        store.root().join("clips"),
        store.root(),
    ] {
        let outside = tmp.path().join("elsewhere");
        fs::rename(&path, &outside).unwrap();
        symlink(&outside, &path).unwrap();
        assert!(store.apply(&trained.manifest, Update::Load).is_err());
        fs::remove_file(&path).unwrap();
        fs::rename(&outside, &path).unwrap();
    }
    assert_eq!(
        store
            .apply(&trained.manifest, Update::Load)
            .unwrap()
            .sample_count,
        5
    );
}

#[test]
fn retry_deletion_cleans_remaining_audio_even_if_one_file_disappeared() {
    let (_tmp, store, lib) = fixture();
    let lib = store.apply(&lib.manifest, record(AUDIT, 1..6)).unwrap();
    let clips = &entry(&lib, "run jankurai audit").clips;
    fs::remove_file(clip_path(&store.root(), &clips[0].sha256)).unwrap();
    let clean = store
        .apply(&lib.manifest, Update::Remove(AUDIT.into()))
        .unwrap();
    assert_eq!(clean.sample_count, 0);
    assert!(clips
        .iter()
        .all(|c| !clip_path(&store.root(), &c.sha256).exists()));
}

#[test]
fn practice_recorder_segments_unique_takes_and_skips_long_or_quiet_audio() {
    let mut rec = crate::commands::practice::Recorder::default();
    let quiet = [0; 320];
    for _ in 0..100 {
        rec.push(&quiet, 6);
    }
    for _ in 0..315 {
        rec.push(&[1000; 320], 6);
    }
    for _ in 0..60 {
        rec.push(&quiet, 6);
    }
    assert!(rec.takes.is_empty());
    for seed in [1, 1, 2, 3, 4, 5, 6, 7] {
        for frame in take(seed).chunks(320) {
            rec.push(frame, 6);
        }
        for _ in 0..50 {
            rec.push(&quiet, 6);
        }
    }
    assert_eq!(rec.takes.len(), 6);
    let last = take(6);
    assert!(rec.takes[5].windows(last.len()).any(|x| x == last));
}
