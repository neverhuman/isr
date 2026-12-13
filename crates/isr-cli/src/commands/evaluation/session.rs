//! Hold out the last complete save for each eligible command. The append
//! order in the manifest is authoritative, including after a clock change.
use super::{Manifest, WINDOW};
use serde::Serialize;

pub(super) struct Split {
    pub training: Manifest,
    pub probes: Vec<(usize, usize)>,
    pub summary: Summary,
}

#[derive(Default, Serialize)]
pub(super) struct Summary {
    pub tested_labels: usize,
    pub held_out_takes: usize,
    pub training_takes: usize,
    pub history_omitted: usize,
    pub train_only_ids: Vec<String>,
    pub insufficient_ids: Vec<String>,
    pub inconsistent_ids: Vec<String>,
}

impl Split {
    pub fn new(m: &Manifest) -> Result<Self, String> {
        let mut training = m.clone();
        let mut summary = Summary::default();
        let mut probes = Vec::new();
        for (i, e) in training.entries.iter_mut().enumerate() {
            let clips = &mut e.clips;
            if clips.len() < 5 {
                summary.insufficient_ids.push(e.id.clone());
                clips.clear();
                continue;
            }
            let newest = &clips.last().expect("at least five takes").session;
            if clips.iter().any(|c| c.session.trim().is_empty()) {
                return Err("Missing practice session ID. Cannot split recordings.".into());
            }
            let prior = clips.iter().take_while(|c| c.session != *newest).count();
            if clips[prior..].iter().any(|c| c.session != *newest) {
                return Err(
                    "Interleaved practice sessions. Cannot establish a clean split.".into(),
                );
            }
            if prior >= 5 {
                summary.tested_labels += 1;
                probes.extend((prior..clips.len()).map(|take| (i, take)));
                clips.truncate(prior);
            } else {
                // Keep these labels as competing answers. They never supply a test probe.
                summary.train_only_ids.push(e.id.clone());
            }
            let skip = clips.len().saturating_sub(WINDOW);
            summary.history_omitted += skip;
            clips.drain(..skip);
            summary.training_takes += clips.len();
        }
        if probes.is_empty() {
            return Err(format!(
                "No independent latest session. Practice at least one command again after saving five prior takes. {} training-only labels, {} with fewer than five takes. No evaluation run.",
                summary.train_only_ids.len(), summary.insufficient_ids.len()
            ));
        }
        summary.held_out_takes = probes.len();
        Ok(Self {
            training,
            probes,
            summary,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::store::Clip;

    fn enrolled(groups: &[&[usize]]) -> Manifest {
        let mut m = Manifest::default();
        m.entries.truncate(groups.len());
        for (e, groups) in m.entries.iter_mut().zip(groups) {
            for (session, &n) in groups.iter().enumerate() {
                for _ in 0..n {
                    e.clips.push(Clip {
                        session: session.to_string(),
                        sha256: format!("{}-{}", e.id, e.clips.len()),
                        recorded_utc: String::new(),
                    });
                }
            }
        }
        m
    }

    #[test]
    fn latest_session_never_falls_back_to_a_take_split() {
        assert!(Split::new(&enrolled(&[&[6], &[10], &[]])).is_err());
        let mut malformed = enrolled(&[&[6, 6]]);
        malformed.entries[0].clips[0].session = "1".into();
        assert!(Split::new(&malformed).is_err());
    }

    #[test]
    fn historical_takes_return_before_the_active_window_and_probes_never_train() {
        let m = enrolled(&[&[6, 7, 8], &[5, 10], &[6], &[4, 5], &[]]);
        let split = Split::new(&m).unwrap();
        let entries = &split.training.entries;
        assert_eq!(entries[0].clips, m.entries[0].clips[3..13]);
        assert_eq!(entries[1].clips, m.entries[1].clips[..5]);
        assert_eq!(entries[2].clips, m.entries[2].clips);
        assert_eq!(entries[3].clips, m.entries[3].clips);
        assert_eq!(split.summary.tested_labels, 2);
        assert_eq!(split.summary.training_takes, 30);
        assert_eq!(split.summary.held_out_takes, 18);
        assert_eq!(split.summary.history_omitted, 3);
        assert_eq!(split.summary.train_only_ids.len(), 2);
        assert_eq!(split.summary.insufficient_ids.len(), 1);
        for (i, take) in split.probes {
            let probe = &m.entries[i].clips[take];
            assert_eq!(
                probe.session,
                m.entries[i]
                    .clips
                    .last()
                    .expect("at least five takes")
                    .session
            );
            assert!(entries[i].clips.iter().all(|c| c.session != probe.session));
        }
    }
}
