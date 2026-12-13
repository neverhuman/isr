//! A provisional nearest centroid can change while the speaker continues.
//! Only ask JSR for a faster endpoint after a stable, verified short pause.
use super::{
    acoustic::{Classifier, Encoder, Prediction},
    control, normalize, Entry, Index, AUDIT,
};

const PROBE: usize = 1280; // 80 ms
const PAUSE: usize = 3200; // 200 ms
#[derive(Default)]
pub(crate) struct Tracker {
    encoder: Encoder,
    since_probe: usize,
    silence: usize,
    voiced: bool,
    candidate: Option<String>,
    stable: bool,
    checked: bool,
    verified: Option<Prediction>,
}

impl Tracker {
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    // A reload can complete in mid-sentence. Preserve PCM features but
    // require two fresh probes against the newly published classifier.
    pub(crate) fn model_changed(&mut self) {
        self.verified = None;
        self.candidate = None;
        self.stable = false;
        self.checked = false;
    }

    /// Runs on the same unconsumed PCM the recognizer is about to see.
    /// No filesystem or network calls and no conversation side effects.
    pub(crate) fn push(&mut self, pcm: &[i16], model: &Classifier) -> bool {
        if pcm.is_empty() {
            return false;
        }
        self.encoder.push(pcm);
        let power = pcm.iter().map(|&x| f32::from(x).powi(2)).sum::<f32>();
        if power > pcm.len() as f32 * 128.0f32.powi(2) {
            self.voiced = true;
            self.silence = 0;
            self.checked = false;
            self.verified = None;
        } else {
            self.silence = self.silence.saturating_add(pcm.len());
        }
        if !self.voiced {
            return false;
        }
        if self.silence >= 25600 {
            self.reset();
            return true;
        }
        self.since_probe += pcm.len();
        if self.since_probe < PROBE || self.checked {
            return false;
        }
        self.since_probe %= PROBE;
        let f = self.encoder.finish();
        let next = model.nearest(&f, false).map(|(id, _)| id);
        self.stable = next.is_some() && next == self.candidate.as_deref();
        if !self.stable {
            self.candidate = next.map(str::to_owned);
        }
        if self.silence >= PAUSE && self.stable {
            self.checked = true;
            self.verified = model
                .predict(&f)
                .filter(|p| p.accepted && Some(p.label.as_str()) == next);
        }
        true
    }

    pub(crate) fn preview(&self, entries: &[Entry]) -> String {
        let Some(e) = entries
            .iter()
            .find(|e| Some(e.id.as_str()) == self.candidate.as_deref())
        else {
            return String::new();
        };
        if let Some(p) = &self.verified {
            format!(
                "Audio match   {}   similarity {:.2}   margin {:.2}",
                e.label, p.score, p.margin
            )
        } else {
            format!("Listening   {}   ·   tentative", e.label)
        }
    }

    pub(crate) fn fast_endpoint(&self, partial: &str, index: &Index, entries: &[Entry]) -> bool {
        let Some(p) = self.verified.as_ref() else {
            return false;
        };
        let key = normalize(partial);
        // Known prefixes, negation and incomplete multi-part requests stay
        // on the ordinary ASR path even when the audio ranks very highly.
        if !allows_suggestion(&key)
            || control(&key).is_some()
            || index.has_continuation(&key)
            || isr_tools::match_reflex(partial).is_some()
        {
            return false;
        }
        let Some(entry) = entries.iter().find(|e| e.id == p.label) else {
            return false;
        };
        if entry.action == AUDIT {
            return false;
        }
        if let Some(i) = index.find(&key) {
            return entries[i].id == p.label;
        }
        // A near transcript may advance endpointing. The actual dispatch
        // still goes through the stricter checks in resolve_audio.
        near_phrase(&key, &normalize(&entry.label))
    }

    pub(crate) fn finish(&mut self, model: &Classifier) -> Option<Prediction> {
        let out = model.predict(&self.encoder.finish());
        self.reset();
        out
    }
}

/// Both the UI and read-only evaluation use the same decision function.
/// Only corroborated, low-impact built-ins can skip confirmation on a typo.
pub(crate) fn resolve_audio(
    key: &str,
    p: &Prediction,
    index: &Index,
    entries: &[Entry],
) -> Option<(usize, bool)> {
    if !p.accepted {
        return None;
    }
    let i = entries.iter().position(|e| e.id == p.label)?;
    let e = &entries[i];
    let expected = normalize(&e.label);
    let clean = allows_suggestion(key);
    if !clean {
        // Some ASR errors insert a conjunction in place of the opening
        // word. Never run these. A complete near-match can be reviewed.
        let (first, rest) = key.split_once(' ')?;
        if !matches!(first, "and" | "but" | "or")
            || !allows_suggestion(rest)
            || !p.centroid_agrees
            || !near_phrase(key, &expected)
        {
            return None;
        }
    }
    let automatic = clean
        && !e.personal()
        && super::local::safe_on_agreement(&e.action)
        && !index.has_continuation(key)
        && p.centroid_agrees
        && p.score >= 0.76
        && p.margin >= 0.16
        && near_phrase(key, &expected)
        && !entries
            .iter()
            .any(|other| other.action != e.action && near_phrase(key, &normalize(&other.label)));
    Some((i, automatic))
}

fn allows_suggestion(key: &str) -> bool {
    !key.is_empty()
        && !key.split_whitespace().any(|w| {
            matches!(
                w,
                "no" | "dont"
                    | "cannot"
                    | "cant"
                    | "wont"
                    | "shouldnt"
                    | "wouldnt"
                    | "couldnt"
                    | "isnt"
                    | "arent"
                    | "doesnt"
                    | "didnt"
                    | "mustnt"
                    | "hasnt"
                    | "havent"
                    | "hadnt"
                    | "wasnt"
                    | "werent"
                    | "never"
                    | "not"
                    | "and"
                    | "then"
                    | "cancel"
                    | "stop"
                    | "instead"
                    | "without"
                    | "except"
                    | "why"
                    | "explain"
                    | "if"
                    | "but"
                    | "or"
                    | "unless"
            )
        })
}

fn near_phrase(key: &str, target: &str) -> bool {
    // Require a final word and comparable length. Sequence distance tolerates
    // small decoder substitutions, never a verb alone or an unfinished stem.
    if key.len() > 160
        || target.len() > 160
        || key.len() < 8
        || key.split_whitespace().last() != target.split_whitespace().last()
        || key
            .split_whitespace()
            .count()
            .abs_diff(target.split_whitespace().count())
            > 1
    {
        return false;
    }
    // A short edit can reverse a comparison or change the subject.
    // Leave unrecognized qualifiers for ASR or explicit review.
    if key.split_whitespace().any(|w| {
        (w.bytes().any(|c| c.is_ascii_digit())
            || matches!(
                w,
                "under"
                    | "below"
                    | "less"
                    | "fewer"
                    | "above"
                    | "over"
                    | "more"
                    | "gpu"
                    | "cpu"
                    | "ram"
                    | "was"
                    | "were"
                    | "used"
                    | "free"
                    | "smallest"
                    | "largest"
                    | "newest"
                    | "oldest"
                    | "remote"
                    | "phone"
                    | "yesterday"
                    | "tomorrow"
                    | "delete"
                    | "remove"
                    | "change"
            ))
            && !target.split_whitespace().any(|t| t == w)
    }) {
        return false;
    }
    let mut costs: Vec<usize> = (0..=target.len()).collect();
    for (i, x) in key.bytes().enumerate() {
        let mut diag = i;
        costs[0] = i + 1;
        for (j, y) in target.bytes().enumerate() {
            let prev = costs[j + 1];
            costs[j + 1] = (diag + usize::from(x != y)).min(1 + prev.min(costs[j]));
            diag = prev;
        }
    }
    costs[target.len()] * 4 <= target.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::acoustic::features;

    fn signal(offset: f32) -> Vec<i16> {
        (0..10240)
            .map(|i| {
                let t = i as f32 / 16000.;
                let phase = std::f32::consts::TAU * t * (210. + offset + 1600. * t);
                (12000. * phase.sin() + 2800. * (2. * phase).sin()) as i16
            })
            .collect()
    }
    #[test]
    fn early_endpoint_needs_stability_pause_and_full_text_and_cancels_on_continuation() {
        let entries = Entry::seeded();
        let index = Index::build(&entries).unwrap();
        let id = "downloads.count";
        let phrase = "How many files are in Downloads";
        let model = Classifier::train(
            (1..=6)
                .map(|i| (id.into(), features(&signal(i as f32))))
                .collect(),
        );
        let mut stream = Tracker::default();
        for packet in signal(0.).chunks(320) {
            stream.push(packet, &model);
            assert!(!stream.fast_endpoint(phrase, &index, &entries));
        }
        for _ in 0..8 {
            stream.push(&[0; 320], &model);
            assert!(!stream.fast_endpoint(phrase, &index, &entries));
        }
        for _ in 0..5 {
            stream.push(&[0; 320], &model);
        }
        assert!(stream.fast_endpoint(phrase, &index, &entries));
        for other in [
            "",
            "how many files",
            "how many files are in downloads and",
            "delete the files in downloads",
            "how many screens",
            "not how many files are in downloads",
        ] {
            assert!(!stream.fast_endpoint(other, &index, &entries), "{other}");
        }
        stream.model_changed();
        assert!(!stream.fast_endpoint(phrase, &index, &entries));
        for _ in 0..8 {
            stream.push(&[0; 320], &model);
        }
        assert!(stream.fast_endpoint(phrase, &index, &entries));
        stream.push(&[2200; 320], &model);
        assert!(!stream.fast_endpoint(phrase, &index, &entries));
        stream.reset();
        assert!(stream.finish(&model).is_none());
    }

    #[test]
    fn prefix_collision_or_audit_preserves_normal_recognition() {
        let entries = Entry::seeded();
        let index = Index::build(&entries).unwrap();
        let mut stream = Tracker {
            verified: Some(Prediction {
                label: AUDIT.into(),
                score: 0.99,
                margin: 0.9,
                accepted: true,
                centroid_agrees: true,
            }),
            ..Default::default()
        };
        assert!(!stream.fast_endpoint("Run Jankurai audit", &index, &entries));
        stream.verified.as_mut().unwrap().label = "admiralty.screens".into();
        assert!(index.has_continuation("how many screens"));
        assert!(!stream.fast_endpoint("how many screens", &index, &entries));
        assert!(stream.fast_endpoint("how many screens are running", &index, &entries));
    }

    #[test]
    fn approximate_text_alone_never_authorizes_an_action() {
        let entries = Entry::seeded();
        let index = Index::build(&entries).unwrap();
        let resolve = |key: &str, p: &Prediction| {
            resolve_audio(key, p, &index, &entries).map(|(_, auto)| auto)
        };
        let mut p = Prediction {
            label: "system.cores".into(),
            accepted: true,
            score: 0.9,
            margin: 0.25,
            centroid_agrees: true,
        };
        assert_eq!(resolve("how many cpu cores do we have", &p), Some(true));
        for bad in [
            "do not count cores",
            "never how many cpu cores do i have",
            "how many cpu cores dont i have",
            "shouldnt i count cores",
            "how many cpu cores do i have and restart",
        ] {
            assert_eq!(resolve(bad, &p), None, "{bad}");
        }
        assert_eq!(resolve("how many gpu cores do i have", &p), Some(false));
        assert!(!near_phrase(
            "how many downloads are under a gigabyte",
            "how many downloads are over a gigabyte"
        ));
        assert!(!near_phrase(
            "how many screens were open",
            "how many screens are open"
        ));
        p.centroid_agrees = false;
        assert_eq!(resolve("how many cpu cores do we have", &p), Some(false));
        p.centroid_agrees = true;
        p.margin = 0.12;
        assert_eq!(resolve("how many cpu cores do we have", &p), Some(false));
        p.margin = 0.25;
        p.accepted = false;
        assert_eq!(resolve("how many cpu cores do we have", &p), None);
        p.accepted = true;
        for id in [
            "admiralty.screens",
            "downloads.latest",
            "downloads.biggest",
            AUDIT,
        ] {
            p.label = id.into();
            let label = &entries.iter().find(|e| e.id == id).unwrap().label;
            assert_eq!(resolve(&normalize(label), &p), Some(false));
        }
    }
}
