//! Local few-shot command matching, independent of JSR's text hypothesis.
//! The live frontend can run before ASR. A prefix is never an authorization.
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, OnceLock};
use ultra_frontend::{GlobalCmvn, TrainerLogMel, TrainerMelConfig, MEL_BINS};

const BANDS: usize = MEL_BINS / 4;
const STEPS: usize = 48;
const WINDOW: usize = 800; // 8 seconds of 10 ms frames, independent of idle time.
const MIN_TAKES: usize = 5;
const MAX_TAKES: usize = 10;
const MARGIN: f32 = 0.08;
const FLOOR: f32 = 0.64;

type Row = [f32; BANDS];

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Features {
    rows: Vec<[f32; BANDS * 2]>,
    duration: usize,
}

#[derive(Debug, Default)]
pub(crate) struct Encoder {
    mel: Option<TrainerLogMel>,
    scratch: Vec<[f32; MEL_BINS]>,
    frames: VecDeque<(f32, Row)>,
}

impl Encoder {
    #[cfg(test)]
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    pub(crate) fn push(&mut self, pcm: &[i16]) {
        static CONFIG: OnceLock<Option<Arc<TrainerMelConfig>>> = OnceLock::new();
        let Some(cfg) = CONFIG.get_or_init(|| {
            TrainerMelConfig::default_htk(GlobalCmvn::identity())
                .ok()
                .map(Arc::new)
        }) else {
            return;
        };
        let mel = self
            .mel
            .get_or_insert_with(|| TrainerLogMel::new(Arc::clone(cfg)));
        for chunk in pcm.chunks(1600) {
            self.scratch.clear();
            mel.push_i16_into(chunk, &mut self.scratch);
            for frame in &self.scratch {
                let peak = frame.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let row =
                    std::array::from_fn(|i| frame[4 * i..4 * i + 4].iter().sum::<f32>() * 0.25);
                if self.frames.len() == WINDOW {
                    self.frames.pop_front();
                }
                self.frames.push_back((peak, row));
            }
        }
    }

    /// Non-destructive view of a streaming prefix or completed utterance.
    pub(crate) fn finish(&self) -> Features {
        let peak = self
            .frames
            .iter()
            .map(|r| r.0)
            .fold(f32::NEG_INFINITY, f32::max);
        // Log power relative to the clip peak, with a fixed minimum for silence.
        let active = |r: &(f32, Row)| r.0 >= (peak - 6.5).max(-6.0);
        let Some(first) = self.frames.iter().position(active) else {
            return Features::default();
        };
        let end = self.frames.iter().rposition(active).unwrap_or(first) + 1;
        let duration = end - first;
        if !(20..=600).contains(&duration)
            || self.frames.range(first..end).filter(|r| active(r)).count() < 15
        {
            return Features::default();
        }
        // Pool variable-length speech into equal-time slices before constrained
        // alignment. Log-energy centering reduces gain and microphone mismatch.
        let mut rows = vec![[0.; BANDS]; STEPS];
        let mut mean = [0.; BANDS];
        for (i, row) in rows.iter_mut().enumerate() {
            let start = first + i * duration / STEPS;
            let stop = first + ((i + 1) * duration).div_ceil(STEPS);
            for (offset, (_, src)) in self.frames.range(start..stop).enumerate() {
                let frame = start - first + offset;
                let lo = (i * duration).max(frame * STEPS);
                let hi = ((i + 1) * duration).min((frame + 1) * STEPS);
                let weight = (hi - lo) as f32 / duration as f32;
                for (value, &x) in row.iter_mut().zip(src) {
                    *value += x.max(peak - 11.) * weight;
                }
            }
            for (m, x) in mean.iter_mut().zip(row) {
                *m += *x / STEPS as f32;
            }
        }
        let mut variation = 0.;
        for row in &mut rows {
            for (v, m) in row.iter_mut().zip(mean) {
                *v -= m;
            }
            let offset = row.iter().sum::<f32>() * (0.8 / BANDS as f32);
            for v in row.iter_mut() {
                *v -= offset;
                variation += *v * *v;
            }
        }
        if variation < (STEPS * BANDS) as f32 * 0.45 {
            return Features::default();
        }
        // Time derivatives help distinguish phrases that differ by short
        // consonants. Use one-sided differences at the edges.
        let expanded = (0..STEPS)
            .map(|i| {
                let left = i.saturating_sub(1);
                let right = (i + 1).min(STEPS - 1);
                let mut out = [0f32; 2 * BANDS];
                let mut norm = 0f32;
                for j in 0..BANDS {
                    let value = rows[i][j];
                    let grad = (rows[right][j] - rows[left][j]) * (0.75 / (right - left) as f32);
                    out[j] = value;
                    out[BANDS + j] = grad;
                    norm += value * value + grad * grad;
                }
                let scale = 1. / norm.max(1.).sqrt();
                for x in &mut out {
                    *x *= scale;
                }
                out
            })
            .collect();
        Features {
            rows: expanded,
            duration,
        }
    }
}

pub(crate) fn features(pcm: &[i16]) -> Features {
    if pcm.len() > WINDOW * 160 {
        return Features::default();
    }
    let mut encoder = Encoder::default();
    encoder.push(pcm);
    encoder.finish()
}

pub(crate) fn usable(features: &Features) -> bool {
    features.rows.len() == STEPS
}

#[derive(Clone, Debug)]
pub(crate) struct Prediction {
    pub label: String,
    pub score: f32,
    pub margin: f32,
    pub accepted: bool,
    pub centroid_agrees: bool,
}

/// Unit-vector cosine cost on a narrow diagonal band. Both ends must match.
/// Penalize insertions to avoid matching arbitrary words with the same suffix.
fn similarity(a: &Features, b: &Features) -> f32 {
    const BAND: usize = 6;
    let ratio = a.duration.min(b.duration) as f32 / a.duration.max(b.duration) as f32;
    if ratio < 0.58 {
        return 0.;
    }
    let mut prev = [f32::INFINITY; STEPS + 1];
    prev[0] = 0.;
    for (i, row) in a.rows.iter().enumerate() {
        let mut next = [f32::INFINITY; STEPS + 1];
        for j in i.saturating_sub(BAND)..(i + BAND + 1).min(STEPS) {
            let mut sums = [0f32; 4];
            for (x, y) in row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(b.rows[j].as_chunks::<4>().0)
            {
                for k in 0..4 {
                    sums[k] += x[k] * y[k];
                }
            }
            let dot = sums.into_iter().sum::<f32>();
            let prior = prev[j].min(next[j].min(prev[j + 1]) + 0.18);
            let cost = (1. - dot).max(0.);
            next[j + 1] = prior + cost * (0.8 + cost);
        }
        prev = next;
    }
    (1. - prev[STEPS] / STEPS as f32 - (1. - ratio) * 0.16).clamp(0., 1.)
}

#[derive(Clone, Debug)]
struct Class {
    label: String,
    takes: Vec<Features>,
    threshold: f32,
    center: Vec<f32>,
}

fn support(scores: impl Iterator<Item = f32>) -> f32 {
    let (mut best, mut second) = (0., 0.);
    for score in scores {
        if score > best {
            second = best;
            best = score;
        } else if score > second {
            second = score;
        }
    }
    0.5 * (best + second)
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Classifier {
    classes: Vec<Class>,
}

impl Classifier {
    pub(crate) fn train(samples: Vec<(String, Features)>) -> Self {
        let mut groups: BTreeMap<String, Vec<Features>> = BTreeMap::new();
        for (label, sample) in samples {
            if !usable(&sample) || label.trim().is_empty() {
                continue;
            }
            let group = groups.entry(label).or_default();
            if group.len() < MAX_TAKES && !group.contains(&sample) {
                group.push(sample);
            }
        }
        let mut classes = Vec::new();
        for (label, takes) in groups {
            if takes.len() < MIN_TAKES {
                continue;
            }
            let mut loo: Vec<_> = takes
                .iter()
                .enumerate()
                .map(|(i, take)| {
                    support(
                        takes
                            .iter()
                            .enumerate()
                            .filter(|(j, _)| *j != i)
                            .map(|(_, other)| similarity(take, other)),
                    )
                })
                .collect();
            loo.sort_unstable_by(f32::total_cmp);
            // One bad take should not authorize unrelated speech. Reject classes
            // with no repeatable acoustic pattern even when the sample count fits.
            let median = loo[loo.len() / 2];
            if median < FLOOR {
                continue;
            }
            let threshold = (median - 0.06).max(FLOOR);
            let mut center = vec![0.; STEPS * BANDS * 2];
            for sample in &takes {
                for (dst, src) in center.iter_mut().zip(sample.rows.as_flattened()) {
                    *dst += *src / takes.len() as f32;
                }
            }
            classes.push(Class {
                label,
                center,
                takes,
                threshold,
            });
        }
        Self { classes }
    }

    pub(crate) fn contains(&self, label: &str) -> bool {
        self.classes.iter().any(|class| class.label == label)
    }

    /// Squared Euclidean distance to a class mean or its closest example.
    /// This pass ranks proposals and never authorizes a command by itself.
    pub(crate) fn nearest(&self, input: &Features, by_take: bool) -> Option<(&str, f32)> {
        if !usable(input) {
            return None;
        }
        let dist = |rows: &[f32]| {
            let mut lanes = [0.0f32; 8];
            for (a, b) in rows
                .as_chunks::<8>()
                .0
                .iter()
                .zip(input.rows.as_flattened().as_chunks::<8>().0)
            {
                for i in 0..8 {
                    let delta = a[i] - b[i];
                    lanes[i] += delta * delta;
                }
            }
            lanes.iter().sum::<f32>() / STEPS as f32
        };
        self.classes
            .iter()
            .map(|class| {
                let distance = if by_take {
                    class
                        .takes
                        .iter()
                        .map(|f| dist(f.rows.as_flattened()))
                        .fold(f32::INFINITY, f32::min)
                } else {
                    dist(&class.center)
                };
                (class.label.as_str(), distance)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    pub(crate) fn predict(&self, input: &Features) -> Option<Prediction> {
        self.predict_excluding(input, None)
    }

    // Classes are trained independently. Ignoring the withheld class here
    // is equivalent to retraining on all the others for each unknown probe.
    pub(crate) fn predict_excluding(
        &self,
        input: &Features,
        omit: Option<&str>,
    ) -> Option<Prediction> {
        if !usable(input) {
            return None;
        }
        let mut best = None;
        let (mut score, mut second) = (0., 0.);
        for class in &self.classes {
            if Some(class.label.as_str()) == omit {
                continue;
            }
            let value = support(class.takes.iter().map(|x| similarity(input, x)));
            if value > score {
                best = Some(class);
                second = score;
                score = value;
            } else if value > second {
                second = value;
            }
        }
        let class = best?;
        let margin = score - second;
        Some(Prediction {
            label: class.label.clone(),
            score,
            margin,
            accepted: score >= class.threshold && margin >= MARGIN,
            centroid_agrees: omit.is_none()
                && self
                    .nearest(input, false)
                    .is_some_and(|(id, _)| id == class.label),
        })
    }
}

#[cfg(test)]
#[path = "acoustic/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "acoustic/bench.rs"]
mod bench;
