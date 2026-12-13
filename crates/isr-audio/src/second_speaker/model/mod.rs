//! Wave 7, 21 + 22, 10× training set. The input is a *cleaned* microphone
//! frame and the Silero posterior for that same frame. Every operation is
//! causal. The feature order and normalization are part of the frozen model.

use std::{f32::consts::TAU, sync::Arc};

use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use serde::Deserialize;

const FRAME: usize = 512; // 32 ms at 16 kHz
const INPUTS: usize = 44;
const HIDDEN: usize = 32;

pub(crate) struct Model {
    history: History,
    spectrum: Spectrum,
    weights: Weights,
}

impl Model {
    pub(crate) fn new() -> Self {
        Self {
            history: History::default(),
            spectrum: Spectrum::new(),
            weights: Weights::load(),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.history = History::default();
    }

    /// The level of the most recent 800 samples, including the last score's frame.
    pub(crate) fn db50(&self) -> f32 {
        self.history.db50.unwrap_or(-120.0)
    }

    /// Returns the raw logit, before any decision or debounce policy.
    pub(crate) fn score(&mut self, frame: &[f32; FRAME], posterior: f32) -> f32 {
        let bands = self.spectrum.bands(frame);
        let features = self.history.push(frame, posterior, bands);
        self.weights.logit(&features)
    }
}

#[derive(Default)]
struct History {
    tail_energy: f64,
    db50: Option<f32>,
    posteriors: [f32; 3], // newest first
    streaks: [u16; 2],
    levels: [f32; 3],
    periodicity: f32,
    spectra: [Option<[f32; 8]>; 3],
}

impl History {
    fn push(&mut self, x: &[f32; FRAME], p: f32, bands: [f32; 8]) -> [f32; INPUTS] {
        let mut f = [0.0; INPUTS];
        // Training columns 0..12. Before the first frame, the 50 ms window
        // is padded with silence, while the prior dB values start at zero.
        let tail = energy(&x[224..]);
        let db50 = db(((self.tail_energy + energy(&x[..224]) + tail) / 800.0) as f32);
        self.tail_energy = tail;
        self.db50 = Some(db50);
        let level = db(power(x));
        f[0] = p;
        f[1] = db50;
        f[2..5].copy_from_slice(&self.posteriors);
        f[5] = p - self.posteriors[0];
        for (i, cutoff) in [0.5, 0.85].into_iter().enumerate() {
            let streak = &mut self.streaks[i];
            *streak = if p >= cutoff {
                streak.saturating_add(1)
            } else {
                0
            };
            f[6 + i] = f32::from(*streak);
        }
        f[8] = level;
        f[9] = level - self.levels[0];
        f[10] = level - self.levels[2];
        f[11] = db(power(&x[256..])) - db(power(&x[..256]));

        // Training columns 16..24. Crest, voicing, zero crossings, 2 ms
        // bursts, spectral flatness and high/low tilt help distinguish noises.
        let peak = x.iter().map(|s| s.abs()).fold(0.0, f32::max);
        let pitch = periodicity(x);
        f[12] = db(peak * peak) - level;
        f[13] = pitch;
        f[14] = pitch - self.periodicity;
        f[15] = x.windows(2).filter(|w| w[0] * w[1] < 0.0).count() as f32 / 511.0;
        let micro: [f32; 16] = std::array::from_fn(|i| db(power(&x[i * 32..(i + 1) * 32])));
        f[16] = micro.iter().copied().fold(f32::NEG_INFINITY, f32::max) - level;
        f[17] = micro.windows(2).map(|w| (w[1] - w[0]).abs() / 15.0).sum();
        let band_power: f32 = bands.iter().map(|b| 10.0_f32.powf(b / 10.0)).sum();
        f[18] = bands.iter().sum::<f32>() / 8.0 - db(band_power / 8.0);
        f[19] = bands[6] + bands[7] - bands[1] - bands[2];

        // Training columns 24..48. Unavailable spectral changes start at zero.
        for (i, band) in bands.iter().enumerate() {
            f[20 + i] = band - level;
            if let Some(previous) = &self.spectra[0] {
                f[28 + i] = band - previous[i];
            }
            if let Some(older) = &self.spectra[2] {
                f[36 + i] = band - older[i];
            }
        }
        self.posteriors = [p, self.posteriors[0], self.posteriors[1]];
        self.levels = [level, self.levels[0], self.levels[1]];
        self.periodicity = pitch;
        self.spectra = [Some(bands), self.spectra[0], self.spectra[1]];
        f
    }
}

fn db(power: f32) -> f32 {
    10.0 * power.max(1e-12).log10()
}

fn energy(x: &[f32]) -> f64 {
    x.iter().map(|s| f64::from(s * s)).sum()
}

fn power(x: &[f32]) -> f32 {
    x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32
}

/// Maximum normalized autocorrelation over the trained lag range. Extend
/// both energy sums as the overlap grows to avoid subtractive cancellation.
fn periodicity(x: &[f32; FRAME]) -> f32 {
    let mut best = 0.0_f32;
    let mut left = energy(&x[..FRAME - 208]);
    let mut right = energy(&x[208..]);
    for lag in (36..=208).rev().step_by(2) {
        if lag < 208 {
            left += energy(&x[FRAME - lag - 2..FRAME - lag]);
            right += energy(&x[lag..lag + 2]);
        }
        // Independent lanes let LLVM vectorize the hot dot product on ARM
        // and x86. Preserve every sample even when lag is not a multiple of 8.
        let (blocks, rem) = x[lag..].as_chunks::<8>();
        let mut sums = [0.0; 8];
        for (a, b) in x.as_chunks::<8>().0.iter().zip(blocks) {
            for i in 0..8 {
                sums[i] += a[i] * b[i];
            }
        }
        let tail = &x[blocks.len() * 8..];
        let dot = sums.iter().sum::<f32>() + tail.iter().zip(rem).map(|(a, b)| a * b).sum::<f32>();
        best = best.max(dot / ((left as f32) * (right as f32) + 1e-16).sqrt());
    }
    best
}

struct Spectrum {
    window: [f32; FRAME],
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
}

impl Spectrum {
    fn new() -> Self {
        let fft = FftPlanner::new().plan_fft_forward(FRAME);
        Self {
            // Periodic Hann, matching vDSP_HANN_DENORM.
            window: std::array::from_fn(|i| 0.5 - 0.5 * (TAU * i as f32 / FRAME as f32).cos()),
            scratch: vec![Complex32::default(); fft.get_inplace_scratch_len()],
            fft,
        }
    }

    fn bands(&mut self, x: &[f32; FRAME]) -> [f32; 8] {
        const EDGES: [usize; 9] = [1, 4, 8, 16, 32, 64, 112, 176, 257];
        let mut bins: [Complex32; FRAME] =
            std::array::from_fn(|i| Complex32::new(x[i] * self.window[i], 0.0));
        self.fft.process_with_scratch(&mut bins, &mut self.scratch);
        std::array::from_fn(|i| {
            let power: f32 = bins[EDGES[i]..EDGES[i + 1]]
                .iter()
                .map(Complex32::norm_sqr)
                .sum();
            db(power / 49_152.0)
        })
    }
}

#[derive(Deserialize)]
struct Weights {
    mu: Vec<f32>,
    scale: Vec<f32>,
    weight: (Vec<[f32; HIDDEN]>, [[f32; 1]; HIDDEN]),
    bias: ([f32; HIDDEN], [f32; 1]),
}

impl Weights {
    fn load() -> Self {
        let weights: Self = serde_json::from_str(include_str!("model.json"))
            .expect("invalid embedded second speaker model");
        assert_eq!(weights.mu.len(), INPUTS);
        assert_eq!(weights.scale.len(), INPUTS);
        assert_eq!(weights.weight.0.len(), INPUTS);
        weights
    }

    fn logit(&self, features: &[f32; INPUTS]) -> f32 {
        let mut hidden = [0.0_f32; HIDDEN];
        for (i, x) in features.iter().enumerate() {
            let z = ((x - self.mu[i]) / self.scale[i]).clamp(-8.0, 8.0);
            for (h, w) in hidden.iter_mut().zip(&self.weight.0[i]) {
                *h += z * w;
            }
        }
        let output: f32 = hidden
            .iter()
            .enumerate()
            .map(|(i, h)| (h + self.bias.0[i]).max(0.0) * self.weight.1[i][0])
            .sum();
        output + self.bias.1[0]
    }
}

#[cfg(test)]
pub(crate) fn synthetic_frames() -> impl Iterator<Item = [f32; FRAME]> {
    // Deterministic sawtooth + broadband noise, including silence and bursts.
    let mut state = 123_u32;
    [0, 1, 5, 10, 5, 1, 0, 10, 7, 2, 3, 4]
        .into_iter()
        .enumerate()
        .map(move |(tick, amp)| {
            std::array::from_fn(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (state >> 24) as i32 - 128;
                let wave = ((i + tick * FRAME) % (87 + tick)) as i32 - 43;
                (amp * (wave * 9 + noise)) as f32 / 32768.0
            })
        })
}

#[cfg(test)]
mod tests;
