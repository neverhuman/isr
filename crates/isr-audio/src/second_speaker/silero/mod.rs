//! Silero VAD v6.2.0, 16 kHz branch. See README.md for weight layout and provenance.
//!
//! The 64 preceding samples are part of the model input. Feeding just the new
//! 512 samples changes the number of STFT frames and invalidates calibration.

use std::sync::Arc;

use rustfft::{num_complex::Complex32, Fft, FftPlanner};

pub(crate) struct Silero {
    weights: Box<[f32]>,
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
    window: [f32; 256],
    context: [f32; 64],
    hidden: [f32; 128],
    cell: [f32; 128],
}

impl Silero {
    pub(crate) fn new() -> Self {
        let data: &[u8; 890_372] = include_bytes!("vad.f32le");
        let fft = FftPlanner::new().plan_fft_forward(256);
        Self {
            weights: data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
            scratch: vec![Complex32::default(); fft.get_inplace_scratch_len()],
            fft,
            // Periodic Hann. The exported STFT basis uses a 256-point DFT.
            window: std::array::from_fn(|i| {
                (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / 256.0).cos()) as f32
            }),
            context: [0.0; 64],
            hidden: [0.0; 128],
            cell: [0.0; 128],
        }
    }

    pub(crate) fn reset(&mut self) {
        self.context.fill(0.0);
        self.hidden.fill(0.0);
        self.cell.fill(0.0);
    }

    pub(crate) fn score(&mut self, frame: &[f32; 512]) -> f32 {
        let mut samples = [0.0; 640];
        samples[..64].copy_from_slice(&self.context);
        samples[64..576].copy_from_slice(frame);
        // Reflect padding skips the last sample.
        for i in 0..64 {
            samples[576 + i] = frame[510 - i];
        }
        self.context.copy_from_slice(&frame[448..]);
        let spectrum: [[f32; 129]; 4] = std::array::from_fn(|t| {
            let mut buf: [Complex32; 256] =
                std::array::from_fn(|i| Complex32::new(samples[t * 128 + i] * self.window[i], 0.0));
            self.fft.process_with_scratch(&mut buf, &mut self.scratch);
            std::array::from_fn(|i| buf[i].norm_sqr().sqrt())
        });

        let mut w = Weights(&self.weights);
        let a: [[f32; 128]; 4] = w.conv(&spectrum, 1);
        let b: [[f32; 64]; 2] = w.conv(&a, 2);
        let c: [[f32; 64]; 1] = w.conv(&b, 2);
        let d: [[f32; 128]; 1] = w.conv(&c, 1);

        // Single LSTM step. PyTorch packs input, forget, candidate, output gates.
        let mut gates = [0.0; 512];
        gates.copy_from_slice(w.take(512));
        project(&d[0], w.take(128 * 512), &mut gates);
        project(&self.hidden, w.take(128 * 512), &mut gates);
        let bias = w.take(1)[0];
        let head = w.take(128);
        debug_assert!(w.0.is_empty());
        let mut logit = bias;
        for i in 0..128 {
            self.cell[i] =
                sigmoid(gates[i + 128]) * self.cell[i] + sigmoid(gates[i]) * gates[i + 256].tanh();
            self.hidden[i] = sigmoid(gates[i + 384]) * self.cell[i].tanh();
            logit += head[i] * self.hidden[i].max(0.0);
        }
        sigmoid(logit)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct Weights<'a>(&'a [f32]);

impl<'a> Weights<'a> {
    fn take(&mut self, n: usize) -> &'a [f32] {
        let (part, rest) = self.0.split_at(n);
        self.0 = rest;
        part
    }

    /// Three-tap, zero-padded convolution. Taps that only ever multiply
    /// padding were omitted when packing the two shortest layers.
    fn conv<const IN: usize, const OUT: usize, const N: usize, const M: usize>(
        &mut self,
        input: &[[f32; IN]; N],
        stride: usize,
    ) -> [[f32; OUT]; M] {
        let bias = self.take(OUT);
        let mut out = [[0.0; OUT]; M];
        for row in &mut out {
            row.copy_from_slice(bias);
        }
        let first = usize::from(M == 1);
        let last = if N == 1 { 1 } else { 2 };
        for tap in first..=last {
            let kernel = self.take(IN * OUT);
            for (t, row) in out.iter_mut().enumerate() {
                let pos = t * stride + tap;
                if (1..=N).contains(&pos) {
                    project(&input[pos - 1], kernel, row);
                }
            }
        }
        for v in out.iter_mut().flatten() {
            *v = v.max(0.0);
        }
        out
    }
}

/// Input-major weights keep adjacent output channels contiguous for SIMD.
fn project<const IN: usize, const OUT: usize>(
    input: &[f32; IN],
    weights: &[f32],
    out: &mut [f32; OUT],
) {
    for (&sample, row) in input.iter().zip(weights.as_chunks::<OUT>().0) {
        for (y, &w) in out.iter_mut().zip(row) {
            *y += sample * w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_scores_match_onnx_including_context_and_reset() {
        // ONNX Runtime scores for a modulated sawtooth with quiet bookends.
        // This artificial signal exercises both sides of the 0.85 threshold.
        let expected = [
            0.00166982, 0.7002013, 0.8547949, 0.8279799, 0.92592335, 0.957379, 0.9061475,
            0.9550683, 0.97509503, 0.9528959, 0.961426, 0.9242296, 0.8913591, 0.91524196,
            0.08627912, 0.06612194,
        ];
        let mut vad = Silero::new();
        for _ in 0..2 {
            for (t, p) in expected.into_iter().enumerate() {
                let frame = std::array::from_fn(|i| {
                    let sample = t * 512 + i;
                    if (1..14).contains(&t) {
                        let gain = if (sample / 820) % 2 == 1 { 45.0 } else { 202.0 };
                        ((sample % 38) as f32 - 19.0) * gain / 32768.0
                    } else {
                        0.0
                    }
                });
                let score = vad.score(&frame);
                assert!((score - p).abs() < 1e-4, "frame {t}: {score} vs {p}");
            }
            vad.reset();
        }
    }
}
