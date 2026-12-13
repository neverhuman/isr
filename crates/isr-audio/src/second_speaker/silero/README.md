# Silero speech probabilities

The 16 kHz branch comes from [Silero VAD 6.2.0](https://pypi.org/project/silero-vad/6.2.0/),
copyright 2020–present Silero Team, distributed under the [MIT license](LICENSE).
Retain the license with distributions containing these weights.

| Artifact | SHA-256 |
|---|---|
| `silero_vad/data/silero_vad.onnx` from the wheel | `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3` |
| `vad.f32le` | `00c9893446e347b20b96b10257ebfef4a657de1a08e167607d1abd8ab72b2494` |

## Reproducing the packed weights

Read the ONNX outer `If` node's `then_branch` (16 kHz). Take the `Constant`
tensors named below, ignoring the prefix `If_0_then_branch__Inline_0__`.
Concatenate these arrays in C order as little-endian float32 without headers.

1. For each `encoder.{i}.reparam_conv` in increasing order 0 through 3,
   emit `bias`, then `weight` transposed from `[out, in, tap]` to
   `[tap, in, out]`. Use taps 0, 1, 2 for layers 0 and 1, taps 1 and 2 for
   layer 2, and tap 1 for layer 3. The omitted taps multiply only padding.
2. Emit the elementwise float32 sum of `decoder.rnn.bias_ih` and
   `decoder.rnn.bias_hh`, then the transpose of `decoder.rnn.weight_ih`
   followed by the transpose of `decoder.rnn.weight_hh`.
3. Emit `decoder.decoder.2.bias` and `decoder.decoder.2.weight`.
   Verify the 890,372-byte result against the hash above.

The STFT uses a periodic Hann window and a 256-point FFT, replacing the
constant DFT basis in the graph. Feed 512 fresh normalized samples each
step. The module retains the preceding 64 samples and both recurrent
states. The unit test checks the resulting posterior sequence against
ONNX Runtime using input shape `[1, 576]` and state shape `[2, 1, 128]`.
