# Interrupting XSR Jenny on macOS

Use the default Mac mic and speakers. Run from the ISR checkout with the
installed XSR v6.1.0 Jenny INT8 bundle, speaker 0 at 1.50×.

```sh
./ops/launch-mac.sh 4b --apple-voice-processing --barge-in strict --speaker 0 --speed 1.50
```

Start with **strict** when false stops are the main problem. Switch to **auto**
if ISR misses quiet or short interruptions. Space and Esc still work. Omit
`--apple-voice-processing` to go back to the standard device path. Omitting
`--barge-in` leaves manual push-to-interrupt enabled, including on the Apple path.

| Mode with Apple voice processing | What can stop XSR |
|---|---|
| `ptt` | Manual interruption only |
| `auto` | Two consecutive fresh Silero scores ≥ 0.85 with a trailing 50 ms level ≥ −46 dBFS on the second score |
| `strict` | All auto conditions plus a Jenny classifier logit ≥ 3.3804684 on the confirming frame |
| `headphones` | Existing Earshot and headphone timing on the processed mic |

The flag affects the whole capture and output session. The model applies to
automatic open-speaker interruption only. It never identifies the user or
grants permission to run a command. Speech from bystanders, a TV, a laugh,
or a residual echo can still cause a stop. Other voices, devices, rooms and
playback speeds need their own validation. No claim of superiority over
Apple's cancellation is implied.

## Audio and decision path

One [VoiceProcessingIO unit](../crates/isr-audio/src/voice_processing.rs)
owns input and output. ISR verifies that processing and AGC are enabled.
The actual 48 kHz render mix supplies the echo reference, including gain
ramps. A 63-tap low-pass decimates the processed mic to mono 16 kHz.
The callback hands fixed packets to a bounded queue. Inference runs off
the audio threads. NLMS is bypassed on this path. Startup fails explicitly
if the requested unit cannot start. Custom input devices, file replay and
headless mode are incompatible with the live flag.

The [streaming scorer](../crates/isr-audio/src/second_speaker/mod.rs)
takes 20 ms packets. Each 512 new samples produce exactly one score, with
64 prior samples for Silero. The 44-feature classifier uses that same
posterior and the processed microphone signal. Both run locally with embedded
weights. See [Silero provenance and MIT notice](../crates/isr-audio/src/second_speaker/silero/README.md)
and the [classifier card](../crates/isr-audio/src/second_speaker/model/README.md).

ISR checks the speech render generation at capture and again before stopping
playback. A chime, idle output, lost reference, mute, capture gap or new turn
invalidates accumulated evidence. The floor still requires two independent
observations. On a confirmed stop, ISR cancels playback and generation, sends
up to 350 ms of processed onset audio to JSR and continues listening without
playing a chime over the next word. A normal end of playback keeps the echo
tail guard.

Interrupt WAV snapshots are disabled on the Apple path. The normal local
interrupt log carries a `voice_score` on packets with fresh evidence. It
contains the posterior, trailing level (`db50`), logit and consecutive votes.
Mic levels describe the processed mic. NLMS diagnostics have no meaning
in this mode. Normal TUI transcript and privacy settings still apply.

## Reproduce a check

```sh
cargo build --release --locked -p isr-cli
target/release/isr bench-voice --live --speaker 0 --speed 1.50
target/release/isr bench-voice --wav /path/to/processed-mic.wav
target/release/isr bench-voice --license
cargo test --locked -p isr-audio
cargo test --locked -p isr-cli bench_voice
```

The live check opens the default devices and plays up to five seconds of
XSR at software gain 0.16. It leaves system volume unchanged. It observes
without stopping playback and prints measurements only. It does not record
audio, start ASR or call a model provider. Check audibility before treating
a quiet-room run as evidence about echo. A successful exit verifies signal
coverage, not the room, the identity of a sound or detection accuracy.

Offline replay expects a **previously echo-cancelled** track covering one
render. It also accepts mono 16 kHz signed little-endian PCM with extension
`.s16le`. The benchmark assumes a valid render for the whole file and discards
an incomplete final 20 ms packet. It has no access to Apple processing offline.

`first_auto_ms` and `first_strict_ms` are first eligible packet ends from
capture start. `first_learned_only_ms` shows the unguarded research classifier
for comparison. A null value means no decision. Subtract a known voice onset
to estimate delay. `processing_us` accumulates wall time inside the detector
and floor code, excluding model load, I/O, echo cancellation and dispatch.
It does not measure electrical power.

## Evidence and limits

On this M4 Max, the port agreed with the reference decisions on all 11,901
frames from 144 local Jenny, human and noise clips. An isolated release loop
took 24.5 µs median and 34.5 µs p99 per 32 ms score for Silero and the
classifier together. These are implementation checks. A separate five-second
ISR hardware check rendered 5,000 ms with 4,960 eligible ms, 154 fresh scores,
one reference gap and zero capture drops. The speakers were muted, so that
run cannot establish an acoustic false-positive rate.

### Simulated rooms, December 13, 2026

The release CLI replayed 2,560 tracks from the Wave 7 J7 test panel. Each
of 640 rooms used the same XSR Jenny return for four variants. Speech and
non-speech sources were added before research DTLN cancellation. Each call
started the ISR scorer cold on the last 1.92 seconds of the processed track
at 16 kHz PCM16. DTLN retained any simulated primer. This tests ISR's
decision rules on a different front end from Apple.

| Decision | Echo stops /640 | Noise stops /640 | Speech detected in time /1,280 | Missed deadline | Median valid delay |
|---|---:|---:|---:|---:|---:|
| Auto | 10 | 41 | 922 (72.0%) | 358 | 150 ms |
| Strict | 0 | 12 | 841 (65.7%) | 439 | 160 ms |
| Classifier alone, diagnostic only | 3 | 38 | 980 (76.6%) | 300 | 100 ms |

A positive requires the first decision after onset and within 300 ms,
before speech end plus 100 ms and before the track ends. Early stops count
as misses. The delay median includes valid late detections. Negatives count
at most one stop per track. The panel reuses 12 Jenny renders, 80 speech
readers and 55 noise creators. Zero observed echo stops cover only 20.5
minutes of simulated echo.

The earlier physical replication used a separate display speaker and an
audible Mac. The Silero rule caught 10/12 voices and the classifier alone
caught 9/12 by 300 ms. Each had one echo stop and two noise stops. Those
were separate research rules. The combined strict rule still needs audible
testing across rooms and live talkers. Leave it opt-in.
