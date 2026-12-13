# Practicing a command by sound

Use five to ten natural repetitions of one phrase with the microphone, speaker settings and room you plan to use. Leave a pause between repetitions. Use a separate label for a different phrase. The typed label names the training examples even if JSR mistranscribes a name such as “Jankurai”.

A **score** is an acoustic similarity from 0 to 1. The **margin** is the gap to the runner-up, or the score itself with one candidate. Neither is a calibrated probability. If the takes do not form a consistent group, repeat the exercise. For a low margin, try phrases with more distinctive sounds. Prefixes can change as more words arrive, especially in “run …” versus “run … tomorrow”. Never authorize an action from a prefix.

The [live router](../crates/isr-cli/src/orchestrator/commands.rs) streams a preview in the Commands view. At the endpoint it gives exact text matches priority. An acoustic match alone requires a nonempty JSR transcript, passes through additional routing checks and opens a confirmation prompt. In these benchmarks, an acceptance means that the acoustic candidate passed both thresholds. It never counts a command as executed.

## How the matcher works

The [Rust implementation](../crates/isr-cli/src/commands/acoustic.rs) uses the existing JSR `ultra-frontend` dependency. The pinned JSR version also provides `CommitPassSession::accept_i16_live_tapped` for observing encoder layers during decode. The independent frontend can operate on practice audio before any recognized text exists, including while the ASR decoder is idle. It also handles stored WAVs without running an ASR model over them.

- The encoder consumes 16 kHz mono PCM16, produces an 80-bin log-mel spectrum every 10 ms over a 25 ms window and pools adjacent bins into 20 bands. Its history holds up to eight seconds. A prefix read leaves the stream intact.
- Activity, duration and spectral variation checks reject silence, tiny transients and stationary inputs. These checks provide recording quality control. They cannot distinguish all non-speech from speech.
- The matcher trims quiet edges, pools the signal into 48 time slices and centers the log spectra to reduce microphone and gain differences. It adds 20 temporal derivatives weighted by 0.75 to the 20 bands, then normalizes each row. This uses 1,920 floats per take.
- Training keeps up to ten distinct usable patterns per command. For each take it finds the two most similar other takes with the same label. The median of these leave-one-out scores must reach 0.64. This yields a threshold of the larger of 0.64 and the median minus 0.06.
- At prediction time, constrained dynamic time warping aligns both endpoints within a six-slice band. Duration mismatch, insertions and large local spectral discrepancies cost extra. A class score averages its best two matches. Acceptance also requires a margin of at least 0.08. The classifier can return no candidate.

## Streaming decisions

The [tracker](../crates/isr-cli/src/commands/stream.rs) compares the running features with the mean for each enrolled command by squared Euclidean distance every 80 ms. JSR continues on the same audio. Two consecutive matching proposals, at least 200 ms of quiet and an accepted time-aligned match allow ISR to check the live transcript. A complete, compatible partial can request an early JSR endpoint. A known prefix, an audit, a negation or a competing request keeps the normal wait. New speech clears the pending verification. Long pauses can still split an utterance.

The endpoint uses the normal wake and echo checks. Exact text wins. On a transcription error, automatic dispatch needs centroid agreement, a score of at least 0.76, a margin of at least 0.16, a unique close phrase ending with the same word and an [allowlisted local action](../crates/isr-cli/src/commands/local.rs). Other eligible acoustic matches open a keyboard confirmation. A rejected match leaves ordinary recognition in control.

## Evaluate your own commands

Run `isr commands evaluate` with playground mounted. This command reads the current set without executing commands or starting a reasoning model. It holds out each of the ten most recent takes per label in turn and refits all eligible classes. Six takes allow one test and five training examples in each fold. Labels with only five takes can compete but are never scored. Ranking, accepted predictions and abstentions are separate. To probe unknown phrases, the evaluator also tries each clip after excluding its entire class.

- Use `--latest-session` for a stronger test after practicing again. ISR reserves the newest batch for each eligible label and fits on up to ten older takes. It reports an error if no label has enough previous takes. A session is one save and may be only minutes apart from another.
- Use `--negatives DIR` for a flat directory of unrelated single-utterance WAVs up to eight seconds long. Check every phrase against the full catalog including aliases. A valid alias for an enrolled command is a positive.
- Use `--jsr` for a dry run of the first live endpoint on 20 ms packets, a 480 ms initial hangover, adaptive end-of-turn scoring and two seconds of trailing silence. It compares the normal endpoint with accelerated routing. This simulation excludes wake policy, echo, device capture, project vocabulary and action execution. Time saved is the difference in audio positions. The last sample over 512 PCM units gives only a rough check for clipping.
- Use `--json` for per-take IDs, zero-based take numbers, rankings, scores and timings. Keep reports with your private files on playground.

## M4 Max measurements

The measurements below cover the matcher in isolation. Playback, ASR endpointing, command execution, model loading and storage access are outside the timings. The benchmark used an optimized Rust test binary with thin LTO and 1,000 warm passes over a 1.146 s “Run Jankurai audit” clip. Each of ten commands had six takes.

| Work | Median | p95 | p99 |
|---|---:|---:|---:|
| Stream one 20 ms packet | 4.5 µs | 5.7 µs | 5.9 µs |
| Pool a finished clip | 1.9 µs | 2.8 µs | 5.5 µs |
| Search ten commands | 113 µs | 126 µs | 137 µs |
| Replay entire clip, pool and search | 379 µs | 421 µs | 457 µs |
| Search a 100-label workload | 1,146 µs | 1,257 µs | 1,338 µs |

The 100-label timing repeats the ten groups ten times. This only measures scaling. Repeated classes tie and fail the margin check.

### Recognition and abstention

The benchmark rejected duplicate PCM across the 60 training and 160 evaluation WAVs. Six speaking rates of the macOS Samantha voice formed enrollment. The four other rates used the same synthesizer, which can reuse speech units. Threshold choices used development examples from these phrase families, including near misses. Results show feasibility on these fixtures and require independent validation on real, held-out human commands.

| Audio | Correct acceptances | Wrong acceptances | Abstentions |
|---|---:|---:|---:|
| Leave one take out and retrain | 60/60 | 0 | 0 |
| Four other Samantha rates | 40/40 | 0 | 0 |
| Same commands with two untrained voices | 0/20 | 0 | 20 |
| Other synthetic phrases including negation, extra words and changed objects | — | 1/100 | 99 |
| Unrelated LibriTTS-R read speech | — | 0/12 | 12 |

The matcher confused “How many screens were open” with “How many screens are open” at one rate. The streaming text check blocks this tense change from automatic near-match dispatch. The test here scores only audio.

At 50%, 75% and 90% of each clean Samantha evaluation file, the correct class ranked first on 4, 32 and 40 of the 40 clips. Only 0, 0 and 17 candidates respectively cleared both thresholds. This supports a preview while listening. It does not establish that acting before an endpoint is safe. These results also cannot establish speaker identity or a production false-activation rate.

**Practice in the intended room.** A synthetic room test added delayed copies at 16, 32.6 and 54 ms, varied gain, padded the clip and added deterministic broadband noise. On 20 Samantha test clips per condition, clean enrollment accepted 13, 13 and 9 correct commands respectively at nominal 45, 30 and 20 dB signal-to-noise ratio. Enrollment through the same simulated room at 30 dB accepted 20/20 at each level and rejected 98/100 distorted distractors at 30 dB. Both versions had zero wrong accepts on those command clips. A real room can change more than this simulation.

## Reproduce on macOS

Use Bash with playground mounted and the Samantha, Karen and Daniel voices installed. The [optional benchmark](../crates/isr-cli/src/commands/acoustic/bench.rs) does not change personal enrollment. Synthesis varies with system and voice versions. Some requested speeds produce identical waveforms, so the benchmark checks every recording for duplicates. Optionally set `ISR_READERS` to the [latency fixtures](mac-response-latency.md#reproduce) `mixed` directory to include the 12 human recordings.

```bash
set -eu
export ISR_COMMAND_BENCH
ISR_COMMAND_BENCH="$(mktemp -d /Volumes/playground/isr/.command-test.XXXXXXXX)"
trap 'rm -rf "$ISR_COMMAND_BENCH"' EXIT
commands=(
  "Run Jankurai audit"
  "Show Admiralty status"
  "How many screens are open"
  "How many files in Downloads"
  "Largest files in Downloads"
  "What time is it"
  "How much storage is free"
  "What's running right now"
  "Current battery level"
  "List active projects"
)
negatives=(
  "Don't run Jankurai audit"
  "Run Jankurai audit tomorrow"
  "Did you run Jankurai audit"
  "Show Admiralty settings"
  "Show Admiralty"
  "How many screens are closed"
  "How many photos in Downloads"
  "Delete files in Downloads"
  "Largest folder in Downloads"
  "What day is it"
  "How much storage is left on my phone"
  "What's wrong with that"
  "Current temperature"
  "List active branches"
  "Please be quiet"
  "The weather is lovely"
  "Thanks for your help"
  "Start a new conversation"
  "Stop"
  "Who are you"
)
distractors=(
  "Run Jankurai"
  "Stop Jankurai audit"
  "Skip Jankurai audit"
  "No Jankurai audit"
  "Run Jankurai test"
  "How many screens were open"
  "How many files in Documents"
  "How many files are open"
  "Largest files on desktop"
  "Smallest files in Downloads"
  "Oldest files in Downloads"
  "What time is it there"
  "What time was it"
  "How much memory is free"
  "What's running right now on the Mac"
  "Current battery health"
  "Current battery"
  "List active processes"
  "List inactive projects"
  "Don't list active projects"
)
record() {
  say -v "$1" -r "$2" -o "$ISR_COMMAND_BENCH/$1-$2-$3.wav" \
    --file-format=WAVE --data-format=LEI16@16000 "$4"
}
for i in "${!commands[@]}"; do
  for rate in 125 140 170 185 200 215 180 190 195 205; do
    record Samantha "$rate" "$i" "${commands[$i]}"
  done
  for voice in Daniel Karen; do
    record "$voice" 180 "$i" "${commands[$i]}"
  done
done
for i in "${!negatives[@]}"; do
  for voice in Samantha Daniel Karen; do
    record "$voice" 180 "neg$i" "${negatives[$i]}"
  done
  for rate in 148 203; do
    record Samantha "$rate" "other$i" "${distractors[$i]}"
  done
done
cargo test --locked --release -p isr-cli commands::acoustic::bench::command_corpus -- --ignored --nocapture
```
