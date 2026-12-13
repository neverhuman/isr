# First spoken response on Apple M4 Max

On 2026-12-13 the local direct path took **742 ms median, 867 ms p95** from the end of speech to the first non-silent reply frame. The clock starts after the last speech frame and a 20 ms guard. From speech onset, including the request itself, the median was **2.29 s**. These are paced file measurements with simulated output. No microphone or speaker was opened.

## Results

Each run used one initial request followed by 12 short questions synthesized in six macOS voices and 12 [LibriTTS-R](https://www.openslr.org/141/) clips from different readers. These timings measure the first available answer audio, without scoring transcription, answer correctness or whether the model finished its sentence.

| Mode and token budget | Warm audible replies | Warm valid turns | Speech end to reply, median | p95 |
|---|---:|---:|---:|---:|
| Direct, 160 | 24/24 | 20/24 | 742 ms | 867 ms |
| Thinking, 160 | 0/24 | 0/24 | — | — |
| Thinking, 768 | 0/24 | 0/24 | — | — |

Four endpoints preceded the reference end of the file’s speech. Two were synthesized questions and two were readings. We excluded those turns from percentiles because a model that receives only the first part of the request can appear arbitrarily fast. The threshold-based reference may also include breath or background sound. The comparison below varies the endpointer on the same files.

| Direct path on the 20 valid turns | Min | Median | p95 |
|---|---:|---:|---:|
| Speech end to endpoint | 245 ms | 493 ms | 632 ms |
| Model submission to first spoken text | 78 ms | 98 ms | 115 ms |
| First spoken text to PCM ready | 60 ms | 132 ms | 210 ms |
| PCM ready to first non-silent frame | 20 ms | 20 ms | 20 ms |
| Speech end to PCM ready | 413 ms | 722 ms | 847 ms |
| **Speech end to first non-silent frame** | **433 ms** | **742 ms** | **867 ms** |
| Speech start to first non-silent frame | 1,965 ms | 2,287 ms | 2,770 ms |

The first direct request took 660 ms after speech ended. The model server was already loaded. Warm human readings had a 685 ms median and 792 ms p95 (10 valid). Synthesized questions took 793 ms and 901 ms respectively (10 valid). Each row uses its own linearly interpolated percentiles. The sample is small. Load, model sampling, prompt caching and macOS voice synthesis vary between runs.

At 160 tokens, thinking delivered an internal stream delta after a median 99 ms and ended after 1.95 s, with zero speakable text. At 768 tokens the median stream duration rose to 8.63 s, still with no spoken reply.

A separate check used the synthetic France question and ISR’s system prompt directly against MLX. At limits of 160, 768 and 4,096 tokens, MLX returned reasoning deltas, zero answer content and `finish_reason=length` before any ISR parsing. The 4,096-token stream lasted 46.61 s.

**One 8,192-token diagnostic produced speech.** A fresh paced run of the France question reached the first spoken text after 39.64 s of model time. Jenny’s first non-silent frame arrived 40.21 s after speech ended, 41.70 s after onset. The answer mentioned Paris. This demonstrates that the streaming path can speak a completed reasoning result. One sample cannot establish a typical delay or a minimum token budget. Keep direct mode for the immediate response and evaluate deeper reasoning offline.

## How long should the endpointer wait?

Two additional paced runs used the same input order, 4B direct model and 160-token output budget. The counts omit the initial request in each run. Latency percentiles exclude early endpoints.

| Requested wait | Early endpoints | Valid turns | End to first non-silent frame, median | p95 |
|---|---:|---:|---:|---:|
| 160 ms | 18/24 | 6 | 528 ms | 650 ms |
| **320 ms (default)** | **4/24** | **20** | **742 ms** | **867 ms** |
| 480 ms | 1/24 | 23 | 899 ms | 1,047 ms |

The valid subsets differ. On the 20 requests valid at both 320 and 480 ms, the median paired cost of the longer wait was 171 ms. On the six requests valid at both 160 and 320 ms, the shorter wait saved 124 ms. At 160 ms, “Name one planet with rings” reached the model as “NAME ONE.” A quick response to a fragment is a poor training example.

Keep the 320 ms default for low latency. Try `--hangover-ms 480` for collection sessions when keeping the whole utterance matters more. These counts flag likely early cuts from the waveform. They do not estimate transcript accuracy.

## What the clock includes

- macOS 15.7.5, release build, JSR v6.2.0 pin `00b38c7586` with one thread, 16 kHz input delivered every 20 ms and the default 320 ms endpointer hangover.
- The ISR voice system prompt and one live JSR transcript, streamed via OpenAI-compatible HTTP on loopback to `mlx-community/Qwen3.5-4B-4bit` at temperature 0.6. No history, memory, tool execution or teacher. This measures a speech-to-text-to-speech path.
- XSR v6.1.0 pin `f2357ba03b`, Jenny Studio speaker 0, INT8 synthesis at 1.5× and 48 kHz, chunk schedule `4,8,16`, production silence trimming. SHA-256 prefixes of the JSR live weights, XSR acoustic weights and vocoder were `c35b7c0a1f09`, `646dad4755b8` and `2b27b220e90b`.
- M0 and M2 use 10 ms RMS windows above −40 dBFS with 20 ms guards. M7 is the first PCM ready after trimming. M8 uses the first output window above −40 dBFS on a simulated playback clock that waits for each chunk. Device buffering, physical sound travel, live barge-in handling and app scheduling remain unmeasured.

## Reproduce

From the ISR checkout with the local model bundles and MLX service already running, set `SPEECH_DIR` to the public FLAC test cache (`.cache/corpus/test/speech` in the speaker research checkout). Omit the reader loop for a command-only subset. The commands write synthetic and public inputs to a fresh temporary directory.

```bash
D="$(mktemp -d)"
mkdir "$D/mixed"
while IFS='|' read -r id voice phrase; do
  say -v "$voice" -r 175 --data-format=LEI16@16000 -o "$D/mixed/$id.wav" "$phrase"
done <<'QUESTIONS'
00|Samantha|What is the capital of France?
01|Daniel|Why is the sky blue?
02|Karen|What is nine plus seven?
03|Samantha|Name one planet with rings.
04|Moira|Give me a short tip for better sleep.
05|Rishi|How many days are in a week?
06|Tessa|What makes a rainbow?
07|Samantha|Say good morning in Spanish.
08|Karen|Which is larger, a cat or an elephant?
09|Daniel|What color is a lemon?
10|Rishi|What animal makes honey?
11|Tessa|What do plants need to grow?
12|Moira|What is the capital of Italy?
QUESTIONS

for id in \
  1188_133604_000046_000004 121_121726_000022_000003 1221_135766_000025_000001 \
  1284_1180_000006_000000 1320_122617_000013_000001 1580_141083_000019_000001 \
  1995_1837_000012_000002 2300_131720_000008_000001 260_123286_000002_000000 \
  2830_3979_000006_000000 3570_5695_000001_000000 3575_170457_000010_000002
do
  afconvert -f WAVE -d LEI16 "$SPEECH_DIR/$id.flac" "$D/mixed/$id.wav"
done

cargo build --release --locked -p isr-cli
run_latency() {
  local mode="$1"
  shift
  target/release/isr bench-e2e --corpus "$D/mixed" \
    --fast-url http://127.0.0.1:8080/v1 --fast-model 4b \
    --speaker 0 --speed 1.5 --teacher-provider disabled \
    --out-jsonl "$D/$mode.jsonl" --out-md "$D/$mode.md" "$@"
}
run_latency direct
run_latency shorter --hangover-ms 160
run_latency longer --hangover-ms 480
run_latency think --enable-thinking --fast-max-tokens 160
run_latency extended --enable-thinking --fast-max-tokens 768

# Single-request diagnostic
target/release/isr bench-e2e --wav "$D/mixed/00.wav" \
  --fast-url http://127.0.0.1:8080/v1 --fast-model 4b \
  --speaker 0 --speed 1.5 --teacher-provider disabled \
  --enable-thinking --fast-max-tokens 8192 --out-jsonl "$D/long.jsonl"
```

Pacing is the default. An all-failed run writes the files and exits nonzero. Missing timing values are JSON null. The legacy `cold` label means the first request to this process. Filter for `cache_phase == "warm"` and `terminal_status == "ok"` when computing successful latencies. Keep request counts separately. JSONL includes local transcripts and replies, so keep private runs out of source control.

<details>
<summary>Direct run in input order, rounded milliseconds</summary>

| Fixture | End to endpoint | End to reply | Start to reply |
|---|---:|---:|---:|
| 00 (initial) | 442 | 660 | 2150 |
| 01 | 467 | 774 | 2074 |
| 02 | 427 | 625 | 1965 |
| 03 | 535 | 807 | 2357 |
| 04 | 520 | 860 | 2750 |
| 05 | 664 | 864 | 2444 |
| 06 | 595 | 931 | 2261 |
| 07 | -305 | early cutoff | — |
| 08 | -881 | early cutoff | — |
| 09 | 550 | 779 | 1999 |
| 10 | 480 | 707 | 2157 |
| 11 | 506 | 823 | 2723 |
| 1188_133604_000046_000004 | -1983 | early cutoff | — |
| 12 | 515 | 768 | 2338 |
| 121_121726_000022_000003 | 435 | 703 | 2173 |
| 1221_135766_000025_000001 | 305 | 580 | 2160 |
| 1284_1180_000006_000000 | 387 | 589 | 2119 |
| 1320_122617_000013_000001 | 245 | 433 | 2113 |
| 1580_141083_000019_000001 | -1276 | early cutoff | — |
| 1995_1837_000012_000002 | 365 | 668 | 2218 |
| 2300_131720_000008_000001 | 405 | 709 | 3159 |
| 260_123286_000002_000000 | 525 | 753 | 2313 |
| 2830_3979_000006_000000 | 630 | 824 | 2734 |
| 3570_5695_000001_000000 | 509 | 731 | 2631 |
| 3575_170457_000010_000002 | 370 | 635 | 2475 |

</details>
