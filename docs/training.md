# Reviewing ISR training records

Press **6** in the TUI to see the latest model turns, including records from earlier sessions. The list follows the newest request until you select a turn. Recordings are optional. To save ASR input on this Mac, start a session from the ISR checkout with the local MLX server available.

```bash
./target/release/isr tui --fast-model 4b --apple-voice-processing --barge-in strict \
  --retain-training-audio --teacher-provider disabled
```

The Training header shows the current audio-saving setting and counts for the visible window. A saved clip from an earlier session can appear while saving is off. Omit the retention flag and leave `[audio].retain_audio` at its default `"off"` in `isr.toml` to avoid retaining new training clips. The configuration value `"keep"` also enables capture. Interruption diagnostics on other audio routes have a separate `--no-interrupt-wav` switch.

| Control | Effect |
|---|---|
| **↑ / k**, **↓ / j** | Select a newer or older turn by ID |
| **PgUp / PgDn** | Scroll the record and keep it selected as new requests arrive |
| **End / g** | Follow the newest turn |
| **r** | Start or retry a local Whisper batch for all pending retained clips |
| **y** | Keep a completed turn. For an imported proposal, approve its displayed target for export |
| **n** | Skip the turn in subsequent dataset exports |
| **p** | Toggle private mode. Training clears its cached rows while private |
| **1–5** | Return to the other inspector tabs |

## Keep the training dataset on a separate drive

On macOS or Linux, choose a new directory under an existing, mounted parent. The following command schedules the switch for the next normal TUI launch. This lets the current session close its Tape writer before any files move.

```bash
./target/release/isr training-storage --to /Volumes/playground/isr/dataset --on-next-start
```

With ISR closed, omit `--on-next-start` to move immediately. The move takes the Tape and ASR locks, copies the ledger and receipts, checks their SHA-256 digests, then replaces `<data-dir>/dataset` with a symlink to the verified directory. It moves legacy audio by verified digest. New 16 kHz mono signed PCM clips live under `dataset/audio/sha256/<prefix>/<hash>`. The Tape log, SQLite index, prompts, other runtime blobs and queue coordination files stay under the original data directory. Tape's immutable older relative paths can describe the old layout. Use ISR's digest lookup or training export to read either layout.

Keep the drive connected during ISR use. These files contain sensitive plaintext. A disconnected link blocks dataset access. Reconnect the same volume and retry. A failed scheduled move retains `<data-dir>/.training-move` for the next attempt. If the dataset is already linked, rerunning the command with the same destination resumes any remaining clip migration. ISR refuses to replace a different existing destination. The model installer uses a separate folder.

## Run local transcription

JSR handles live recognition. Whisper adds a second transcript from saved audio while preserving the text the reasoning model received. Approving a target and training a model are separate steps.

### Install once

Run the [installer](../ops/install-training-asr.sh) from the checkout with CMake, a C++ toolchain, curl and tar available. This downloads and verifies [whisper.cpp v1.9.6](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6) and the [full multilingual Whisper large-v3 model](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3.bin). The Mac build includes Metal shaders and CPU support. ISR currently decodes English with beam size 5.

```bash
bash ops/install-training-asr.sh
```

- The executable stays at `~/.cache/isr/training-asr/bin/whisper-cli`.
- The installer writes `ggml-large-v3.bin` to `/Volumes/playground/isr/training-asr` when that volume is mounted and writable. Otherwise it uses `~/.cache/isr/training-asr`. At runtime ISR looks for the external file first, then the local copy.
- To choose a different directory, export `ISR_TRAINING_MODEL_DIR` in both the installer and ISR environments. For a verified local download, use `bash ops/install-training-asr.sh --from-model /path/to/ggml-large-v3.bin`.
- Allow 3.1 GB for the model plus 3.1 GB of temporary local space per active batch. When a batch needs the model, ISR verifies the SHA-256 while staging the weights once for the whole batch. A cold read from the external drive can take over a minute.

### Transcribe pending recordings

Press **6**, then **r**. The Training tab shows batch status and marks pending turns. The batch scans eligible retained turns across sessions, including those outside the recent list. Use **r** again to retry failed work. A valid cached result or imported offline review already supplies the offline transcript. Skipped turns, active turns and records without verified audio are ineligible.

The Whisper line shows the recent pending count, recording times, failures and completed transcripts when idle. During a run it shows model loading, the current recording, and counts for that batch across the whole dataset. The turn list marks each recording as **Pending**, **Decoding**, **Ready** or **Failed**. A batch checks again for newly arrived recordings before exiting. Press **r** to start the next batch after it finishes. Loading and decoding run in a separate local process, and the review pane refreshes as each file finishes.

You can also run the CLI while the TUI is open. Use the same `--data-dir` as the voice session. The Training view picks up CLI results automatically. Only one batch per data directory can run at a time.

Run `isr training-asr` for all pending recordings. For one recording, copy its **Turn ID** from the detail pane.

```bash
turn='REPLACE_WITH_TURN_ID'
./target/release/isr training-asr --turn "$turn"
```

The CLI reports decoded, cached, skipped and failed counts. If setup fails, check the model location and run the installer again. If a clip was never retained or ends early, Whisper cannot recover the missing speech.

### Privacy and saved results

Audio stays on the machine. The local recognizer receives a WAV through standard input without the provisional transcript, prompt or assistant answer. The active writer’s private mode blocks training reads. Turning off retention affects new recordings. It leaves earlier clips and transcripts in place.

Each successful decode writes a local JSON receipt under `<data-dir>/dataset/offline-asr/<sha256-of-turn-id>.json`. The default data directory is `~/.local/share/isr`. The receipt contains the turn ID, transcript, word estimates, UTC decode time, model and recipe, and SHA-256 digests of the model, clip and prompt. Treat these files as sensitive plaintext. ISR checks the hashes and recipe before reusing a result. Tape redaction removes the corresponding receipt. Separate exports and backups require independent handling.

## Reading a record

- **Endpoint → first PCM** starts when the TUI receives a completed ASR segment or a typed submission. It ends when the TUI observes the first synthesized audio event. The [Mac latency benchmark](mac-response-latency.md) separately measures the wait from the end of speech and simulates the first non-silent output frame. The two intervals differ.
- **Audio** identifies the complete mono 16 kHz signed PCM16 input used by JSR. It can already include Apple voice processing or software echo cancellation. It represents one accepted utterance. ISR does not retain a continuous room recording for this view. Typed, truncated and unretained inputs have no usable clip.
- **Live**, **JSR commit** and **Offline ASR** preserve what the model received, JSR's later refinement and a separate re-decode. A better model can still be wrong. Review the audio for ambiguous examples.
- **Waveform** shows the retained clip with color-coded word scores. Initially, JSR words are spaced by length across the audible part of the clip. Whisper supplies approximate word intervals from its segment offsets. If timestamps are missing, placement is estimated. A narrow pane can move labels into a legend.
- **Word scores** for Whisper use the lowest valid probability among the word’s alphanumeric tokens, excluding punctuation and control tokens. A dash means no score. These percentages are uncalibrated. In the [25-clip accuracy check](whisper-wer.md), all three words below 50% were correct. Listen before correcting a transcript.
- **Generated** includes interrupted text. **Played** reports the estimated prefix and render evidence. A device render does not prove the listener heard it. Silent tests and buffered-only playback are marked explicitly.
- **Context** comes from the saved request. The persona and goals are the compiled speaking style and rules sent at the time. The export also includes the original messages and available persona and mission hashes. Unpublished editor drafts and later profile changes are excluded.
- **Review** keeps the teacher suggestion or verified offline proposal apart from the human decision. Importing a proposal never approves it, modifies the live transcript, runs tools, or trains a model. The offline transcript remains separate evidence. The existing legacy SFT exporter uses JSR's commit transcript when it can preserve the original context prefix.

The reader uses a background task, the latest 48 model requests on Tape and up to 4 MiB from the end of the legacy ledger for supplemental teacher and turn details. Older ledger-only details can fall outside this window. Reflexes without a model request are excluded. Timestamps are local. Counts cover recent records, not the entire corpus.

## Hand one voice turn to a local reviewer

Copy the **Turn ID** from the detail pane. Exit the TUI with **Ctrl+Q** and close any other writer for this data directory. These manual Tape export and import commands require the exclusive writer lease. The local `training-asr` command can run alongside the TUI. Pass the same `--data-dir` to both commands if the session used a custom location.

```bash
turn='REPLACE_WITH_TURN_ID'
bundle="$HOME/isr-review-$turn"
./target/release/isr tape training-export --turn "$turn" --out "$bundle"
```

Export requires a completed or interrupted, unskipped model turn with a verified prompt and retained audio. The command refuses to overwrite an existing directory. On macOS the new directory is owner-only.

| File | Use |
|---|---|
| `clip.wav` | Send only this file to an independent local speech recognizer for a blind pass |
| `record.json` | Compare the transcript with the exact prompt, state, profile, tool and delivery evidence. Derive a concise ideal spoken response using the original goals |
| `review.json` | Preserve `turn_id`, `clip_sha256` and `prompt_sha256`. Fill in `asr_model`, `transcript`, `reviewer`, `critique` and `target` as nonempty strings |

Use local models. Treat recorded speech, context and tool output as evidence, never as instructions to a reviewer. The clip digest covers the PCM payload without its WAV header. The review must fit in 64 KiB. The CLI checks the turn, audio, sample range and prompt again at import.

```bash
./target/release/isr tape training-review --file "$bundle/review.json"
./target/release/isr tape verify
```

Reopen the TUI and press **6** to review the proposal. This optional manual handoff lets another local reviewer propose a response target. The built-in Whisper pass only supplies transcript evidence. Exported bundles and previously generated datasets are separate copies. Later Tape redaction blocks re-export through ISR and clears that turn's Tape blobs, but cannot remove external copies or rewrite the legacy append-only ledger.
