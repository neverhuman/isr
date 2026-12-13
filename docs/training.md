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
| **y** | Keep a completed turn. For an imported proposal, approve its displayed target for export |
| **n** | Skip the turn in subsequent dataset exports |
| **p** | Toggle private mode. Training clears its cached rows while private |
| **1–5** | Return to the other inspector tabs |

## Reading a record

- **Endpoint → first PCM** starts when the TUI receives a completed ASR segment or a typed submission. It ends when the TUI observes the first synthesized audio event. The [Mac latency benchmark](mac-response-latency.md) separately measures the wait from the end of speech and simulates the first non-silent output frame. The two intervals differ.
- **Audio** identifies the complete mono 16 kHz signed PCM16 input used by JSR. It can already include Apple voice processing or software echo cancellation. It represents one accepted utterance. ISR does not retain a continuous room recording for this view. Typed, truncated and unretained inputs have no usable clip.
- **Live**, **JSR commit** and **Offline ASR** preserve what the model received, JSR's later refinement and a separate re-decode. A better model can still be wrong. Review the audio for ambiguous examples.
- **Generated** includes interrupted text. **Played** reports the estimated prefix and render evidence. A device render does not prove the listener heard it. Silent tests and buffered-only playback are marked explicitly.
- **Context** comes from the saved request. The persona and goals are the compiled speaking style and rules sent at the time. The export also includes the original messages and available persona and mission hashes. Unpublished editor drafts and later profile changes are excluded.
- **Review** keeps the teacher suggestion or verified offline proposal apart from the human decision. Importing a proposal never approves it, modifies the live transcript, runs tools, or trains a model. The offline transcript remains separate evidence. The existing legacy SFT exporter uses JSR's commit transcript when it can preserve the original context prefix.

The reader uses a background task, the latest 48 model requests on Tape and up to 4 MiB from the end of the legacy ledger for supplemental teacher and turn details. Older ledger-only details can fall outside this window. Reflexes without a model request are excluded. Timestamps are local. Counts cover recent records, not the entire corpus.

## Hand one voice turn to a local reviewer

Copy the **Turn ID** from the detail pane. Exit the TUI with **Ctrl+Q** and close any other writer for this data directory. Offline Tape commands use the same exclusive writer lease. Pass the same `--data-dir` to both commands if the session used a custom location.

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

Reopen the TUI and press **6** to review the proposal. The handoff is manual and local. It can use a larger ASR or reasoning model independently of the fast voice loop. Exported bundles and previously generated datasets are separate copies. Later Tape redaction blocks re-export through ISR and clears that turn's Tape blobs, but cannot remove external copies or rewrite the legacy append-only ledger.
