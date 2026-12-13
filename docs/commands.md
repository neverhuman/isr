# Instant commands in ISR

Ask a short question or press **i** to type it. A recognized command runs locally without sending a prompt to the reasoning model. Press **7** or say “Show commands” to browse the catalog.

| Try saying | What happens |
|---|---|
| “How much storage do I have left?” | Free space on the home volume |
| “How many files are in Downloads?” | Count of visible, top-level regular files |
| “Largest files in Downloads” | Up to three names and sizes, spoken aloud |
| “How many screens?” | GNU Screen sessions on reporting Admiralty hosts |
| “Show live work” | In-progress task count with reporting coverage |
| “How many displays are connected to my Mac?” | Physical displays on this Mac |
| “Run Jankurai audit” | Review the fixed audit and confirm with **Shift+Y** |

The catalog starts with [30 Mac actions](local-commands.md), [nine Admiralty queries](admiralty-commands.md) and the audit. Follow the Admiralty guide to enable the observer. Its only remote operation is a fixed, read-only SSH query. A disconnected or stale observer produces an explicit failure. Missing reports are never counted as zero.

## Teach a pronunciation

1. Mount playground. Run `./target/release/isr commands init` once, then start the usual TUI or press **r** in Commands. The default set is personal. No practice audio ships with ISR.
2. Press **7**. Use **↑↓** to choose a phrase. Start with **Run Jankurai audit**, **How many screens are running**, then **How many files are in Downloads**. Record one phrase at a time. Use **−/+** to change the default six takes to any number from five to ten.
3. Press **t** while idle. Say the displayed words once, pause for a second and wait for the counter to advance. Repeat naturally in the room where you will use ISR. Backspace redoes a take. Esc discards the session. Practice bypasses ASR, chat, actions and the conversation training queue.
4. Press **Enter** after the final take. Watch for **Saving … and retraining** and then **Model r…** with fit and total time. The new model is active as soon as that revision appears. Check for **Audio + exact text**. If the takes were inconsistent, repeat the session. When trying the phrase again, check the candidate, similarity and margin on the Commands tab. An uncorroborated acoustic suggestion needs **Shift+Y** within 30 seconds. Esc declines it.

**Add or correct words.** Select the intended action and press **a**, or say “Add new command”. Type a distinct phrase using the correct spelling. **↑↓** selects an action for a new phrase. Choose **Speak a saved reply** to enter your own short answer. Press **Tab** to switch fields, **Ctrl+U** to clear a field and **Enter** to save. Press **t** to practice it. **e** corrects a personal label while keeping its recordings and action. Editing a built-in makes an alias. Use a fresh label for words that sound different. **d**, then **Shift+Y**, deletes the selected personal label and all its takes or clears only the takes on a built-in.

## Routing and limits

- The existing wake, echo, editor and safety checks take priority. The command path is available from the local TUI. A WebSocket prompt cannot invoke it. Private mode disables it. Read-only mode blocks edits, practice and audits.
- Whole-phrase lookup handles case, punctuation, a leading “Jarvis” and polite requests. Complete matches run read-only actions immediately. A typed or spoken audit always needs a visible keyboard confirmation. ISR accepts bindings to fixed actions or short replies. New executable actions require reviewed Rust code.
- The [audio classifier](acoustic-commands.md) listens to the same PCM as JSR in every view. **7 Commands** previews its tentative choice about every 80 ms. After at least 200 ms of quiet, a stable choice, a strong audio match and a compatible JSR partial can request an early endpoint. JSR still gets every packet. The normal endpoint handles everything else.
- At the endpoint an exact phrase takes priority. A close transcript corroborated by both acoustic searches can answer an allowlisted local question such as a count or system statistic. Audio-only matches need **Shift+Y** within 30 seconds. A near match cannot automatically disclose filenames, query Admiralty, run an audit or speak a personal reply. A similarity score measures resemblance and cannot establish identity.
- Unknown questions still follow the existing ISR conversation path and may call the reasoning model. For a strict no-model test, use `commands match`, `commands ask` or `commands predict`. The normal TUI can still load the reasoning backend at startup.
- The audit runs from the ISR checkout using Jankurai in `~/.local/share/isr/tools`, `/opt/homebrew/bin`, `/usr/local/bin` or `/usr/bin`, in that order. Use a self-contained release such as the CI version 1.7.1. The command requests a full standard audit with a floor of 85 and a five-minute timeout. It reports the score even if the standard fails. Reports go to `target/audit/repo-score.{json,md}`. Interrupting the reply lets an already confirmed audit finish. Only one ISR audit can run at a time.

## Where examples live

The default set is `/Volumes/playground/isr/commands/personal/`. The versioned `commands.json` stores stable IDs, typed labels, action bindings, optional replies and take metadata. Each take references a verified `clips/<sha256>.wav` file, a practice session ID and a UTC timestamp. Audio is mono 16 kHz PCM16 from the capture path, including enabled device processing. No model weights or examples belong in Git. Treat the drive as sensitive.

Practice takes stay in memory until saved. A background worker locks edits, verifies recordings, publishes the manifest atomically and rebuilds the classifier using up to ten recent takes per label. Unchanged features are cached in memory and each recording is verified on every refresh. Older examples remain available for later training. Saving a batch retrains the command classifier. The JSR speech recognizer stays frozen. Each set supports up to 256 labels including built-ins. A missing volume prevents saves. On a failed reload ISR falls back to built-ins. Reconnect the drive and press **r**.

For a separate profile, set `ISR_COMMAND_SET` to a short name using letters, numbers, underscores or hyphens for both initialization and launch. A nondefault `--data-dir` session needs an explicit set to load personal examples. Command practice is separate from **6 Training** and its Whisper queue. In ordinary use ISR can log live ASR partials and records the matched action ID on Tape. Practice audio and its typed labels stay in the command set.

## Check routing and timing

```sh
./target/release/isr commands list
./target/release/isr commands match 'how many screens'
./target/release/isr commands ask 'count files in downloads'
./target/release/isr commands bench
./target/release/isr commands predict /path/to/held-out.wav
./target/release/isr commands evaluate
./target/release/isr commands evaluate --jsr --negatives /path/to/unrelated-wavs
./target/release/isr commands evaluate --jsr --latest-session --json
```

On an M4 Max, 40,000 warm lookups over 390 phrases and ten negative checks took 0.33 µs median and 0.46 µs p95. This measures normalization and lookup only. One TUI run returned local counts and storage in 21–23 ms and a fresh SSH screen count in 570 ms, including UI polling. These timings exclude ASR and speech synthesis.

JSR alone routed 24 of 60 canonical Mac questions from two held-out synthetic voices correctly. It missed 36 and chose zero incorrect actions. In a separate six-take TUI rehearsal, JSR heard “RUN JANUARY ODDIT”. The enrolled matcher selected “Run Jankurai audit” at 0.99 similarity on another rate of the same synthetic voice. Measure real speakers across sessions before changing the confirmation policy. See the [recognition tests](acoustic-commands.md#recognition-and-abstention) for room effects, unfamiliar voices and distractors.

## Measure progress across recording sessions

The [offline evaluation](acoustic-commands.md#evaluate-your-own-commands) has no command side effects. Record another batch on another day, ideally after moving the mic or changing the background noise. Use `--latest-session` to reserve each phrase’s newest batch for testing. A recognition gain on repetitions from a single sitting can disappear on a new day.

## Keep ASR personalization separate

The spelling entered in Commands expresses the intended phrase. A misread prompt, a clipped take and a real pronunciation error can all produce the same mismatch. For an offline JSR experiment, preserve a checksummed base bundle and keep a separate candidate on playground. Keep the audio hash, session, typed label, teacher version and proposed transcript together. Have a reviewer resolve disagreements, especially names, before using them as transcript targets. Keep evaluation sessions out of both training and teacher-based selection.

Freeze the acoustic encoder and start with a small, bounded update. Compare the candidate to the same frozen baseline on new sessions, unrelated human speech and confusable requests. Check command routes, inadvertent actions and general word error separately. Keep the existing deployment if the advantage is unclear. The live command worker never replaces JSR weights or rewrites a label from Whisper.
