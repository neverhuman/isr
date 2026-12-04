# ISR — Ultra-Fast Full-Duplex Voice TUI (JSR + Fast LLM + XSR + Async Teacher)

A single pure-Rust full-duplex voice assistant TUI pinning:
- **[`neverhuman/jsr`](https://github.com/neverhuman/jsr)** (`eedd37be`): always-on 160 ms streaming INT8 ASR on 1 CPU core (`31.5×` RT) + async commit-pass refinement
- **[`neverhuman/xsr`](https://github.com/neverhuman/xsr)** (`8835980f`, `v1.0.0`): dual-streaming INT8 TTS (`XsrStream::push_text`, `7.75 ms` TTFA on Apple Silicon / `21.2 ms` on Zen 2)
- **Ultra-Fast Local Reasoning Model**: OpenAI-compatible SSE streaming (`mlx_lm.server` on Mac or `llama-server`/`vLLM` on Linux) defaulting to **`Qwen3.5-4B-4bit`** with **`enable_thinking: false`** on the fast path, plus presets for `Qwen3.5-2B-4bit` (`2b`) and `LFM2.5-1.2B-Instruct-4bit` (`1b`), compact local memory injection, and fast route/tool interception (`escalate_deep`, `memory_save`).
- **Natural 2-Stage Barge-In Interruptions**: Far-end playback reference tracking + `earshot` neural VAD -> ~60 ms click-free **Soft Duck** (15% gain) -> ~140 ms **Hard Interrupt** (or instant recovery on brief noise/cough), preserving a 350 ms pre-roll PCM buffer so zero interrupting words are lost and recording the exact **`spoken_prefix`** heard before interruption.
- **Async Large-Model Teacher QA & Training Dataset Pipeline**: After every completed turn (completely off the critical path), sends `{history, asr_live, asr_commit, fast_response, spoken_prefix, interruption_meta}` to a configurable large reasoning model (**Anthropic Claude**, **Google Gemini**, **OpenAI / OpenRouter**) to score, critique, write a more natural/useful ideal spoken reply, update durable memory, and log into `~/.local/share/isr/dataset/turns.jsonl` for one-command export to **`mlx_lm.lora` SFT and DPO preference JSONL**.

---

## Quick Start (Apple Silicon Mac — 3 Steps)

```bash
# 1. Install pinned JSR (v4.2.0) & XSR (v1.0.0) INT8 bundles
./ops/install-models.sh

# 2. Start the fast local reasoning model (Terminal 1)
./ops/start-fast-llm-mac.sh 4b          # or 2b / 1b

# 3. Launch the single full-duplex voice TUI (Terminal 2)
export ANTHROPIC_API_KEY=...            # or GEMINI_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY
cargo run --release -p isr-cli -- tui
```

### Interactive TUI Controls
- **Speak naturally**: Live ASR partials appear in real time; pause (~320 ms) to hear the response stream back via XSR.
- **Interrupt anytime**: Speak over the assistant for automatic 2-stage barge-in, or press **`Space` / `Esc`** to cut immediately.
- **`i`**: Type a prompt directly (works even in headless SSH sessions with `--no-audio`).
- **`m`**: Mute / unmute microphone.
- **`e`**: Cycle barge-in mode (`AUTO-AEC` -> `HEADPHONES` -> `STRICT-AEC` -> `PUSH-TO-TALK`).
- **`Tab` / `Shift+Tab`**: Cycle XSR speaker voice (`0..2337`).
- **`t`**: Toggle the right-hand Audio & Async Teacher QA Inspector pane.
- **`F2`**: Cycle color themes (`Obsidian`, `Ember`, `Phosphor`, `Nord`).
- **`Ctrl+Q`**: Quit.

---

## Diagnostics, Benchmarks & Nightly Fast-Model Fine-Tuning

```bash
# Verify compiled JSR/XSR git pins & model bundles
cargo run --release -p isr-cli -- verify-pins

# Check models, audio devices, fast LLM TTFT, and Teacher configuration
cargo run --release -p isr-cli -- doctor

# Run an end-to-end WAV -> JSR -> Fast LLM -> XSR -> WAV + Teacher benchmark
cargo run --release -p isr-cli -- bench --wav sample.wav --fast-backend mock --teacher-provider mock --out-wav out.wav

# Export Teacher-curated turns into mlx_lm.lora SFT + DPO JSONL
cargo run --release -p isr-cli -- export-dataset --out ./exports

# Train a nightly LoRA adapter on Mac and serve it back to ISR
./ops/train-mlx-lora.sh 4b
```

---

## Workspace Layout

| Crate | Purpose |
|---|---|
| `crates/isr-core` | Unified config, model auto-discovery, pin manifest, state machine, `isr.turn/v1` dataset schema |
| `crates/isr-audio` | CoreAudio (`cpal`+`rtrb`) / Linux pipe mic capture, Catmull-Rom cubic playback with smooth gain ducking & `RefEnergyRing`, 2-stage `earshot` VAD barge-in |
| `crates/isr-asr` | Pinned `ultra-engine` (`neverhuman/jsr`) streaming INT8 ASR + non-blocking async commit-pass refiner + echo-overlap filter |
| `crates/isr-tts` | Pinned `xsr-engine` (`neverhuman/xsr`) dual-streaming INT8 TTS worker with atomic cancellation + spoken-prefix alignment tracker |
| `crates/isr-llm` | Ultra-fast OpenAI-compatible SSE streaming client (`enable_thinking: false`), streaming `<think>` / `[[ROUTE:...]]` sanitizer, local persistent `MemoryStore` |
| `crates/isr-teacher` | Async non-blocking OpenAI-compat / Anthropic / Gemini / Mock Teacher QA worker, append-only `turns.jsonl`, `mlx_lm.lora` SFT + DPO exporter |
| `crates/isr-cli` | Single interactive `ratatui` TUI (`isr tui`), full-duplex orchestrator, `doctor`, `bench`, `export-dataset`, `verify-pins` |
