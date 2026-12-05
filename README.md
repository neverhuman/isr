# ISR — Ultra-Fast Full-Duplex Voice TUI (JSR + Fast LLM + XSR + Async Teacher)

A single pure-Rust full-duplex voice assistant TUI pinning:
- **[`neverhuman/jsr`](https://github.com/neverhuman/jsr)** (`5b69bf1a`, `v5.2.0`): always-on 160 ms streaming INT8 ASR on 1 CPU core (`31.5×` RT Zen 2 / `70–88×` RT M4 Max), compute-gated SIMD phonemes (`--phonemes off` low-power default), 20 ms fine-grained hangover, and async commit-pass refinement
- **[`neverhuman/xsr`](https://github.com/neverhuman/xsr)** (`491381df`, `v1.1.0`): dual-streaming INT8 TTS (`create_stream_with_speed`, default `1.50×`, `0.50×–2.00×`, `win_samples=480` + `periodic_hann`, native 30 ms lead-silence clamp, 32-tap Polyphase Kaiser-Sinc `>95 dB` CoreAudio resampler + zero-alloc playback)
- **Ultra-Fast Local Reasoning Model**: OpenAI-compatible SSE streaming (`mlx_lm.server` on Mac or `llama-server`/`vLLM` on Linux) defaulting to **`Qwen3.5-4B-4bit`** with **`enable_thinking: false`** on the fast path, plus presets for `Qwen3.5-2B-4bit` (`2b`) and `LFM2.5-1.2B-Instruct-4bit` (`1b`), compact local memory injection, and fast route/tool interception (`escalate_deep`, `memory_save`).
- **Zero-Compute Low-Power Always-On Sleep Gate (`ultra-gate::Sentinel0`)**: Pure-integer 10 ms wake gate from `neverhuman/jsr` pauses JSR Conformer ASR completely (**0% ASR compute**) after 2.0 s of silence while maintaining a **600 ms pre-roll journal** so first syllables are never clipped on wake. Paired with an **adaptive TUI cadence** (**4 Hz** in `Dormant` sleep vs **35 Hz** active) and a live OS **CPU% / RSS MB / Sleep-duty %** power HUD.
- **JARVIS Visual Presence & Tactile Feel**: High-resolution Unicode Braille (`2×4` subpixel) animated **Arc Core orb** with critically-damped `Spring` physics (`ω=14 rad/s`), dual-channel 4-frame phosphor oscilloscope, **JARVIS Zen vs Studio** layout toggle (`z`), optional zero-asset synthesized harmonic chimes (`c`), optional **Wake-Word Guard** (`w` / `--wake-word jarvis` with 15 s conversational window), and instant fast-path local tools (`get_time`, `set_speed`, `set_voice`, `memory_save`, `escalate_deep`).
- **Natural Open-Speaker Interruptions (Pure-Rust NLMS AEC + 2-Stage Barge-In)**: Delay-aligned 256-tap **Normalized LMS Acoustic Echo Canceller** with Double-Talk Detection (`isr-audio::aec`, **20.7 dB ERLE** on simulated room echo) subtracts speaker echo before `earshot` neural VAD and JSR ASR -> ~80 ms click-free **Soft Duck** (15% gain) -> clean **Hard Interrupt** with 350 ms pre-roll preservation and exact **`spoken_prefix`** history.
- **Async Large-Model Teacher QA & Live Dataset Curation Studio**: After every completed turn (completely off the critical path), sends `{history, asr_live, asr_commit, fast_response, spoken_prefix, interruption_meta}` to a configurable large reasoning model (**Anthropic Claude**, **Google Gemini**, **OpenAI / OpenRouter**) to score, critique, write a more natural/useful ideal spoken reply, update durable memory, and log into `~/.local/share/isr/dataset/turns.jsonl`. Scroll any past turn directly inside the TUI (`↑`/`↓`), override train-worthiness (`y`/`n`), and export **`mlx_lm.lora` SFT and DPO preference JSONL** with one keypress (`x`).

---

## Quick Start (Apple Silicon Mac — 1 Command)

```bash
git clone https://github.com/neverhuman/isr && cd isr
export ANTHROPIC_API_KEY=...            # or GEMINI_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY
./ops/launch-mac.sh 4b                  # installs models, starts mlx_lm.server (Qwen3.5-4B-4bit), launches TUI!
```

Or run each step manually:

```bash
./ops/install-models.sh                 # downloads pinned JSR (v4.2.0) & XSR (v1.0.0) INT8 bundles
./ops/start-fast-llm-mac.sh 4b          # Terminal 1: Qwen3.5-4B-4bit (or 2b / 1b)
cargo run --release -p isr-cli -- tui   # Terminal 2: full-duplex TUI (add --zen for full-focus JARVIS mode)
```

### Interactive TUI Controls
- **Speak naturally**: Sentinel-0 wakes JSR instantaneously from `Dormant` sleep (replaying 600 ms pre-roll); live partials appear in real time and XSR begins speaking in ~8–25 ms.
- **Interrupt anytime**: Speak over the assistant for automatic NLMS-AEC 2-stage barge-in, or press **`Space` / `Esc`** to cut immediately.
- **`z`**: Toggle **JARVIS Zen** mode (hero Arc Core + clean subtitles) vs **Studio** mode (dual Braille oscilloscopes + AEC + Teacher Curation Studio).
- **`s`**: Toggle Low-Power **Sleep Gate** (`AUTO-SLEEP` Sentinel-0 vs `ALWAYS-HOT`).
- **`w`**: Toggle **Wake-Word Guard** (`Direct` vs `Wake: "Jarvis"` with 15 s active conversation window).
- **`c`**: Toggle subtle synthesized JARVIS tactile chimes (`ON` / `OFF`).
- **`[` / `]`**, **`Ctrl+[` / `Ctrl+]`**, **`Alt+Left` / `Alt+Right`**, **`F9` / `F10`**: Adjust XSR speaking speed live in `0.05×` steps (`0.50×` – `2.00×`, default **`1.50×`**; works even while typing). Press **`Ctrl+0`** (or **`0`**) to reset to `1.50×`. Pass `--speed 1.50` or set `$ISR_SPEED` / `$XSR_SPEED`.
- **`i`**: Type a prompt directly (works even in headless SSH sessions with `--no-audio`).
- **`m`**: Mute / unmute microphone.
- **`e`**: Cycle barge-in mode (`AUTO-AEC` -> `HEADPHONES` -> `STRICT-AEC` -> `PUSH-TO-TALK`).
- **`Tab` / `Shift+Tab`**: Cycle XSR speaker voice (`0..2337`).
- **`↑` / `↓`** (or **`k` / `j`**): Scroll historical turns in the Teacher Studio inspector (`End`/`g` snaps back to Live).
- **`y` / `n`**: Human-in-the-loop override — accept (`✓ TRAIN`) or reject (`✗ SKIP`) the selected turn for fine-tuning (persisted to `turns.jsonl`).
- **`x`**: Export `mlx_lm.lora` SFT + DPO datasets immediately from inside the TUI.
- **`F2`**: Cycle color themes (`Obsidian`, `Ember`, `Phosphor`, `Nord`).
- **`Ctrl+N`**: Start a fresh conversation session (keeps memory & dataset).
- **`Ctrl+Q`**: Quit.

---

## Diagnostics, Benchmarks & Nightly Fast-Model Fine-Tuning

```bash
# Verify compiled JSR/XSR git pins & model bundles
cargo run --release -p isr-cli -- verify-pins

# Check models, audio devices, fast LLM TTFT, and Teacher configuration
cargo run --release -p isr-cli -- doctor

# End-to-end WAV -> JSR INT8 -> Fast LLM -> XSR INT8 -> WAV + Teacher benchmark
cargo run --release -p isr-cli -- bench --wav sample.wav --fast-backend mock --teacher-provider mock --out-wav out.wav

# Deterministic open-speaker NLMS AEC + 2-stage barge-in interruption benchmark
cargo run --release -p isr-cli -- bench-interrupt --wav sample.wav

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
