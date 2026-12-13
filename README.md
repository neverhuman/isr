# ISR v2.1.0-rc.1 — J.A.R.V.I.S. Main Hub (Full-Duplex Rust + TypeScript Voice Runtime, MCP Hub & Forge)

[![CI](https://github.com/neverhuman/isr/actions/workflows/ci.yml/badge.svg)](https://github.com/neverhuman/isr/actions/workflows/ci.yml)

> Agent entrypoint & engineering rules: [`AGENTS.md`](AGENTS.md) · Architecture: [`docs/architecture.md`](docs/architecture.md) · Testing & CI: [`docs/testing.md`](docs/testing.md) · Release process: [`docs/release.md`](docs/release.md) · Roadmap (`v1.1+`): [`docs/roadmap.md`](docs/roadmap.md)

A local-first, full-duplex **Rust + TypeScript** voice hub, live **OKLCH constraint-solved product UI engine**, bidirectional **MCP `2026-07-28` hub**, 6-lane hash-chained **Tape ledger**, **Critic v2**, and **Forge** fine-tuning stack pinning [`neverhuman/jsr`](https://github.com/neverhuman/jsr) (`v6.2.0`) and [`neverhuman/xsr`](https://github.com/neverhuman/xsr) (`main@f2357ba0`, `v6.2.0` `W1440`-ready engine + `v6.1.0` "Kestrel" 48 kHz bundle), verified against the [Jankurai Repository Quality Gate](https://github.com/neverhuman/jankurai-action) (`bash ops/ci/quality-gates.sh`).

## Session memory and two-model answers

Ask “What are we working on?”, “What did we decide?”, “What's still open?” or “Previous session summary”. ISR answers supported questions from recent local turns. Trusted local agents can read a cited handoff through a separate opt-in endpoint. The normal 4B launcher works without a second model.

For hard questions, the candidate supports a separate 35B MLX service, a single interruptible acknowledgment and streamed answers. Use “Think carefully” followed by a question to request it, or “Quick answer” to stay on 4B. Read the [engineering study, measurements and setup guide](docs/session-memory-and-reasoning.md) before enabling a local worker or SSH forward. This is a release candidate pending the [release gates](docs/release.md).

## Engineering hub

Read the [hub operator guide](docs/hub.md) to inspect authenticated feeds, review a plugin catalog, try project recall and run the offline speech study.

## What's New in v2.0.0
- **Engineering Hub & Grounded Instant Plane (`isr.feed/v1`, `isr.instant/v1`):** Authenticated Admiralty/Jeryu/Jankurai feeds with atomic replay, full slot-grammar instant commands (`5,000`-row trie `p99 <= 50 us`), scoped arbitration, confusability lint, S2 phonetic rescue, fixed-reply clip cache, and persistent owner answer review (`isr answer list|review|approve|demote`).
- **Living Personality & Mission Docs + Unified `isr.surface/v1` Protocol:** Immutable Charter-enforced editing (50 adversarial tests), `<= 80`-token mission card, persistent `0600` private drafts, single-step rollback, and identical panel/action parity across TUI (`crates/isr-cli/src/tui/panels/`) and Web Studio (`/ui/events` SSE + `fixtures/surface/*.json`).
- **Temporal FTS5 Memory, Idle Dream Engine & Critic v3:** Rebuildable `isr-tape` SQLite indexes (`ev_time`, `leaf_history` with removals, `text_fts` FTS5 with redaction cascade, L2 `heard_fact`, verified L3/L4 `memory_card`), `isr memory reindex`, deterministic temporal query planner, idle/mains/thermal-gated `crates/isr-dream` (`<= 300 ms` wake yield), and Critic v3 Lexicographic Reward v2 + `G1`–`G11` gates.
- **Deterministic Full-Duplex Policy & `isr bench-duplex` (`isr.interrupt/v2`, `isr.duplex_bench/v1`):** Reversible `-6 dB` lean -> yield -> resume, `D4` other-voice lean-only enforcement, bounded 32-keyword spotter, and offline replay suite (`p99 <= 100 us/hop`, zero self-stops, zero echo-only writes). Physical acoustic rig (N5) and consented speech experiments (N6) remain strictly opt-in.

## What's New in v1.0.2
- **JSR `v6.2.0` & XSR `v6.2.0`-Ready (`main@f2357ba0`) + `v6.1.0` "Kestrel" Pins:** Upgraded pinned `neverhuman/jsr` crates and signed installer (`install.sh --version v6.2.0`) to `v6.2.0` (`00b38c75`), upgraded `neverhuman/xsr` crates to `main@f2357ba0` (full Pure-Rust support for `v6.1.0` Kestrel and `v6.2.0` `KESTREL_W480/W720/W960/W1440`) paired with the published `v6.1.0` 48 kHz bundle (`xsr-v6.1.0-jenny-48k.tar.gz`), and added SHA-256 verification and `--force` upgrade support for both bundles in `ops/install-models.sh`.
- **Live Active JSR & XSR Version Readouts in TUI:** Runtime active-bundle detection now surfaces the actual loaded JSR and XSR versions (including `W1440` sub-hop vocoder geometry when a `v6.2.0` bundle is active) across the Header HUD, Zen Presence panel, and Studio `5:Hub` tab.
- **Zero-Audio Automated TUI Action & Hook CI Proof (`tui::action_tests`):** Extracted production `dispatch_key_event` from the TUI event loop and wired deterministic, headless CI proofs covering every hotkey, Command Palette modal, Input mode + Tier-0 reflexes + Mock LLM turn, Universal Undo/Redo, Second-Channel Policy Gate approvals (`Shift+A`/`Shift+D`), Turn Curation/Export, and all 10 `LiveVoiceCommand` hub bus hooks into `ops/ci/rust-check.sh` and GitHub Actions.

## What's New in v1.0.1
- **XSR v6-Capable Engine & 48 kHz `v5.0.0` Model Pin:** Upgraded pinned `neverhuman/xsr` crates to `main@ddc56b92` (supports both `xsr.bundle/v5` and `xsr.bundle/v6`) with the published `v5.0.0` lossless 48 kHz studio bundle (`xsr-v5.0.0-jenny-48k.tar.gz`), updated `ops/install-models.sh` (`--force` upgrade support), and added `~/xsr/models` dev auto-discovery.
- **Explicit JSR & XSR Version Readouts in TUI:** Surfacing compiled pin versions (`JSR v5.2.0`, `XSR v5.0.0`) plus loaded XSR bundle schema and sample rate (`48kHz`) directly in the Header HUD, Zen Presence panel, and Studio `5:Hub` tab, enforced against `pins.toml` by `verify-pins`.

## What's New in v1.0.0 ("J.A.R.V.I.S. Main Hub")

- **Perceptual OKLCH Light & Dark Theme Solver (`isr-theme`):** 8 curated presets (`obsidian`, `paper`, `ember`, `solar`, `phosphor`, `nord`, `slate-light`, `oled`), auto terminal polarity (`COLORFGBG`/`NO_COLOR`), instant voice/TUI/Studio tweaks (*"light mode"*, *"make it warmer"*, *"I can't read the grey text"*, *"colorblind mode"*), hard WCAG 2.2 AA/AAA contrast floors, and 3 non-hijackable safety indicators (`ind_mic_live`, `ind_private`, `ind_recording >= 7:1`) synced live across TUI and `@isr/studio`.
- **World State v2 + 128-Deep Universal Undo + Zero-Poll Watches (`isr-state`):** Candidate-driven O(k) inverted-index digest compiler (`compile_digest_v2`), transactional `commit_tx` with instant `undo that` / `redo`, and synchronous Rust predicate watches (`watch.add`).
- **Tier-0 `< 100 us` Reflex Engine & ~42 Real Built-In Actions (`isr-tools` + `isr-runtime`):** Instant deterministic execution for floor control, live theming, universal undo, typed settings, timers, focus mode, deterministic calculator, memory, macros, briefings, zero-leak Private Mode, and Hands-Off Read-Only safety lock (`safety.read_only`)—zero LLM round-trip for reflexes, zero stubs.
- **Hardened Bidirectional MCP `2026-07-28` Hub (`isr-mcp` + 5 TypeScript MCP Servers):** Loopback `Origin`/`Host` enforcement (anti-DNS-rebinding, no wildcard CORS), optional Bearer auth (`ISR_MCP_TOKEN`), async bounded-timeout MCP calls, plus upgraded `@isr/mcp-dev-workspace` (`repo_pulse`, `code_search`, `git_log_recent`, `run_allowlisted_check`), `@isr/mcp-macos-context`, durable `@isr/mcp-calendar-reminders`, real-telemetry `@isr/mcp-fleet-monitor`, and DNS-resolved IPv4+IPv6 SSRF-hardened `@isr/mcp-web-research`.
- **JARVIS TUI v2 & OKLCH-Synced Studio v2:** Command Palette (`Ctrl+P` / `/`), 7-tab Studio Inspector (`1:Core`, `2:Actions`, `3:State`, `4:Tape`, `5:Hub`, `6:Training`, `7:Commands`), Second-Channel Approval Modal (`Shift+A` / `Shift+D`), protected `PRIVATE` / `READ-ONLY` HUD badges, and `@isr/studio` v2 with live OKLCH Theme Lab, real Blind A/B Candidate Arena, Approval Inbox, and Memory Promotion controls.
- **Closed-Loop Causal Learning (`isr-tape`, `isr-critic`, `isr-forge`):** Zero-leak Private Mode, atomic JSONL redaction, periodic `StateSnapshot` checkpoints, `rubrics/default.toml` Critic v2 `LoopOutcome` rewards, and hydrated `mlx_lm.lora` chat SFT (`sft_train.jsonl`, `sft_valid.jsonl` with tool `Call` steps) + real `(chosen, rejected)` DPO preference pairs (`dpo_preferences.jsonl`).

---

## Quick Start (Live Voice + Studio + CLI)

```bash
# 1. Verify environment, models, Tape, and built TypeScript MCP servers
cargo run -p isr-cli -- doctor

# 2. Try instant Tier-0 Reflex & OKLCH Theme commands directly from CLI
cargo run -p isr-cli -- theme list
cargo run -p isr-cli -- do "switch to light mode"
cargo run -p isr-cli -- do "make it warmer"
cargo run -p isr-cli -- do "undo that"
cargo run -p isr-cli -- do "what is 17 * 24"

# 3. Terminal 1 — Start fast local LLM + full-duplex voice TUI (auto-writes 6-lane Tape + serves MCP on :18910)
./ops/launch-mac.sh 4b

# 4. Terminal 2 — Open ISR Studio v2 (OKLCH Light/Dark synced) at http://127.0.0.1:18911
./ops/launch-studio.sh
```

### Second-speaker detection on Mac

For XSR Jenny on open speakers, try the opt-in [Apple voice processing path](docs/second-speaker.md).

```bash
./ops/launch-mac.sh 4b --apple-voice-processing --barge-in strict
```

Strict mode requires agreement between Silero and the Jenny classifier. Choose
`--barge-in auto` to favor hearing more interruptions. The default remains manual
push-to-interrupt. Run `isr bench-voice --live` for a short audible check with
local measurements only.

### Review voice turns with local Whisper

Start ISR with `--retain-training-audio` to save the ASR input for each accepted voice turn. Press **6** to follow the [Training view](docs/training.md), inspect the color waveform and compare what JSR heard with Jenny’s response. Audio retention is opt-in.

For a second English transcript, run the [installer](ops/install-training-asr.sh) once from the checkout. It builds [whisper.cpp](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6) and verifies the full [Whisper large-v3 weights](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3.bin) (3.1 GB).

```bash
bash ops/install-training-asr.sh
```

Press **6**, then **r** to start or retry the local batch. The equivalent command is `isr training-asr`, with `--turn ID` for one record. The TUI refreshes as results arrive. Transcription runs locally and preserves the original model input. See [storage and privacy](docs/training.md#run-local-transcription) and the [25-clip accuracy check](docs/whisper-wer.md) before using scores for review.

### Instant commands

Ask “How many files are in Downloads?” or “How much storage is free?” by voice or with **i**. [Commands](docs/commands.md) includes 30 local actions, nine read-only Admiralty questions and a keyboard-confirmed repository audit. Try `isr commands list` or `isr commands ask "largest files in downloads"` without starting a model.

To teach ISR a pronunciation, connect playground, run `isr commands init` once and press **7** in the TUI. Select the phrase and press **t**. The practice set is independent of conversation training.

### Interactive TUI v2 Controls
- **Speak naturally**: Tier-0 Reflex handles instant commands in `< 1 ms`; Sentinel-0 wakes JSR with 600 ms pre-roll; F1 dynamically tunes endpoint hangover; F4 tolerates *"mm-hm"* backchannels.
- **`/` or `Ctrl+P`**: Open the fuzzy **Command Palette** (Light/Dark/Auto, all 8 presets, Undo/Redo, Focus, Brief Me, Private/Read-Only lock).
- **`u` / `U`**: Universal **Undo / Redo** across themes, settings, and state transactions.
- **`l` / `F2`**: Instant **Light ↔ Dark** toggle / cycle all **8 OKLCH presets**.
- **`1`–`7`** switch between Core, Actions, State, Tape, Hub, [Training](docs/training.md) and [Commands](docs/commands.md). Press **r** in Training to transcribe pending retained clips.
- [Mac response timings](docs/mac-response-latency.md) cover speech end, model latency, Jenny’s first audio and explicit thinking.
- **`Shift+A` / `Shift+D`**: Approve or Deny pending Second-Channel Policy Gate action cards.
- **`Space` / `Esc`**: Immediate hard interrupt (logs exact `spoken_text` vs `unspoken_text` to The Tape).
- **`p`**: Toggle **Zero-Leak Private Mode** (`consent{scope:"private"}` — strips payloads & blocks blob writes).
- **`z` / `s` / `w` / `c` / `a` / `m` / `e`**: Zen layout / Sleep Gate / Wake-Word / Chimes / `SAFE ↔ ABLIT` / Mute / Barge-in mode.
- **`[` / `]` / `0`**: Adjust XSR speaking speed (`0.50×–2.00×`, `0` resets to `1.50×`).
- **`i`**: Type a prompt directly (works headless with `--no-audio`).
- **`↑`/`↓` + `y`/`n` + `x`**: Inspect turns, label `TRAIN` / `SKIP` onto The Tape, and export SFT/DPO datasets.

---

## Operator CLI, Critic v2, Forge & Local-Parity CI

```bash
# Full Jankurai local-parity CI gate (hygiene, lockfile trust, Rust fmt/clippy/tests/pins/smoke, TS strict build/lint/tests, schema drift)
bash ops/ci/quality-gates.sh
bash ops/ci/security.sh

# Inspect & verify The Tape
cargo run -p isr-cli -- tape verify
cargo run -p isr-cli -- tape migrate-v1
cargo run -p isr-cli -- tape redact --turn <TURN_ID>

# Manage tools, themes, memory, answers & personas
cargo run -p isr-cli -- tool list
cargo run -p isr-cli -- tool probe
cargo run -p isr-cli -- theme explain
cargo run -p isr-cli -- memory list
cargo run -p isr-cli -- memory reindex
cargo run -p isr-cli -- answer list
cargo run -p isr-cli -- persona list
cargo run -p isr-cli -- bench-duplex

# Run Critic v2 signals, LoopOutcome rewards & Critic-Clean Rate (CCR) report
cargo run -p isr-cli -- critic run

# Build immutable sealed-split hydrated Forge snapshot (SFT + DPO) & manage adapters
cargo run -p isr-cli -- forge snapshot --id snap-001
cargo run -p isr-cli -- adapter status
cargo run -p isr-cli -- adapter rollback

# Export & drift-check JSON Schemas + TypeScript contracts
cargo run -p isr-cli -- schema-export --check
```

---

## Workspace Layout

| Layer | Crates / Packages |
|---|---|
| **Pure Contracts, Theme & Config** | `crates/isr-core`, `crates/isr-theme`, `crates/isr-config`, `contracts/schemas/` *(generated)*, `packages/isr-contracts/` *(generated)* |
| **Causal Ledger (Sole SQLite Owner)** | `crates/isr-tape` |
| **Real-Time Speech & Floor** | `crates/isr-audio`, `crates/isr-asr`, `crates/isr-tts`, `crates/isr-floor` |
| **Mind, State, Memory & Tools** | `crates/isr-mind`, `crates/isr-llm`, `crates/isr-state`, `crates/isr-memory`, `crates/isr-tools` |
| **Headless Runtime & Bidirectional MCP** | `crates/isr-runtime`, `crates/isr-mcp`, `crates/isr-daemon` (`isrd`), `crates/isr-cli` (`isr`), `plugin/` |
| **Critic v3, Dream & Forge** | `crates/isr-critic`, `crates/isr-dream`, `crates/isr-teacher`, `crates/isr-forge`, `python/isr_forge/` *(quarantined trainer boundary)* |
| **TypeScript SDK, Studio & 5 MCP Servers** | `packages/isr-ts-sdk`, `packages/isr-studio`, `packages/mcp-{macos-context,dev-workspace,fleet-monitor,calendar-reminders,web-research}` |
