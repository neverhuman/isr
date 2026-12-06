# ISR — Heard · Known · Said (Full-Duplex Rust + TypeScript Voice Runtime, MCP Hub & Forge)

[![CI](https://github.com/neverhuman/isr/actions/workflows/ci.yml/badge.svg)](https://github.com/neverhuman/isr/actions/workflows/ci.yml)

> Agent entrypoint & engineering rules: [`AGENTS.md`](AGENTS.md) · Architecture: [`docs/architecture.md`](docs/architecture.md) · Testing & CI: [`docs/testing.md`](docs/testing.md) · Release process: [`docs/release.md`](docs/release.md)

A full-duplex **Rust + TypeScript** voice conversation runtime, bidirectional **MCP `2026-07-28` hub**, 6-lane hash-chained **Tape ledger**, **Critic v2**, and **Forge** fine-tuning stack pinning [`neverhuman/jsr`](https://github.com/neverhuman/jsr) (`v5.2.0`) and [`neverhuman/xsr`](https://github.com/neverhuman/xsr) (`v1.1.0`), verified against the [Jankurai Repository Quality Gate](https://github.com/neverhuman/jankurai-action) (`bash ops/ci/quality-gates.sh`).

## Architecture Highlights

- **Pinned Pure-Rust Speech Spine:** In-process **JSR `v5.2.0`** streaming INT8 ASR + Sentinel-0 sleep gate (`600 ms` pre-roll, zero-drop capture drain) and **XSR `v1.1.0`** multi-segment dual-streaming INT8 TTS (`0.50×–2.00×`, default `1.50×`) with pure-Rust 256-tap NLMS AEC and 2-stage barge-in.
- **Full-Duplex Floor (`isr-floor`):** F1 dynamic end-of-turn hangover (`160–900 ms`), F3 `300 ms` merge window (no false interrupts during thinking), F4 continuous overlap classification (natural *"mm-hm"* / *"okay"* backchannels keep speaking without killing the answer!), and Initiative Gate (`Info | Warn | Page`).
- **The Tape (`isr-tape`, `isr.tape/v1`):** Single-writer (`WriterLease`), SHA-256 hash-chained, 6-lane causal log (`heard | known | thought | did | said | meta`) + content-addressed blob store + rebuildable SQLite WAL index (`index.sqlite`) + Private Mode (`p`) & retroactive `isr tape redact` tombstoning.
- **Bidirectional MCP `2026-07-28` (`isr-mcp` & `isrd`):**
  - **Outward MCP Server:** `isrd` (or embedded in `isr tui`) serves Streamable HTTP on `127.0.0.1:18910` (`/mcp`, `/health`, live SSE `/events`) and `--stdio` (Claude Code plugin in [`plugin/`](plugin/)).
  - **Inward MCP Client Hub:** Persistent supervised stdio connections with scrubbed environments, catalog SHA-256 pinning, Policy Gate + taint escalation, and **5 built-in TypeScript MCP servers** (`@isr/mcp-macos-context`, `@isr/mcp-dev-workspace`, `@isr/mcp-fleet-monitor`, `@isr/mcp-calendar-reminders`, `@isr/mcp-web-research`).
- **ISR Curation & Forensic Studio (`packages/isr-studio`):** Real-time SSE web cockpit (`http://127.0.0.1:18911`) displaying all 6 Tape lanes (`Heard`/`Known`/`Thought`/`Did`/`Said` with strikethrough `unspoken_text`), live World State, 1-keystroke blind A/B calibration (`A`/`B`/`T`/`N`), and an interactive Live Test Console.
- **Critic v2 & The Forge (`isr-critic`, `isr-forge`):** 10 free deterministic signals + Critic-Clean Rate (`CCR`), reversible local PII redaction (local-by-default privacy — cloud requires explicit `allow_cloud = true`), immutable `H(conversation_id) mod 100` sealed splits (`TRAIN 0–84 / DEV 85–94 / CONFIRM 95–99`), registered gates `G1–G7`, and atomic adapter promotion/rollback.

---

## Quick Start (Live Voice + Studio Testing)

```bash
# 1. Verify environment, models, Tape, and built TypeScript MCP servers
cargo run -p isr-cli -- doctor

# 2. Terminal 1 — Start fast local LLM + full-duplex voice TUI (auto-writes 6-lane Tape + serves MCP on :18910)
./ops/launch-mac.sh 4b

# 3. Terminal 2 — Open ISR Curation & Forensic Studio at http://127.0.0.1:18911
./ops/launch-studio.sh
```

### Interactive TUI Controls
- **Speak naturally**: Sentinel-0 wakes JSR with 600 ms pre-roll; F1 dynamically tunes endpoint hangover; F4 tolerates *"mm-hm"* backchannels during replies.
- **`Space` / `Esc`**: Immediate hard interrupt (logs exact `spoken_text` vs `unspoken_text` to The Tape).
- **`p`**: Toggle **Private Mode** (`consent{scope:"private"}` — excluded from critics & Forge exports).
- **`z` / `s` / `w` / `c` / `a` / `m` / `e`**: Zen layout / Sleep Gate / Wake-Word / Chimes / `SAFE ↔ ABLIT` / Mute / Barge-in mode.
- **`[` / `]` / `0`**: Adjust XSR speaking speed (`0.50×–2.00×`, `0` resets to `1.50×`).
- **`i`**: Type a prompt directly (works headless with `--no-audio`).
- **`↑`/`↓` + `y`/`n` + `x`**: Inspect turns, label `TRAIN` / `SKIP` onto The Tape, and export SFT/DPO datasets.

---

## Operator CLI, Critic v2, Forge & Local-Parity CI

```bash
# Full Jankurai local-parity CI gate (hygiene, lockfile trust, Rust fmt/clippy/tests/pins/smoke, TS strict build/lint/tests, schema drift)
bash scripts/ci-local.sh gates

# Inspect & verify The Tape
cargo run -p isr-cli -- tape verify
cargo run -p isr-cli -- tape migrate-v1
cargo run -p isr-cli -- tape redact --turn <TURN_ID>

# Probe built-in + live TypeScript MCP servers
cargo run -p isr-cli -- tool list
cargo run -p isr-cli -- tool probe

# Run Critic v2 signals + Critic-Clean Rate (CCR) report
cargo run -p isr-cli -- critic run

# Build immutable sealed-split Forge snapshot & manage adapters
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
| **Pure Contracts & Config** | `crates/isr-core`, `crates/isr-config`, `contracts/schemas/` *(generated)*, `packages/isr-contracts/` *(generated)* |
| **Causal Ledger (Sole SQLite Owner)** | `crates/isr-tape` |
| **Real-Time Speech & Floor** | `crates/isr-audio`, `crates/isr-asr`, `crates/isr-tts`, `crates/isr-floor` |
| **Mind, State, Memory & Tools** | `crates/isr-mind`, `crates/isr-llm`, `crates/isr-state`, `crates/isr-memory`, `crates/isr-tools` |
| **Headless Runtime & Bidirectional MCP** | `crates/isr-runtime`, `crates/isr-mcp`, `crates/isr-daemon` (`isrd`), `crates/isr-cli` (`isr`), `plugin/` |
| **Critic v2 & Forge** | `crates/isr-critic`, `crates/isr-teacher`, `crates/isr-forge`, `python/isr_forge/` *(quarantined trainer boundary)* |
| **TypeScript SDK, Studio & 5 MCP Servers** | `packages/isr-ts-sdk`, `packages/isr-studio`, `packages/mcp-{macos-context,dev-workspace,fleet-monitor,calendar-reminders,web-research}` |
