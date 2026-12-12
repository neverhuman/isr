# ISR Architecture (v1.0.2 — J.A.R.V.I.S. Main Hub)

ISR is a local-first, full-duplex Rust + TypeScript voice conversation runtime, bidirectional MCP `2026-07-28` hub, 6-lane causal Tape ledger, live OKLCH constraint-solved product UI engine, Critic v2 evaluator, and Forge fine-tuning pipeline.

## Layer Map

| Layer | Path | Responsibility |
|---|---|---|
| Pure Contracts & Theme | `crates/isr-core/`, `crates/isr-theme/` | Zero-I/O schemas (`isr.tape/v1`, `isr.turn/v2`, `isr.toolcard/v1`, `isr.review/v2`, `isr.example/v1`), deterministic schema codegen, perceptual OKLCH Light/Dark WCAG 2.2 AA/AAA contrast solver & CVD safety |
| Layered Config | `crates/isr-config/` | `isr.toml` resolution, locality egress guard (`allow_cloud`), `@env:` / `@file:` / `@keychain:` secret refs |
| Speech Spine | `crates/isr-audio/`, `crates/isr-asr/`, `crates/isr-tts/` | CoreAudio/Linux capture, 256-tap NLMS AEC, 2-stage barge-in, JSR `v6.2.0` ASR, XSR `main@f2357ba0` (`v6.2.0` `W1440`-ready engine + `v6.1.0` "Kestrel" 48 kHz bundle) dual-streaming TTS |
| Floor, State & Mind | `crates/isr-floor/`, `crates/isr-state/`, `crates/isr-memory/`, `crates/isr-mind/`, `crates/isr-llm/` | F1–F4 full-duplex floor, World State v2 (inverted-index O(k) digest, 128-deep Undo Ring, zero-poll `WatchEngine`), event-sourced memory, KV-cache-stable 8-slot `PromptCompiler` |
| Causal Tape Ledger | `crates/isr-tape/` | Sole `rusqlite` WAL owner, hash-chained JSONL segments, periodic `StateSnapshot` checkpoints, content-addressed blob store, zero-leak Private Mode, atomic JSONL redaction, `WriterLease` |
| ActionGateway & MCP Hub | `crates/isr-tools/`, `crates/isr-runtime/`, `crates/isr-mcp/`, `crates/isr-daemon/` | Tier-0 `< 100 us` Reflex Engine, Typed Settings Registry, ~42 built-in tools, Policy Gate (`safety_read_only`, taint, 2nd-channel approvals), Live Voice Bridge, hardened loopback MCP HTTP/SSE (`127.0.0.1:18910`) & async TS MCP client hub |
| Learning Stack | `crates/isr-critic/`, `crates/isr-teacher/`, `crates/isr-forge/` | `rubrics/default.toml` loader, 10 free signals, `LoopOutcome` rewards, PII redaction, blind pairwise consensus, hydrated `mlx_lm.lora` chat SFT & DPO snapshots, sealed splits, G1–G7 gates, atomic adapter registry |
| TypeScript Surface | `packages/` | Generated `@isr/contracts`, `@isr/ts-sdk`, 5 hardened stdio MCP servers (`mcp-{dev-workspace,macos-context,calendar-reminders,fleet-monitor,web-research}`), OKLCH-synced `@isr/studio` v2 cockpit |
