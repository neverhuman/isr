# ISR Architecture

ISR is a local-first, full-duplex Rust + TypeScript voice conversation runtime, bidirectional MCP `2026-07-28` hub, 6-lane causal Tape ledger, Critic v2 evaluator, and Forge fine-tuning pipeline.

## Layer Map

| Layer | Path | Responsibility |
|---|---|---|
| Pure Contracts & Types | `crates/isr-core/` | Zero-I/O schemas (`isr.tape/v1`, `isr.turn/v2`, `isr.toolcard/v1`, `isr.review/v2`, `isr.example/v1`), deterministic schema codegen, diagnostic error surface |
| Layered Config | `crates/isr-config/` | `isr.toml` resolution, locality egress guard (`allow_cloud`), `@env:` / `@file:` / `@keychain:` secret refs |
| Speech Spine | `crates/isr-audio/`, `crates/isr-asr/`, `crates/isr-tts/` | CoreAudio/Linux capture, 256-tap NLMS AEC, 2-stage barge-in, JSR `v5.2.0` ASR, XSR `v1.1.0` multi-segment TTS |
| Floor & Mind | `crates/isr-floor/`, `crates/isr-state/`, `crates/isr-memory/`, `crates/isr-mind/`, `crates/isr-llm/` | F1–F4 full-duplex floor, World State digest, event-sourced memory, 8-slot prompt compiler |
| Causal Tape Ledger | `crates/isr-tape/` | Sole `rusqlite` WAL owner, hash-chained JSONL segments, content-addressed blob store, `WriterLease`, redaction |
| MCP Hub & Runtime | `crates/isr-tools/`, `crates/isr-runtime/`, `crates/isr-mcp/`, `crates/isr-daemon/` | Outward MCP HTTP/SSE (`127.0.0.1:18910`) & stdio, inward supervised TS MCP client hub |
| Learning Stack | `crates/isr-critic/`, `crates/isr-teacher/`, `crates/isr-forge/` | 10 free signals, PII redaction, blind pairwise consensus, sealed splits, G1–G7 gates, atomic adapter registry |
| TypeScript Surface | `packages/` | Generated `@isr/contracts`, `@isr/ts-sdk`, 5 turnkey stdio MCP servers, `@isr/studio` SSE cockpit |
