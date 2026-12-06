# ISR Agent Instructions

This is the canonical checkout for `neverhuman/isr` — the full-duplex Rust + TypeScript voice
conversation runtime, MCP hub, causal Tape ledger, Critic v2, and Forge fine-tuning stack.

## Engineering & Jankurai Rules

- **Required local proof:** Run `bash ops/ci/quality-gates.sh` (or `bash scripts/ci-local.sh gates`)
  and `bash ops/ci/security.sh` before handing off or promoting PRs; check tools with `bash scripts/ci-doctor.sh`.
- **Docs routing:** See `docs/architecture.md`, `docs/boundaries.md`, `docs/testing.md`, and `docs/release.md`.
- **No generated-zone hand edits:** Files listed in `agent/generated-zones.toml` (`contracts/`,
  `packages/isr-contracts/src/generated/`) are generated from `isr-core` schemas. Re-run the
  generator and keep the schema-drift check green.
- **Strict boundaries (`agent/boundaries.toml`):**
  - `crates/isr-core` stays pure (zero filesystem, env, network, wall-clock, or RNG I/O).
  - SQLite (`rusqlite`) lives exclusively inside `crates/isr-tape` (never query DB from CLI/MCP/TUI).
  - Live runtime paths are 100% Rust + TypeScript. Offline ML trainers are quarantined inside
    `python/isr_forge/` under its dated `EXCEPTION.md`.
- **Security & privacy:** Audio never leaves the machine. Cloud model providers require explicit
  `allow_cloud = true` and local PII redaction. Secrets use `@keychain:` / `@env:` / `@file:` refs,
  never URLs or committed literals.
- **Zero dead markers:** Do not commit placeholder stubs or unresolved marker comments.
- **Ownership & test routing:** Keep `agent/ownership.json` and `agent/test-map.json` updated
  whenever new crates, packages, or top-level directories are added.
