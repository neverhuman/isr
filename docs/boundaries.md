# Architectural Boundaries

Enforced by `agent/boundaries.toml` and `ops/ci/hygiene.sh`:

1. **Core Purity:** `crates/isr-core` has zero filesystem, environment, network, wall-clock, or RNG I/O.
2. **Database Encapsulation:** SQLite (`rusqlite`) lives exclusively inside `crates/isr-tape`.
3. **Generated Zones:** `contracts/schemas/` and `packages/isr-contracts/src/generated/` are generated from `crates/isr-core` via `cargo run -p isr-cli -- schema-export` and verified by `bash ops/ci/schema-drift.sh`.
4. **Local-First Privacy & Egress:** Audio never leaves the machine; cloud providers require explicit `allow_cloud = true` plus reversible local PII redaction.
5. **Runtime Stack:** Live voice runtime paths are 100% Rust + TypeScript. Offline ML trainers are quarantined under `python/isr_forge/EXCEPTION.md`.
