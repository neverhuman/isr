# Contracts Agent Guidance

- **Owns:** Generated JSON Schemas in `contracts/schemas/*.schema.json`.
- **Forbidden:** Never hand-edit generated files here. Source of truth is `crates/isr-core/src/contracts.rs`.
- **Regenerate:** `cargo run -p isr-cli -- schema-export`
- **Proof lane:** `bash ops/ci/schema-drift.sh`
