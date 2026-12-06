# Changelog

All notable changes to ISR are documented in this file.

## [0.2.0] - 2026-12-06

### Added
- 12 new pure-Rust crates: `isr-config`, `isr-tape`, `isr-floor`, `isr-state`, `isr-memory`, `isr-tools`, `isr-mind`, `isr-runtime`, `isr-mcp`, `isr-daemon`, `isr-critic`, and `isr-forge`.
- 6-lane SHA-256 hash-chained causal Tape (`heard | known | thought | did | said | meta`) with sole SQLite WAL ownership in `isr-tape`, Private Mode (`p`), and retroactive redaction.
- Bidirectional MCP `2026-07-28` hub (`isrd` HTTP/SSE on `127.0.0.1:18910` + `--stdio`) and 5 built-in TypeScript MCP servers plus `@isr/studio` SSE cockpit.
- Local-parity CI (`ops/ci/quality-gates.sh`, `ops/ci/security.sh`, `scripts/ci-doctor.sh`, `ops/git-hooks/pre-push`) and turnkey speech showcase scripts (`ops/demo/`).

### Fixed
- Resolved P0 runtime defects (`D1`–`D13`): multi-segment TTS escalation, zero-drop audio polling, wake-word hygiene, crash-safe dataset writes, strict Teacher JSON parsing, local-by-default privacy, Gemini header auth, UTF-8 safe unspoken slicing, and stale-PID `WriterLease` recovery.
