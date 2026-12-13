# Testing, Proof Lanes & Cost Budgets

## Canonical Proof Commands

| Lane | Command | Purpose |
|---|---|---|
| Environment doctor | `bash scripts/ci-doctor.sh` | Confirm local toolchain matches CI |
| Reflex regression | `bash ops/ci/reflex-fast.sh` | Model-free checks, including negative probes, generation fencing, history and schema drift |
| Required gates | `bash ops/ci/quality-gates.sh` | Exact parity with GitHub Actions `verify` job |
| Security lane | `bash ops/ci/security.sh` | Secret scan, SHA-pin check, lockfile trust, hygiene |
| Schema drift | `bash ops/ci/schema-drift.sh` | Zero drift between Rust contracts, JSON Schema, and TS |
| Pre-push hook | `git config core.hooksPath ops/git-hooks` | Run quality gates before every push |

## Cost, Quota & Kill-Switch Controls

- **Local-by-default:** `allow_cloud = false` blocks all paid cloud teacher/critic API calls unless explicitly opted in.
- **Bounded retries & timeouts:** Every LLM, MCP, and CI job has an explicit timeout (`timeout-minutes` in `.github/workflows/ci.yml`, circuit breaker in `McpClientHub`).
- **Private Mode kill-switch:** Pressing `p` in `isr tui` or calling `isr_private_mode` with enabled set to true immediately halts trainable Tape persistence.
- **Structured repair diagnostics:** Errors in `crates/isr-core/src/error.rs` expose `purpose`, `reason`, `common_fixes`, `docs_url`, and `repair_hint` so reruns stay local.
