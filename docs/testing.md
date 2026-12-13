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

- **Local-by-default:** `allow_cloud = false` blocks all paid cloud teacher/critic API calls unless explicitly opted in with local PII redaction.
- **Idle-only Dream budget:** `crates/isr-dream` requires SleepGate asleep, mains power, and nominal thermals (`HostConditions::may_dream`) and yields within `<= 300 ms` via `WakeToken`.
- **Bounded retries & timeouts:** Every LLM, MCP, and CI job has an explicit timeout (`timeout-minutes` in `.github/workflows/ci.yml`, circuit breaker + stalled-transport quarantine in `McpClientHub`, bounded consent/reply queues).
- **Private Mode kill-switch:** Pressing `p` in `isr tui` or calling `isr_private_mode` with enabled set to true immediately halts trainable Tape persistence, blocks blob writes, and pauses owner drafts.
- **Structured repair diagnostics:** Errors in `crates/isr-core/src/error.rs` (`IsrDiagnosticError`) and `AgentError` expose `code`, `purpose`, `reason`, `common_fixes`, `docs_url`, and `repair_hint` so reruns stay local.

## Launch-Gate Release Readiness

- **Security & abuse controls:** Loopback `Host`/`Origin` anti-DNS-rebinding, constant-time Bearer tokens, SHA-256 tool catalog pinning, owner-only `ISR_EDITOR_TOKEN`, immutable Charter guard (50 adversarial tests), and `ops/ci/security.sh` (secret scan, SHA-pin workflow audit, HTTPS lockfile trust).
- **Backups, retention & redaction:** Append-only hash-chained Tape (`isr.tape/v2`) with periodic snapshots, `isr memory reindex` rebuildable SQLite FTS5/temporal/heard-fact/card indexes, and atomic `isr tape redact` cascading deletes across JSONL, blobs, `text_fts`, and `memory_card`.
- **Monitoring & rollback:** Coalesced `self/power/*` telemetry with 30 s persistence ceiling and honest `process_watts = null` provenance (never inferring watts), single-step living-document rollback (`undo that` / `restore previous`), 128-deep World State Undo/Redo ring, and canary answer-program demotion on any factual disagreement or 3rd required-read miss.
- **Hardware & consent boundary:** Physical acoustic rig qualification (N5: 5 volumes, held-out rooms, 300 h exposure), private macOS IOReport watts (`D1`), live production owner credentials, and consented speech-to-reasoning experiments (N6) remain explicitly opt-in and are never fabricated by offline CI fixtures.

## Instant tables

The loader reads owner-controlled TOML from `reflexes.d`. It accepts legacy read-only cards and a literal subset of `isr.instant/v1`. User commands can alias `time.now`, `timer.list` or `hub.health` at global endpoint scope. Single-leaf user answers require an age bound and an example. Every row must validate before the catalog changes. See the [executable table example](../crates/isr-tools/src/cards/tests.rs). A conflicting phrase, write, unsupported grammar or failing example rejects the file. Correct the file identified by `INVALID_INSTANT_TABLE` before reloading.

Mined answers begin in shadow. The library accepts independent factual comparisons against the pending read once per observation. An incorrect fact quarantines the answer. Explicit owner review requires twenty distinct negative probes, twenty comparisons over at least three different values and at least 95% wording equivalence. Review also tests missing, stale and mutated inputs. This review is in memory only. Reloading the file starts shadow evaluation again.

## Extended qualification

`bash ops/ci/replay.sh` exercises synthetic snapshots, replay, transport failures and the owner-operation scenario. It emits timings for the lab that ran it. Capture performance on an idle, representative host before claiming release qualification. The scheduled workflow has a 45-minute replay budget and a 15-minute audit budget. The paid inference budget is zero. Stop on any failed proof, missing evidence, changed head or mismatched owner. No model downloads, audio recording or production credentials are needed for this lane.

## Prompt integrity

The runtime stops before dispatch if it cannot serialize a prompt. The
`ISR_PROMPT_ENCODING` diagnostic carries the purpose of the digest and the
reason encoding failed. Its `docs_url` leads here. The `repair_hint` names
the local test. Common fixes include restoring the previous ChatMessage
representation and removing non-string map keys from new JSON fields.
Run `cargo test --locked -p isr-mind` and compare the digest with the exact
serialized messages. Keep personal transcripts out of reproduction cases.
