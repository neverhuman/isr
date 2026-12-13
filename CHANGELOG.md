# Changelog

All notable changes to ISR are documented in this file.

## [2.1.0-rc.1] - 2026-12-13

### Added
- Local session summaries, focus, decisions, open requests and topic lookup from up to 256 recent closed turns. Includes source IDs for trusted agent reads through the optional loopback session endpoint.
- Opt-in 4B to 35B routing, explicit quick and deep overrides, interruptible waiting speech, hidden-output filtering and visible answer timing. A second Mac can serve the current question through an explicitly selected SSH forward.
- Pinned 35B installation on playground, offline startup, VM pressure checks, streaming readiness probes and synthetic evaluation fixtures. See the [engineering report](docs/session-memory-and-reasoning.md).

### Changed
- CLI and runtime share session and conversation identities. Prompt history is bounded by delivery evidence. Private transitions cancel active responses and redaction removes dependent prompt blobs.
- WebSocket input is excluded from owner recall and deep escalation. Local console model text is no longer mirrored to bridge clients. Agent reads require a dedicated session token.

### Release status
- Candidate only. Long-term project tracking, physical end-to-end voice qualification and the full release gates remain open.

## [2.0.0] - Unreleased

### Added
- **Engineering Hub & State Lane (`isr.feed/v1`):** Authenticated project feeds (Admiralty, Jeryu, Jankurai), atomic snapshot/delta replay, local rapid recall, reviewed SHA-256 pinned MCP catalogs, durable operation identities, and restart receipt reconciliation without write replay.
- **Full `isr.instant/v1` Command & Answer Plane (`crates/isr-tools`):** Phrase grammar (`[optional]`, `(a|b)`, typed slots `{duration}`, `{number}`, `{ordinal}`, `{timeframe}`, `{setting}`, entity & tail slots), 5,000-row slot trie (`p99 <= 50 us`), scoped arbitration, `SideEffectClass` fire-mode capping, load-time confusability linter, S2 phonetic rescue for low-confidence reads/reversible commands, prefix-safe partial firing (zero speculative writes), fixed-reply clip cache, and persistent owner answer-review/canary-audit ledger (`isr answer list|review|approve|demote`).
- **Living Documents & Unified Surface Protocol (`isr.mission/v1`, `isr.doc_patch/v1`, `isr.surface/v1`):** Pure Charter-guarded living personality/mission editor (50 adversarial Charter tests, `<= 80`-token mission card, persistent `0600` private drafts across pause/restart, single-step `"undo that"` rollback, zero private draft leakage) rendered identically across TUI (`crates/isr-cli/src/tui/panels/`) and Web Studio (`packages/isr-studio/src/{panels.ts,stream.ts}` + loopback `/ui/events` SSE) verified against shared `fixtures/surface/*.json` contracts.
- **Rebuildable Temporal, FTS5 & Heard-Fact Memory (`crates/isr-tape`, `crates/isr-memory`):** Secondary SQLite tables strictly inside `isr-tape` (`ev_time`, `leaf_history` with explicit `StateRemove` tracking, `text_fts` FTS5 with redaction cascade, `ev_entity`, L2 `heard_fact` ledger, verified L3/L4 `memory_card` with `superseded_by` lineage), `isr memory reindex`, persistent ordered memory pins, deterministic temporal query planner with local-timezone *"yesterday"* resolution, and `<= 600`-token entity context packs.
- **Checkpointed Idle Dream Engine & Critic v3 (`crates/isr-dream`, `crates/isr-critic`):** Idle/mains/thermal-gated Dream scheduler yielding in `< 300 ms` on wake, verified L3/L4 episode/timeline rollups, shadow answer-program mining (`>= 3` turns + 20 negative probes), Critic v3 Lexicographic Reward v2 (Tier 1 hard gates overriding brevity, position-aware barge-in, clarity lints, ungrounded-number detection), and complete `G1`–`G11` qualification checks with Wilson 95% lower bound.
- **Deterministic Full-Duplex Policy & Benchmark (`isr.interrupt/v2`, `isr.duplex_bench/v1`):** Reversible `-6 dB` lean -> yield -> resume state machine, `D4` other-voice lean-only enforcement, dynamic acoustic tail, bounded 32-keyword spotter, PTT fallback, `NearEndDecision` Tape emission, and `isr bench-duplex` CLI suite (`p99 <= 100 us/hop`, zero self-stops, zero echo-only writes).
- **Coalesced `self/*` Telemetry & Hardened Offline CI:** Off-UI coalesced `self/power/*` telemetry with 30 s persistent ceiling and honest `process_watts = null` provenance, fail-closed prompt/watch/shadow evidence, and `CARGO_NET_OFFLINE=true` CI isolation.

### Limitations (Explicitly Opt-In)
- Physical acoustic rig qualification (N5: multi-volume/room/300 h playback exposure), private macOS IOReport watts (`D1`), live production owner-server credentials, and consented audio-to-reasoning experiments (N6) remain explicitly opt-in and are not fabricated by offline CI fixtures. See [hub guide](docs/hub.md) and [testing guide](docs/testing.md).

## [1.0.2] - 2026-12-12

### Changed
- **JSR `v6.2.0` Pin:** Upgraded pinned `neverhuman/jsr` crates (`ultra-engine`, `ultra-frontend`, `ultra-gate`) from `v5.2.0` (`5b69bf1a`) to signed release tag `v6.2.0` (`00b38c7586f7009557d901fd15795210adf111b7`), updated `ops/install-models.sh` to invoke `install.sh --version v6.2.0` with `--force` support and stale-bundle warnings, and added `lm/live-content-fit.json` detection in `AsrModelDir`, `verify-pins`, and `doctor`.
- **XSR `v6.2.0`-Ready (`main@f2357ba0`) + `v6.1.0` "Kestrel" Pin:** Upgraded pinned `neverhuman/xsr` crates (`xsr-engine`, `xsr-audio`, `xsr-core`, `xsr-text`) from `ddc56b92` to `main@f2357ba03bb166d762d008482ac500272eb86f9f` (supporting both `v6.1.0` Kestrel and `v6.2.0` `KESTREL_W480/W720/W960/W1440` sub-hop bundles) paired with the published `v6.1.0` 48 kHz bundle (`xsr-v6.1.0-jenny-48k.tar.gz`) and fail-closed `SHA256SUMS.txt` verification in `ops/install-models.sh`.

### Added
- **Active JSR & XSR Version Readouts in TUI:** Added runtime active-bundle version detection (`detect_active_jsr_version`, `detect_active_xsr_version`, `detect_xsr_vocoder_tag`) so the Header HUD, Zen Presence panel, and Studio `5:Hub` tab display the actual loaded JSR and XSR versions (including `W1440` geometry for `v6.2.0` bundles).
- **Zero-Audio Automated TUI Action & Hook CI Suite (`tui::action_tests`):** Extracted production `dispatch_key_event` from the terminal loop and added 9 deterministic headless integration tests exercising every TUI hotkey, Command Palette modal, Input mode + Tier-0 reflexes + Mock LLM turn, Universal Undo/Redo, Second-Channel Policy Gate approvals (`Shift+A`/`Shift+D`), Turn Curation/Export, and all 10 `LiveVoiceCommand` hub bus hooks, enforced in `ops/ci/rust-check.sh` and GitHub Actions.

## [1.0.1] - 2026-12-10

### Changed
- **XSR v6-Capable Engine & 48 kHz `v5.0.0` Pin:** Bumped pinned `neverhuman/xsr` crates (`xsr-engine`, `xsr-audio`, `xsr-core`, `xsr-text`) from `v1.1.0` (`491381df`) to `main@ddc56b92` (supporting both `xsr.bundle/v5` and `xsr.bundle/v6`) paired with the published `v5.0.0` 48 kHz studio bundle (`xsr-v5.0.0-jenny-48k.tar.gz`).
- **Installer & Model Discovery:** Updated `ops/install-models.sh` to fetch `xsr-v5.0.0-jenny-48k.tar.gz`, added `--force` upgrade support with stale-bundle warnings, and extended `discover_xsr_model_dir()` to auto-discover local `~/xsr/models/` dev bundles.

### Added
- **Explicit JSR & XSR Version Readouts in TUI:** Added compiled pin version constants (`JSR_PIN_VERSION`, `XSR_PIN_VERSION`) verified against `pins.toml` by `isr verify-pins`, and surfaced both `JSR v5.2.0` and `XSR v5.0.0` (plus loaded XSR bundle schema and sample rate) across the Header HUD, Zen Presence panel, and Studio `5:Hub` tab.

## [1.0.0] - 2026-12-10 — J.A.R.V.I.S. Main Hub

Major release transforming ISR into a unified, lightning-fast Rust + TypeScript J.A.R.V.I.S. voice hub with live OKLCH constraint-solved Light/Dark product customization, ~42 real built-in actions, hardened MCP servers, universal undo, closed-loop causal Tape learning, and a 5-tab JARVIS TUI + Studio v2 experience.

### Added
- **Pure OKLCH Theme Engine (`crates/isr-theme`):** Zero-I/O perceptual OKLCH theme solver with 8 curated Light & Dark presets (`obsidian`, `paper`, `ember`, `solar`, `phosphor`, `nord`, `slate-light`, `oled`), auto terminal polarity detection (`COLORFGBG`/`NO_COLOR`), hard WCAG 2.2 AA/AAA contrast floors (`fg >= 7:1`, `dim/accent/roles >= 4.5:1`, `border >= 3:1`), CVD safety separation, and 3 non-hijackable safety indicators (`ind_mic_live`, `ind_private`, `ind_recording >= 7:1`) synced 1:1 between TUI and `@isr/studio`.
- **World State v2, Undo Ring & Zero-Poll Watches (`crates/isr-state`):** Per-leaf trust, monotonic `state_rev`, `ver`/`told_ver` delta tracking, candidate-driven O(k) inverted-index digest compiler (`compile_digest_v2`), transactional `commit_tx` with 128-deep Universal Undo/Redo ring, zero-poll Rust `WatchEngine`, and deterministic Tape hydration.
- **Tier-0 `< 100 us` Reflex Engine, Settings Registry & ~42 Real Built-In Tools (`crates/isr-tools`):** Instant voice/text reflex resolution for floor control, live Light/Dark/semantic themes (*"make it warmer"*, *"I can't read the grey text"*), universal undo/redo, privacy & read-only safety lock (*"hands off"*), countdown timers, focus blocks, deterministic calculator, memory, macros, briefings, and hub diagnostics, plus `tools/*.toml` VoiceCard loading and `safety_read_only` Policy Gate enforcement.
- **Unified `ActionGateway` & Live Voice Bridge (`crates/isr-runtime`):** Real execution of all built-in tools with `ActionReceipt`, `ActionCard`, `PendingApproval` queue, countdown timers (`tick_timers`), live `LiveVoiceCommand` broadcast channel driving live TUI/XSR playback from `isr_say`/`isr_interrupt`/timers/watches/Studio, and startup hydration of World State & Promotion Memory from The Tape.
- **Hardened Bidirectional MCP Hub (`crates/isr-mcp`):** Loopback `Origin`/`Host` anti-DNS-rebinding enforcement (no wildcard CORS), optional constant-time Bearer auth (`ISR_MCP_TOKEN`), async bounded-timeout `call_namespaced_async`, auto-attachment of all 5 TypeScript MCP servers + `[[mcp.server]]` config entries, `prompts/get`, and new MCP tools (`isr_undo`, `isr_theme_get`, `isr_theme_set`, `isr_approvals_list`, `isr_approval_resolve`, `isr_memory_list`, `isr_memory_promote`, `isr_memory_quarantine`, `isr_do`).
- **Upgraded 5 TypeScript MCP Servers, `@isr/ts-sdk` & `@isr/studio` v2 (`packages/`):** Real `repo_pulse`/`code_search`/`git_log_recent`/`run_allowlisted_check` (`mcp-dev-workspace`), OS window/clipboard/appearance detection (`mcp-macos-context`), durable JSON persistence & 7 tools (`mcp-calendar-reminders`), real host/GPU/disk telemetry & file-backed runs (`mcp-fleet-monitor`), DNS-resolved IPv4+IPv6+redirect SSRF defense (`mcp-web-research`), and OKLCH Light/Dark synchronized Studio v2 with Theme Lab, real Blind A/B Candidate Arena, Approval Inbox, Memory Promotion controls, and fixed Live Test Console.
- **Unified `isr-cli` Orchestrator, JARVIS TUI v2 & Operator Commands:** Single KV-cache-stable 8-slot `PromptCompiler` path (eliminating split-brain), Command Palette (`Ctrl+P` / `/`), 5-tab Hub Inspector (`1:Core`, `2:Actions`, `3:State`, `4:Tape`, `5:Hub`), Second-Channel Approval Modal (`Shift+A` / `Shift+D`), universal Undo (`u`) / Redo (`U`), instant Light/Dark toggle (`l`), protected `PRIVATE` / `READ-ONLY` HUD badges, and new CLI commands (`isr do`, `isr theme`, `isr memory`, `isr persona`, `isr tool approve`, `--mode light|dark|auto`).
- **Critic v2 Rubric Loader & Hydrated Forge Snapshots (`crates/isr-critic`, `crates/isr-forge`):** `rubrics/default.toml` loading + `LoopOutcome` closed-loop reward calibration, and trainer-ready hydrated `mlx_lm.lora` chat SFT (`sft_train.jsonl`, `sft_valid.jsonl` with tool `Call` steps) + real `(chosen, rejected)` DPO pairs (`dpo_preferences.jsonl`).

### Fixed
- **Zero-Leak Private Mode & Atomic JSONL Redaction (`crates/isr-tape`):** Private Mode now strips plaintext payloads and blocks blob writes to disk; `isr tape redact` atomically scrubs JSONL plaintext and re-seals the SHA-256 hash chain; periodic `StateSnapshot` checkpoints accelerate `state_at()` to O(<=512).
- **Non-Blocking MCP Dispatch:** Live voice turns execute MCP calls asynchronously with 4 s timeouts instead of blocking the 50 Hz audio/TUI tick thread.

## [0.2.0] - 2026-12-06

### Added
- 12 new pure-Rust crates: `isr-config`, `isr-tape`, `isr-floor`, `isr-state`, `isr-memory`, `isr-tools`, `isr-mind`, `isr-runtime`, `isr-mcp`, `isr-daemon`, `isr-critic`, and `isr-forge`.
- 6-lane SHA-256 hash-chained causal Tape (`heard | known | thought | did | said | meta`) with sole SQLite WAL ownership in `isr-tape`, Private Mode (`p`), and retroactive redaction.
- Bidirectional MCP `2026-07-28` hub (`isrd` HTTP/SSE on `127.0.0.1:18910` + `--stdio`) and 5 built-in TypeScript MCP servers plus `@isr/studio` SSE cockpit.
- Local-parity CI (`ops/ci/quality-gates.sh`, `ops/ci/security.sh`, `scripts/ci-doctor.sh`, `ops/git-hooks/pre-push`) and turnkey speech showcase scripts (`ops/demo/`).

### Fixed
- Resolved P0 runtime defects (`D1`–`D13`): multi-segment TTS escalation, zero-drop audio polling, wake-word hygiene, crash-safe dataset writes, strict Teacher JSON parsing, local-by-default privacy, Gemini header auth, UTF-8 safe unspoken slicing, and stale-PID `WriterLease` recovery.
