# ISR Post-v1.0 Roadmap (`v1.1+`)

ISR `v1.0.0` ships the full Rust + TypeScript J.A.R.V.I.S. Main Hub foundation (pure OKLCH Light/Dark theme solver, World State v2 with Undo Ring & zero-poll watches, Tier-0 Reflex Engine, ~42 real built-in tools, 5 hardened TypeScript MCP servers, unified KV-stable orchestrator, JARVIS TUI v2, Studio v2, and hydrated Forge SFT/DPO snapshots).

The following extensions are intentionally queued for `v1.1+` so `v1.0.0` remains 100% real, zero-stub, and Jankurai-verified:

## `v1.1` — Ambient Desktop & Mobile Surfaces
- **Standalone Tauri Floating HUD + macOS Menu-Bar App:** Always-on-top compact Arc Core pill, global hotkey push-to-talk, and native system appearance listener talking to `isrd` (`127.0.0.1:18910`).
- **Phone LAN Companion PWA:** Authenticated local-network mobile companion (paired via ephemeral QR + bearer token) for remote approvals, live Tape inspection, and voice handoff.

## `v1.2` — Multi-Speaker & Richer Local Classifiers
- **Neural Speaker-ID Diarization:** On-device speaker embeddings to distinguish owner commands from background TV/guest speech before mutating tools execute.
- **L3 GBDT / Bi-Encoder Tool & Turn Classifiers:** Learned sub-millisecond classifiers trained on sealed Tape `LoopOutcome` logs to complement Tier-0 Reflex rules and F1 end-of-turn scoring.

## `v1.3` — Isolated Worktree Autonomous Code Agents
- **Sandboxed Worktree PR Runner:** Spawn isolated `git worktree` code-editing tasks from voice commands with full second-channel approval cards, diff previews, and local CI proof before proposing PRs.
