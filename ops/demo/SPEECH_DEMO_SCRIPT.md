# ISR Live Speech Showcase — Side-by-Side Cue Card

Keep this open beside your terminal while running `./ops/demo/speech-showcase.sh` and viewing ISR Studio at **http://127.0.0.1:18911**.

## Quick Commands

| Purpose | Command |
|---|---|
| Fresh release build + health checks | `./ops/demo/build-local.sh` |
| Start live voice showcase (+ Studio UI) | `./ops/demo/speech-showcase.sh` |
| Fastest model preset (1.2B MLX) | `./ops/demo/speech-showcase.sh --preset 1b` |
| Headphones full-duplex barge-in | `./ops/demo/speech-showcase.sh --barge-in headphones` |
| Inject live World State while talking (Terminal 2) | `./ops/demo/live-mcp-inject.sh` |
| Inspect Tape, Critic v2 & Forge snapshot after | `./ops/demo/post-session-audit.sh` |
| Reproducible WAV speech latency benchmark | `./ops/demo/replay-wav-showcase.sh` |

---

## 7 Spoken Acts to Try

### Act 1 — Natural Turn-Taking & F1 Dynamic Endpointing
Pause briefly mid-thought to verify ISR holds the floor during hesitation and snaps quickly once you finish:
> *"So I was wondering... um... what's the fastest way to cool down hot coffee?"*

### Act 2 — Live Voice to TypeScript MCP Tools (Spoken Out Loud)
Each question executes a live stdio MCP tool in TypeScript, logs `ToolCall` + `ToolResult` on the Tape, and speaks the real result via XSR TTS:
- *"What is the git status of this repo?"* (`dev.git_status_diff`)
- *"How is the run on xbabe2 doing?"* (`fleet.get_run_status`)
- *"How is my Mac doing on memory and CPU load?"* (`macos.get_system_context`)
- *"What is on my schedule right now?"* (`calendar.list_schedule`)

### Act 3 — Instant Local Voice Routes & Memory
- *"What time is it?"*
- *"Speak a little faster."* (or *"Reset your speaking speed."*)
- *"Remember that I prefer concise engineering answers."*

### Act 4 — Live World State Injection (`Known` Lane)
While the TUI is running, open Terminal 2 and run:
```bash
./ops/demo/live-mcp-inject.sh
```
Watch the live update appear in Studio (`Known` lane), then ask out loud:
> *"Did xbabe2 finish yet?"*

### Act 5 — F4 Backchannel Survival vs. Hard Barge-In
Ask for a multi-sentence reply:
> *"Explain how active noise-canceling headphones work in three sentences."*
- **Backchannel test:** Say *"mm-hm"* or *"okay"* while JARVIS speaks — F4 classifies it as a backchannel and keeps talking without cutting off.
- **Hard barge-in test:** Interrupt mid-sentence with *"Wait, stop — give me the ten-word version instead."* (or press `Space` in `ptt` mode). Watch the exact spoken vs. strikethrough unspoken cut land in the Tape and Studio!

### Act 6 — Private Mode Privacy Fence (`p`)
- Press **`p`** in the TUI (or click **Toggle Private (P)** in Studio).
- Say something private -> notice Private Mode prevents it from being persisted as trainable speech.
- Press **`p`** again to return to normal recording.

### Act 7 — Studio Live Forensics & Post-Session Audit
1. In **http://127.0.0.1:18911**, inspect every turn's 6 lanes (`Heard`, `Known`, `Thought`, `Did`, `Said`, `Meta`) and try casting a blind **A / B / T / N** calibration vote.
2. Press **`Ctrl+Q`** in the TUI to exit cleanly.
3. Run:
   ```bash
   ./ops/demo/post-session-audit.sh
   ```
   This verifies the SHA-256 hash chain, scores your session with Critic v2, prints every Heard/Known/Did/Said turn, and seals a verifiable Forge snapshot.

---

## Live TUI Hotkeys

| Key | Action |
|---|---|
| `Space` / `Esc` | Manual hard interrupt / barge-in |
| `p` | Toggle Private Mode (no Tape persistence) |
| `a` | Toggle Standard <-> Abliterated local MLX model |
| `z` | Toggle JARVIS Zen full-focus layout |
| `m` | Mute / unmute microphone |
| `Ctrl+]` / `Ctrl+[` / `Ctrl+0` | TTS speed faster / slower / reset |
| `v` | Cycle XSR voice speaker |
| `Ctrl+N` | Start fresh conversation session |
| `Ctrl+Q` | Quit cleanly (stops managed `mlx_lm.server`) |
