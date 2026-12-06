#!/usr/bin/env bash
# Interactive Guided Live-Speech Showcase for ISR (Rust + TypeScript + 6-Lane Tape + Studio).
#
# Defaults to an isolated sandbox data directory (~/.local/share/isr-showcase) so your
# primary ~/.local/share/isr dataset stays clean unless you pass `--live-data`.
#
# Usage:
#   ./ops/demo/speech-showcase.sh
#   ./ops/demo/speech-showcase.sh --preset 1b --barge-in headphones
#   ./ops/demo/speech-showcase.sh --wake-word jarvis --live-data
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
cd "${REPO_ROOT}"

PRESET="4b"
BARGE_IN="auto"
DATA_DIR="${HOME}/.local/share/isr-showcase"
WAKE_WORD=""
START_STUDIO=1
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./ops/demo/speech-showcase.sh [OPTIONS] [-- EXTRA_TUI_ARGS]

Options:
  --preset NAME       MLX fast model preset: 4b (default), 1b, 2b, 30b, 35b
  --barge-in MODE     Barge-in mode: auto (default), headphones, ptt, strict
  --wake-word WORD    Optional wake word (e.g. jarvis)
  --data-dir DIR      Custom data dir (default: ~/.local/share/isr-showcase)
  --live-data         Write directly into ~/.local/share/isr instead of sandbox
  --no-studio         Do not auto-start ISR Studio on http://127.0.0.1:18911
  -h, --help          Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --barge-in)
      BARGE_IN="$2"
      shift 2
      ;;
    --wake-word)
      WAKE_WORD="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    --live-data)
      DATA_DIR="${HOME}/.local/share/isr"
      shift
      ;;
    --no-studio)
      START_STUDIO=0
      shift
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

mkdir -p "${DATA_DIR}"

STUDIO_PORT="${ISR_STUDIO_PORT:-18911}"
MCP_PORT="${ISR_MCP_PORT:-18910}"
STUDIO_LOG="${TMPDIR:-/tmp}/isr-showcase-studio.log"
STUDIO_PID=""

cleanup() {
  if [ -n "${STUDIO_PID}" ] && kill -0 "${STUDIO_PID}" 2>/dev/null; then
    kill "${STUDIO_PID}" 2>/dev/null || true
    wait "${STUDIO_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [ "${START_STUDIO}" -eq 1 ]; then
  if [ ! -f "${REPO_ROOT}/packages/isr-studio/dist/server.js" ]; then
    echo "[showcase] Building TypeScript workspace for ISR Studio..."
    npm run build
  fi
  if curl -fsS "http://127.0.0.1:${STUDIO_PORT}/" >/dev/null 2>&1; then
    echo "[showcase] Reusing existing ISR Studio at http://127.0.0.1:${STUDIO_PORT}"
  else
    ISR_STUDIO_PORT="${STUDIO_PORT}" ISR_DAEMON_URL="http://127.0.0.1:${MCP_PORT}" \
      node "${REPO_ROOT}/packages/isr-studio/dist/server.js" >"${STUDIO_LOG}" 2>&1 &
    STUDIO_PID=$!
  fi
fi

cat <<EOF

==========================================================================
  ISR LIVE SPEECH SHOWCASE — 7-ACT TEST CARD
==========================================================================
  Model Preset : ${PRESET} (local MLX)
  Barge-In     : ${BARGE_IN}
  Data Dir     : ${DATA_DIR}
  Studio UI    : http://127.0.0.1:${STUDIO_PORT}   (open in your browser!)
  MCP Endpoint : http://127.0.0.1:${MCP_PORT}/mcp  (SSE: /events)
  Cue Card     : ops/demo/SPEECH_DEMO_SCRIPT.md
--------------------------------------------------------------------------
  ACT 1 — Natural Turn-Taking & F1 Hesitation Handling:
    Say: "So I was wondering... um... what's the fastest way to cool down hot coffee?"

  ACT 2 — Live Voice -> TypeScript MCP Tool Execution (spoken aloud!):
    Say: "What is the git status of this repo?"
    Say: "How is the run on xbabe2 doing?"
    Say: "How is my Mac doing on memory and CPU load?"
    Say: "What is on my schedule right now?"

  ACT 3 — Instant Local Routes & Memory:
    Say: "What time is it?"
    Say: "Speak a little faster."
    Say: "Remember that I prefer concise engineering answers."

  ACT 4 — Live World State Injection (run in Terminal 2 while talking):
    Run: ./ops/demo/live-mcp-inject.sh
    Say: "Did xbabe2 finish yet?"

  ACT 5 — Natural Backchannel Survival (F4) vs. Hard Barge-In:
    Say: "Explain how noise-canceling headphones work in three sentences."
    While speaking, try "mm-hm" (backchannel survives), then interrupt:
    "Wait, stop — give me the ten-word version instead."

  ACT 6 — Private Mode Fence ('p' key):
    Press 'p' -> speak a private note -> press 'p' to resume normal Tape.

  ACT 7 — Post-Session Forensics & Fine-Tuning Readiness:
    Quit TUI (Ctrl+Q), then run:
      ./ops/demo/post-session-audit.sh --data-dir "${DATA_DIR}"
==========================================================================

EOF

LAUNCH_ARGS=(
  "${PRESET}"
  --
  --data-dir "${DATA_DIR}"
  --barge-in "${BARGE_IN}"
)
if [ -n "${WAKE_WORD}" ]; then
  LAUNCH_ARGS+=(--wake-word "${WAKE_WORD}")
fi
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  LAUNCH_ARGS+=("${EXTRA_ARGS[@]}")
fi

"${REPO_ROOT}/ops/launch-mac.sh" "${LAUNCH_ARGS[@]}"

echo ""
echo "[showcase] Session ended. Inspect your verified 6-lane Tape & Critic report:"
echo "  ./ops/demo/post-session-audit.sh --data-dir \"${DATA_DIR}\""
