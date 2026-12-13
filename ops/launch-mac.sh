#!/usr/bin/env bash
# Zero-friction one-command Apple Silicon Mac launcher for ISR:
# 1. Installs pinned JSR (v6.2.0) & XSR (v6.1.0 "Kestrel" 48 kHz / v6.2-ready) INT8 bundles if missing.
# 2. Starts mlx_lm.server on 127.0.0.1:8080 if not already running (and cleans it up on exit).
# 3. Launches the full-duplex ISR voice TUI.
#
# Usage:
#   ./ops/launch-mac.sh                 # defaults to Qwen3.5-4B-4bit (preset 4b), 1.50x TTS speed
#   ./ops/launch-mac.sh 35b             # Qwen3.5-35B-A3B-4bit (35B MoE, 3B active, ~19 GB)
#   ./ops/launch-mac.sh 30b             # Qwen3-30B-A3B-Instruct-2507-4bit (30B MoE, 3B active, ~16 GB)
#   ./ops/launch-mac.sh 35b --abliterated --speed 1.25  # 35B MoE starting in abliterated mode ('a' toggles live)
#   ./ops/launch-mac.sh --speed 1.25    # pass TUI flags directly (defaults to preset 4b)
#   ./ops/launch-mac.sh 2b              # Qwen3.5-2B-4bit
#   ./ops/launch-mac.sh 1b              # LFM2.5-1.2B-Instruct-4bit
#   ./ops/launch-mac.sh 4b --apple-voice-processing --barge-in strict
#   ./ops/launch-mac.sh 4b -- --speed 1.50 --speaker 12 --barge-in auto
#   ISR_SPEED=1.35 ./ops/launch-mac.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
ISR_BIN="${REPO_ROOT}/target/release/isr"

for arg in "$@"; do
  if [ "${arg}" = "--help" ] || [ "${arg}" = "-h" ]; then
    if [ -x "${ISR_BIN}" ]; then
      exec "${ISR_BIN}" --help
    fi
    break
  fi
done

PRESET="4b"
if [ $# -ge 1 ] && [[ "${1}" != -* ]]; then
  PRESET="$1"
  shift
fi
if [ "${1:-}" = "--" ]; then
  shift
fi

# Also support passing `--model <preset>`, `--fast-model <preset>`, `--rebuild`, or `--ws` as flags.
USE_WS=0
FORCE_REBUILD=0
TUI_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --ws)
      USE_WS=1
      shift
      ;;
    --rebuild)
      FORCE_REBUILD=1
      shift
      ;;
    --model|--fast-model)
      if [ $# -lt 2 ]; then
        echo "[isr-mac] error: $1 requires a value" >&2
        exit 2
      fi
      PRESET="$2"
      shift 2
      ;;
    --model=*)
      PRESET="${1#--model=}"
      shift
      ;;
    --fast-model=*)
      PRESET="${1#--fast-model=}"
      shift
      ;;
    *)
      TUI_ARGS+=("$1")
      shift
      ;;
  esac
done

PORT="${ISR_FAST_PORT:-8080}"
HOST="${ISR_FAST_HOST:-127.0.0.1}"
JSR_DIR="${ISOSYLL_MODEL:-${HOME}/.local/share/isosyll/model}"
XSR_DIR="${XSR_MODEL:-${HOME}/.local/share/xsr/model}"

if [ ! -f "${JSR_DIR}/arch.json" ] || [ ! -f "${XSR_DIR}/MANIFEST.json" ]; then
  echo "[isr-mac] Installing pinned JSR & XSR INT8 model bundles..."
  "${REPO_ROOT}/ops/install-models.sh"
fi

SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo ""
    echo "[isr-mac] Stopping managed mlx_lm.server (pid ${SERVER_PID})..."
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if curl -fsS "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "[isr-mac] Reusing existing OpenAI-compatible server on http://${HOST}:${PORT}/v1"
else
  LOG_FILE="${TMPDIR:-/tmp}/isr-mlx-server.log"
  echo "[isr-mac] Starting mlx_lm.server (preset=${PRESET}) -> log: ${LOG_FILE}"
  "${REPO_ROOT}/ops/start-fast-llm-mac.sh" "${PRESET}" >"${LOG_FILE}" 2>&1 &
  SERVER_PID=$!

  echo -n "[isr-mac] Waiting for local fast LLM server"
  READY=0
  for _ in $(seq 1 180); do
    if curl -fsS "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
      echo " ready!"
      READY=1
      break
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo ""
      echo "[isr-mac] mlx_lm.server exited early. Tail of ${LOG_FILE}:" >&2
      tail -n 30 "${LOG_FILE}" >&2 || true
      exit 1
    fi
    echo -n "."
    sleep 1
  done
  if [ "${READY}" -ne 1 ]; then
    echo ""
    echo "[isr-mac] Timed out waiting for mlx_lm.server on http://${HOST}:${PORT}/v1. Tail of ${LOG_FILE}:" >&2
    tail -n 30 "${LOG_FILE}" >&2 || true
    exit 1
  fi
fi

NEEDS_BUILD=0
if [ "${FORCE_REBUILD}" -eq 1 ] || [ ! -x "${ISR_BIN}" ]; then
  NEEDS_BUILD=1
elif [ "${REPO_ROOT}/Cargo.lock" -nt "${ISR_BIN}" ] \
  || [ -n "$(find "${REPO_ROOT}/crates" -type f \( -name '*.rs' -o -name 'Cargo.toml' -o -path '*/second_speaker/model/model.json' -o -name 'vad.f32le' \) -newer "${ISR_BIN}" -print -quit 2>/dev/null)" ]; then
  NEEDS_BUILD=1
fi

if [ "${NEEDS_BUILD}" -eq 1 ]; then
  echo "[isr-mac] Building fresh release binary (${ISR_BIN})..."
  (cd "${REPO_ROOT}" && cargo build --release -p isr-cli)
fi

if [ -n "${ISR_SPEED:-}" ]; then
  echo "[isr-mac] TTS Speed  : ${ISR_SPEED}x (from \$ISR_SPEED)"
elif [ -n "${XSR_SPEED:-}" ]; then
  echo "[isr-mac] TTS Speed  : ${XSR_SPEED}x (from \$XSR_SPEED)"
fi

WS_PORT="${ISR_FAST_WS_PORT:-$((PORT + 1))}"
if [ "${USE_WS}" -eq 1 ]; then
  FAST_URL="ws://${HOST}:${WS_PORT}/v1/ws"
else
  FAST_URL="http://${HOST}:${PORT}/v1"
fi

# Do not `exec` here so `trap cleanup EXIT` reliably stops our managed mlx_lm.server on TUI exit.
"${ISR_BIN}" tui --fast-model "${PRESET}" --fast-url "${FAST_URL}" ${TUI_ARGS[@]+"${TUI_ARGS[@]}"}

INT_LOG="${ISR_INTERRUPT_LOG:-${ISR_DATA_DIR:-${HOME}/.local/share/isr}/logs/interrupts.jsonl}"
if [ -f "${INT_LOG}" ]; then
  echo "[isr-mac] Interrupt log: ${INT_LOG}"
  echo "[isr-mac] Inspect with : ${ISR_BIN} inspect-interrupts --frames"
fi
