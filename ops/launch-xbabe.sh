#!/usr/bin/env bash
# Launch ISR TUI locally on Mac, piped over WebSocket (`ws://`) to a toggleable
# SAFE <-> ABLIT LLM server running on any cluster node: xbabe0, xbabe1, xbabe2, xbabe3, or xbabe4.
#
# Usage:
#   ./ops/launch-xbabe.sh xbabe4 35b --speed 1.25 --abliterated
#   ./ops/launch-xbabe.sh xbabe4 35b --ws-bridge 127.0.0.1:8765 --abliterated
#   ./ops/launch-xbabe.sh xbabe1 4b --abliterated
#   ./ops/launch-xbabe.sh xbabe0 4b --http   # use HTTP SSE instead of WebSocket
#
# To calibrate a model's abliteration vector on a node first:
#   ./ops/launch-xbabe.sh xbabe4 35b --calibrate-only
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
ISR_BIN="${REPO_ROOT}/target/release/isr"

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  echo "Usage: $0 <xbabe0|xbabe1|xbabe2|xbabe3|xbabe4> [35b|30b|4b|2b|1b] [--calibrate-only] [--http] [TUI flags...]"
  exit 0
fi

NODE="$1"
shift

PRESET="35b"
if [ $# -ge 1 ] && [[ "${1}" != -* ]]; then
  PRESET="$1"
  shift
fi
if [ "${1:-}" = "--" ]; then
  shift
fi

USE_WS=1
CALIBRATE_ONLY=0
LOAD_IN_4BIT=0
TUI_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --http|--sse)
      USE_WS=0
      shift
      ;;
    --ws)
      USE_WS=1
      shift
      ;;
    --calibrate-only|--abliterate-only)
      CALIBRATE_ONLY=1
      shift
      ;;
    --load-in-4bit)
      LOAD_IN_4BIT=1
      shift
      ;;
    --model|--fast-model)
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

REMOTE_HTTP_PORT="${ISR_REMOTE_PORT:-18080}"
REMOTE_WS_PORT="${ISR_REMOTE_WS_PORT:-$((REMOTE_HTTP_PORT + 1))}"
LOCAL_HTTP_PORT="${ISR_LOCAL_PORT:-${REMOTE_HTTP_PORT}}"
LOCAL_WS_PORT="${ISR_LOCAL_WS_PORT:-${REMOTE_WS_PORT}}"

# Resolve SSH args cleanly (xbabe4 automatically falls back to -J xbabe1 when off-LAN).
SSH_ARGS=(-o ConnectTimeout=8 -o BatchMode=yes -o ServerAliveInterval=15 -o LogLevel=ERROR)
if [ "${NODE}" = "xbabe4" ]; then
  if ssh "${SSH_ARGS[@]}" xbabe4 true >/dev/null 2>&1; then
    SSH_TARGET=(xbabe4)
  else
    echo "[isr-xbabe] xbabe4 not directly reachable on LAN; routing via JumpHost xbabe1..."
    SSH_ARGS+=(-J xbabe1 -i "${HOME}/.ssh/xbabe4_ed25519")
    SSH_TARGET=(agent@192.168.68.89)
  fi
else
  SSH_TARGET=("${NODE}")
fi

rsh() {
  ssh "${SSH_ARGS[@]}" "${SSH_TARGET[@]}" "$@"
}

REMOTE_OS="$(rsh 'uname -s')"
REMOTE_DIR='$HOME/.local/share/isr-ops'
echo "[isr-xbabe] Target : ${NODE} (${REMOTE_OS}) | Preset: ${PRESET} | Transport: $([ "${USE_WS}" -eq 1 ] && echo WebSocket || echo HTTP-SSE)"

# Sync ops/ scripts to remote node (~25 KB, suppressing macOS xattr headers).
rsh "mkdir -p ${REMOTE_DIR}/ops"
COPYFILE_DISABLE=1 tar -C "${REPO_ROOT}" -cf - ops/abliteration_common.py ops/abliterate_qwen_mlx.py ops/mlx_toggle_server.py \
  ops/abliterate_qwen_torch.py ops/torch_toggle_server.py ops/ws_server_common.py \
  ops/abliterate-mac.sh ops/abliterate-linux.sh ops/start-fast-llm-mac.sh ops/start-fast-llm-linux.sh \
  | rsh "tar -C ${REMOTE_DIR} -xf - 2>/dev/null || tar -C ${REMOTE_DIR} -xf -; chmod +x ${REMOTE_DIR}/ops/*.sh ${REMOTE_DIR}/ops/*.py"

if [ "${CALIBRATE_ONLY}" -eq 1 ]; then
  echo "[isr-xbabe] Running remote abliteration calibration on ${NODE} for preset=${PRESET}..."
  if [ "${REMOTE_OS}" = "Darwin" ]; then
    rsh "export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"; ${REMOTE_DIR}/ops/abliterate-mac.sh '${PRESET}'"
  else
    EXTRA_4BIT=""
    if [ "${LOAD_IN_4BIT}" -eq 1 ] || [ "${PRESET}" = "35b" ] || [ "${PRESET}" = "30b" ]; then
      EXTRA_4BIT="--load-in-4bit"
    fi
    rsh "export PATH=\"\$HOME/.local/bin:/usr/local/bin:\$PATH\"; ${REMOTE_DIR}/ops/abliterate-linux.sh '${PRESET}' ${EXTRA_4BIT}"
  fi
  exit 0
fi

# Start remote toggleable server if not already serving on REMOTE_HTTP_PORT.
if rsh "curl -fsS http://127.0.0.1:${REMOTE_HTTP_PORT}/v1/models >/dev/null 2>&1"; then
  echo "[isr-xbabe] Reusing existing toggle server on ${NODE}:${REMOTE_HTTP_PORT}/${REMOTE_WS_PORT}"
else
  echo "[isr-xbabe] Starting toggle server on ${NODE} (HTTP :${REMOTE_HTTP_PORT}, WS :${REMOTE_WS_PORT}, preset=${PRESET})..."
  if [ "${REMOTE_OS}" = "Darwin" ]; then
    rsh "export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"; \
      nohup env ISR_FAST_HOST=127.0.0.1 ISR_FAST_PORT=${REMOTE_HTTP_PORT} \
      ${REMOTE_DIR}/ops/start-fast-llm-mac.sh '${PRESET}' --ws-port ${REMOTE_WS_PORT} \
      >/tmp/isr-remote-server.log 2>&1 </dev/null &"
  else
    EXTRA_4BIT=""
    if [ "${LOAD_IN_4BIT}" -eq 1 ] || [ "${PRESET}" = "35b" ] || [ "${PRESET}" = "30b" ]; then
      EXTRA_4BIT="--load-in-4bit"
    fi
    rsh "export PATH=\"\$HOME/.local/bin:/usr/local/bin:\$PATH\"; \
      nohup env ISR_FAST_HOST=127.0.0.1 ISR_FAST_PORT=${REMOTE_HTTP_PORT} ISR_FAST_WS_PORT=${REMOTE_WS_PORT} \
      ${REMOTE_DIR}/ops/start-fast-llm-linux.sh '${PRESET}' ${EXTRA_4BIT} \
      >/tmp/isr-remote-server.log 2>&1 </dev/null &"
  fi

  echo -n "[isr-xbabe] Waiting for ${NODE} server"
  if ! rsh "
    for _ in \$(seq 1 240); do
      if curl -fsS http://127.0.0.1:${REMOTE_HTTP_PORT}/v1/models >/dev/null 2>&1; then
        echo ' ready!'
        exit 0
      fi
      printf '.'
      sleep 1
    done
    echo ''
    exit 1
  "; then
    echo "[isr-xbabe] Timed out waiting for server on ${NODE}. Remote log tail:" >&2
    rsh "tail -n 30 /tmp/isr-remote-server.log" >&2 || true
    exit 1
  fi
fi

# Open SSH port-forward for both HTTP and WebSocket.
TUNNEL_PID=""
cleanup() {
  if [ -n "${TUNNEL_PID}" ] && kill -0 "${TUNNEL_PID}" 2>/dev/null; then
    echo ""
    echo "[isr-xbabe] Closing SSH tunnel to ${NODE} (pid ${TUNNEL_PID})..."
    kill "${TUNNEL_PID}" 2>/dev/null || true
    wait "${TUNNEL_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

ssh "${SSH_ARGS[@]}" -n -N -o ExitOnForwardFailure=yes \
  -L "127.0.0.1:${LOCAL_HTTP_PORT}:127.0.0.1:${REMOTE_HTTP_PORT}" \
  -L "127.0.0.1:${LOCAL_WS_PORT}:127.0.0.1:${REMOTE_WS_PORT}" \
  "${SSH_TARGET[@]}" </dev/null &
TUNNEL_PID=$!

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${LOCAL_HTTP_PORT}/v1/models" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

# Auto-detect the exact base model ID advertised by the remote node so presets match Linux & Mac!
REMOTE_MODEL="$(curl -fsS "http://127.0.0.1:${LOCAL_HTTP_PORT}/v1/models" | python3 -c '
import json, sys
d = json.load(sys.stdin).get("data", [])
for m in d:
    if not m.get("abliterated") and not m.get("id", "").endswith(":abliterated"):
        print(m["id"]); break
' || true)"
MODEL_ARG="${REMOTE_MODEL:-${PRESET}}"

if [ ! -x "${ISR_BIN}" ]; then
  echo "[isr-xbabe] Building local release binary..."
  (cd "${REPO_ROOT}" && cargo build --release -p isr-cli)
fi

if [ "${USE_WS}" -eq 1 ]; then
  FAST_URL="ws://127.0.0.1:${LOCAL_WS_PORT}/v1/ws"
else
  FAST_URL="http://127.0.0.1:${LOCAL_HTTP_PORT}/v1"
fi

echo "[isr-xbabe] Piping local TUI <-> ${NODE} via ${FAST_URL} (model=${MODEL_ARG})"
"${ISR_BIN}" tui --fast-model "${MODEL_ARG}" --fast-url "${FAST_URL}" ${TUI_ARGS[@]+"${TUI_ARGS[@]}"}
