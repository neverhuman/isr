#!/usr/bin/env bash
# One-command launcher for ISR Studio (http://127.0.0.1:18911) + managed `isrd` daemon
# (http://127.0.0.1:18910/mcp + SSE /events) if `isr tui` is not already serving MCP.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "${REPO_ROOT}"

ISRD_PORT="${ISR_MCP_PORT:-18910}"
STUDIO_PORT="${ISR_STUDIO_PORT:-18911}"
ISRD_URL="http://127.0.0.1:${ISRD_PORT}"

ISRD_BIN="${REPO_ROOT}/target/release/isrd"
STUDIO_JS="${REPO_ROOT}/packages/isr-studio/dist/server.js"

if [ ! -f "${STUDIO_JS}" ] \
  || [ -n "$(find "${REPO_ROOT}/packages" -type f -name '*.ts' -newer "${STUDIO_JS}" -print -quit 2>/dev/null)" ]; then
  echo "[isr-studio] Building TypeScript workspace..."
  npm run build
fi

DAEMON_PID=""
cleanup() {
  if [ -n "${DAEMON_PID}" ] && kill -0 "${DAEMON_PID}" 2>/dev/null; then
    echo ""
    echo "[isr-studio] Stopping managed isrd (pid ${DAEMON_PID})..."
    kill "${DAEMON_PID}" 2>/dev/null || true
    wait "${DAEMON_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if curl -fsS "${ISRD_URL}/health" >/dev/null 2>&1; then
  echo "[isr-studio] Connected to existing ISR MCP endpoint at ${ISRD_URL}"
else
  if [ ! -x "${ISRD_BIN}" ] \
    || [ "${REPO_ROOT}/Cargo.lock" -nt "${ISRD_BIN}" ] \
    || [ -n "$(find "${REPO_ROOT}/crates" -type f \( -name '*.rs' -o -name 'Cargo.toml' \) -newer "${ISRD_BIN}" -print -quit 2>/dev/null)" ]; then
    echo "[isr-studio] Building fresh release isrd..."
    cargo build --release -p isr-daemon
  fi
  echo "[isr-studio] Starting headless isrd daemon on ${ISRD_URL}..."
  "${ISRD_BIN}" --http "127.0.0.1:${ISRD_PORT}" &
  DAEMON_PID=$!
  for _ in $(seq 1 40); do
    if curl -fsS "${ISRD_URL}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.25
  done
fi

echo ""
echo "=================================================================="
echo "  ISR Studio Cockpit : http://127.0.0.1:${STUDIO_PORT}"
echo "  ISR MCP Endpoint   : ${ISRD_URL}/mcp (SSE: ${ISRD_URL}/events)"
echo "=================================================================="
echo ""

ISR_STUDIO_PORT="${STUDIO_PORT}" ISR_DAEMON_URL="${ISRD_URL}" \
  node packages/isr-studio/dist/server.js
