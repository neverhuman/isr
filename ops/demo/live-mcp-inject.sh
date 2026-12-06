#!/usr/bin/env bash
# Companion script to run in Terminal 2 WHILE `isr tui` (or `isrd`) is running!
# Demonstrates outward MCP 2026-07-28 HTTP control:
#   1. Injects live fleet World State (`Known` lane) via `isr_state_put`
#   2. Reads back the live World State tree via `isr_state_get`
#   3. Emits a live spoken status announcement via `isr_say`
#   4. Tails the latest 6-lane Tape events via `isr_tape_tail`
set -euo pipefail

MCP_PORT="${ISR_MCP_PORT:-18910}"
MCP_URL="http://127.0.0.1:${MCP_PORT}"

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  cat <<'EOF'
Usage: ./ops/demo/live-mcp-inject.sh

Env vars:
  ISR_MCP_PORT   MCP HTTP port (default: 18910)
EOF
  exit 0
fi

echo "=================================================================="
echo "  ISR Live MCP World-State & Proactive Speech Injector"
echo "  Target: ${MCP_URL}/mcp"
echo "=================================================================="

if ! curl -fsS "${MCP_URL}/health" >/dev/null 2>&1; then
  echo "[inject] Error: no live ISR MCP endpoint at ${MCP_URL}/health" >&2
  echo "[inject] Start ./ops/demo/speech-showcase.sh (or ./ops/launch-studio.sh) first." >&2
  exit 1
fi

mcp_call() {
  local id="$1"
  local tool="$2"
  local args_json="$3"
  curl -fsS -X POST "${MCP_URL}/mcp" \
    -H "Content-Type: application/json" \
    -d "{\"jsonrpc\":\"2.0\",\"id\":${id},\"method\":\"tools/call\",\"params\":{\"name\":\"${tool}\",\"arguments\":${args_json}}}"
}

echo ""
echo "[1/4] Injecting live World State: fleet.nodes.xbabe2.progress ..."
mcp_call 1 "isr_state_put" '{"path":"fleet.nodes.xbabe2.progress","value":"598 of 600 completed, ETA 40 seconds","ttl_ms":120000,"salience":0.95}' \
  | node -e 'const d = JSON.parse(require("fs").readFileSync(0,"utf8")); console.log(JSON.stringify(d.result?.structuredContent ?? d, null, 2));'

echo ""
echo "[2/4] Reading back live World State tree (isr_state_get)..."
mcp_call 2 "isr_state_get" '{}' \
  | node -e 'const d = JSON.parse(require("fs").readFileSync(0,"utf8")); console.log(JSON.stringify(d.result?.structuredContent ?? d, null, 2));'

echo ""
echo "[3/4] Triggering live proactive announcement via isr_say..."
mcp_call 3 "isr_say" '{"text":"Heads up: xbabe2 just reached 598 of 600 and will finish in about forty seconds."}' \
  | node -e 'const d = JSON.parse(require("fs").readFileSync(0,"utf8")); console.log(JSON.stringify(d.result?.structuredContent ?? d, null, 2));'

echo ""
echo "[4/4] Querying latest 6-lane Tape events (isr_tape_query)..."
mcp_call 4 "isr_tape_query" '{"limit":25}' \
  | node -e '
    const d = JSON.parse(require("fs").readFileSync(0,"utf8"));
    const sc = d.result?.structuredContent;
    const events = Array.isArray(sc) ? sc : (sc?.events ?? []);
    for (const ev of events.slice(-8)) {
      const kind = ev.payload?.kind ?? "unknown";
      console.log(`  seq=${ev.seq}  lane=${ev.lane}  kind=${kind}  producer=${ev.producer ?? "-"}`);
    }
  '

echo ""
echo "Done! Now speak into ISR: \"Did xbabe2 finish yet?\""
echo "And watch the live SSE update in Studio: http://127.0.0.1:${ISR_STUDIO_PORT:-18911}"
