#!/usr/bin/env bash
# Post-Session Speech Forensics, Critic v2 & Forge Snapshot Audit.
# Run after exiting `isr tui` to inspect everything ISR heard, knew, did, and said.
#
# Usage:
#   ./ops/demo/post-session-audit.sh
#   ./ops/demo/post-session-audit.sh --data-dir ~/.local/share/isr
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
cd "${REPO_ROOT}"

DATA_DIR="${HOME}/.local/share/isr-showcase"
SNAPSHOT_ID="showcase-$(date +%Y%m%d-%H%M%S)"
RUN_SNAPSHOT=1

while [ $# -gt 0 ]; do
  case "$1" in
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    --live-data)
      DATA_DIR="${HOME}/.local/share/isr"
      shift
      ;;
    --no-snapshot)
      RUN_SNAPSHOT=0
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./ops/demo/post-session-audit.sh [--data-dir DIR | --live-data] [--no-snapshot]
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

ISR_BIN="${REPO_ROOT}/target/release/isr"
if [ ! -x "${ISR_BIN}" ]; then
  echo "[audit] Building release isr binary..."
  cargo build --release -p isr-cli
fi

echo "=================================================================="
echo "  ISR Post-Session Speech Forensic Audit"
echo "  Data Dir: ${DATA_DIR}"
echo "=================================================================="

echo ""
echo "[1/5] Verifying SHA-256 hash-chained 6-lane Tape..."
"${ISR_BIN}" tape verify --data-dir "${DATA_DIR}"

echo ""
echo "[2/5] Running Critic v2 Stage [0] deterministic quality signals..."
"${ISR_BIN}" critic run --data-dir "${DATA_DIR}"

echo ""
echo "[3/5] Inspecting captured turns (Heard · Known · Did · Said)..."
TAPE_DIR="${DATA_DIR}/tape"
if [ -d "${TAPE_DIR}" ]; then
  node -e '
    const fs = require("fs");
    const path = require("path");
    const segDir = path.join(process.argv[1], "segments");
    if (!fs.existsSync(segDir)) {
      console.log("  (no tape segments found yet)");
      process.exit(0);
    }
    const files = fs.readdirSync(segDir).filter(f => f.endsWith(".jsonl")).sort();
    const turns = new Map();
    let totalEvents = 0;
    for (const f of files) {
      const lines = fs.readFileSync(path.join(segDir, f), "utf8").split("\n").filter(Boolean);
      for (const line of lines) {
        totalEvents++;
        const ev = JSON.parse(line);
        const tid = ev.turn_id;
        if (!tid) continue;
        if (!turns.has(tid)) {
          turns.set(tid, { id: tid, heard: "", state: "", tools: [], spoken: "", unspoken: "", interrupted: false, overlaps: [] });
        }
        const t = turns.get(tid);
        const p = ev.payload || {};
        if (p.kind === "asr_endpoint") t.heard = p.raw_live_text || "";
        if (p.kind === "llm_request" && p.state_digest_preview) t.state = p.state_digest_preview;
        if (p.kind === "tool_call") t.tools.push(p.tool_name);
        if (p.kind === "tts_committed") {
          t.spoken = p.spoken_prefix || "";
          t.unspoken = p.unspoken_suffix || "";
        }
        if (p.kind === "turn_close" && p.outcome === "interrupted") t.interrupted = true;
        if (p.kind === "heard_overlap") t.overlaps.push(`${p.class}("${p.text}")`);
      }
    }
    console.log(`  Total Tape events: ${totalEvents} | Captured turns: ${turns.size}`);
    let idx = 1;
    for (const t of turns.values()) {
      console.log(`\n  --- Turn #${idx++} (${t.id}) ${t.interrupted ? "[INTERRUPTED]" : "[COMPLETED]"} ---`);
      console.log(`    HEARD : ${t.heard || "(proactive / none)"}`);
      if (t.state) console.log(`    KNOWN : ${t.state}`);
      if (t.tools.length) console.log(`    DID   : ${t.tools.join(", ")}`);
      if (t.overlaps.length) console.log(`    FLOOR : ${t.overlaps.join(", ")}`);
      console.log(`    SAID  : ${t.spoken || "(none)"}`);
      if (t.unspoken) console.log(`    CUT   : ~~${t.unspoken}~~`);
    }
  ' "${TAPE_DIR}"
else
  echo "  (no tape directory found at ${TAPE_DIR})"
fi

echo ""
echo "[4/5] Checking adapter registry & sealing a Forge snapshot..."
"${ISR_BIN}" adapter status --data-dir "${DATA_DIR}"
if [ "${RUN_SNAPSHOT}" -eq 1 ]; then
  "${ISR_BIN}" forge snapshot --data-dir "${DATA_DIR}" --id "${SNAPSHOT_ID}"
fi

echo ""
echo "[5/5] Interruption & AEC forensics (if recorded)..."
INT_LOG="${DATA_DIR}/logs/interrupts.jsonl"
if [ -f "${INT_LOG}" ]; then
  "${ISR_BIN}" inspect-interrupts --interrupt-log "${INT_LOG}"
else
  echo "  (no interrupts.jsonl recorded in ${DATA_DIR}/logs/)"
fi
