#!/usr/bin/env bash
# One-command fresh local release build & readiness verification for ISR.
# Builds release `isr` + `isrd` binaries, compiles all 7 TypeScript packages,
# verifies pinned JSR/XSR bundles, runs `isr doctor`, and probes live TS MCP servers.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
cd "${REPO_ROOT}"

echo "=================================================================="
echo "  ISR Local Release Build & Readiness Check"
echo "=================================================================="

echo ""
echo "[1/5] Building Rust release binaries (isr-cli, isr-daemon)..."
cargo build --release -p isr-cli -p isr-daemon

echo ""
echo "[2/5] Building TypeScript workspace (contracts, SDK, 5 MCP servers, Studio)..."
npm run build

ISR_BIN="${REPO_ROOT}/target/release/isr"
ISRD_BIN="${REPO_ROOT}/target/release/isrd"

echo ""
echo "[3/5] Verifying pinned JSR (ASR) & XSR (TTS) bundles..."
"${ISR_BIN}" verify-pins

echo ""
echo "[4/5] Running ISR doctor pre-flight check..."
"${ISR_BIN}" doctor

echo ""
echo "[5/5] Probing live TypeScript MCP servers over stdio..."
"${ISR_BIN}" tool probe

echo ""
echo "=================================================================="
echo "  Build Ready!"
echo "=================================================================="
ls -lh "${ISR_BIN}" "${ISRD_BIN}"
echo ""
echo "Next steps to test with your own voice:"
echo "  1. Live Speech Showcase : ./ops/demo/speech-showcase.sh"
echo "  2. Live MCP Injection   : ./ops/demo/live-mcp-inject.sh   (run in a 2nd terminal while talking)"
echo "  3. Post-Session Audit   : ./ops/demo/post-session-audit.sh"
echo "  4. WAV Latency Replay   : ./ops/demo/replay-wav-showcase.sh"
