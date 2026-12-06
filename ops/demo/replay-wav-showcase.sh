#!/usr/bin/env bash
# Deterministic WAV Speech-to-Speech Replay & M0-M8 Latency Benchmark Showcase.
# Feeds a real 16 kHz mono WAV through JSR ASR -> Fast LLM -> XSR TTS and prints
# exact end-to-end latency timings without needing to hold a microphone open.
#
# Usage:
#   ./ops/demo/replay-wav-showcase.sh                # uses live local MLX server (if up) or --mock
#   ./ops/demo/replay-wav-showcase.sh --mock         # instant offline mock-LLM full ASR+TTS timing
#   ./ops/demo/replay-wav-showcase.sh --wav FILE.wav
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
cd "${REPO_ROOT}"

WAV_FILE=""
USE_MOCK=0
PRESET="4b"

while [ $# -gt 0 ]; do
  case "$1" in
    --wav)
      WAV_FILE="$2"
      shift 2
      ;;
    --mock)
      USE_MOCK=1
      shift
      ;;
    --preset)
      PRESET="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./ops/demo/replay-wav-showcase.sh [--wav FILE.wav] [--mock] [--preset 4b]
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
  echo "[wav-demo] Building release isr binary..."
  cargo build --release -p isr-cli
fi

TMP_WAV=""
cleanup() {
  if [ -n "${TMP_WAV}" ] && [ -f "${TMP_WAV}" ]; then
    rm -f "${TMP_WAV}"
  fi
}
trap cleanup EXIT INT TERM

if [ -z "${WAV_FILE}" ]; then
  # Prefer a real recorded mic WAV if available; otherwise synthesize a clean 16 kHz speech sample via macOS `say`.
  CANDIDATE="$(find "${HOME}/.local/share/isr/logs/wavs" -maxdepth 1 -type f -name '*_mic.wav' 2>/dev/null | head -n 1 || true)"
  if [ -n "${CANDIDATE}" ] && [ -f "${CANDIDATE}" ]; then
    WAV_FILE="${CANDIDATE}"
    echo "[wav-demo] Using existing real speech recording: ${WAV_FILE}"
  elif command -v say >/dev/null 2>&1 && command -v afconvert >/dev/null 2>&1; then
    TMP_AIFF="${TMPDIR:-/tmp}/isr-demo-speech-$$.aiff"
    TMP_WAV="${TMPDIR:-/tmp}/isr-demo-speech-$$.wav"
    say -o "${TMP_AIFF}" "Hey Jarvis, what time is it and how is the run on xbabe2 doing?"
    afconvert -f WAVE -d LEI16@16000 -c 1 "${TMP_AIFF}" "${TMP_WAV}"
    rm -f "${TMP_AIFF}"
    WAV_FILE="${TMP_WAV}"
    echo "[wav-demo] Synthesized 16 kHz mono speech sample: ${WAV_FILE}"
  else
    echo "[wav-demo] Error: pass --wav FILE.wav (16 kHz mono PCM WAV)" >&2
    exit 1
  fi
fi

BACKEND_ARGS=()
if [ "${USE_MOCK}" -eq 1 ]; then
  BACKEND_ARGS=(--fast-backend mock --teacher-provider mock)
elif curl -fsS "http://127.0.0.1:${ISR_FAST_PORT:-8080}/v1/models" >/dev/null 2>&1; then
  echo "[wav-demo] Detected live local MLX server on 127.0.0.1:${ISR_FAST_PORT:-8080}"
  BACKEND_ARGS=(--fast-backend openai-compat --fast-url "http://127.0.0.1:${ISR_FAST_PORT:-8080}/v1" --fast-model "${PRESET}")
else
  echo "[wav-demo] No local MLX server on :${ISR_FAST_PORT:-8080}; falling back to --fast-backend mock for ASR+TTS timing."
  BACKEND_ARGS=(--fast-backend mock --teacher-provider mock)
fi

echo ""
echo "=================================================================="
echo "  [1/2] Full Pipeline Benchmark (WAV -> JSR ASR -> LLM -> XSR TTS)"
echo "=================================================================="
"${ISR_BIN}" bench --wav "${WAV_FILE}" --no-audio "${BACKEND_ARGS[@]}"

echo ""
echo "=================================================================="
echo "  [2/2] Single-Clock M0-M8 E2E Speech-to-Speech Breakdown"
echo "=================================================================="
"${ISR_BIN}" bench-e2e --wav "${WAV_FILE}" --no-audio "${BACKEND_ARGS[@]}"
