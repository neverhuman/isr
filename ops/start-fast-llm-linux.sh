#!/usr/bin/env bash
# Launch a fast local Linux OpenAI-compatible server (llama-server or vLLM) on port 8080.
#
# Usage:
#   ./ops/start-fast-llm-linux.sh /path/to/Qwen3.5-4B-Q4_K_M.gguf
#   VLLM_MODEL=Qwen/Qwen3.5-4B ./ops/start-fast-llm-linux.sh
set -euo pipefail

PORT="${ISR_FAST_PORT:-8080}"
HOST="${ISR_FAST_HOST:-127.0.0.1}"

if [ -n "${1:-}" ] && command -v llama-server >/dev/null 2>&1; then
  MODEL_PATH="$1"
  shift
  echo "[isr-linux] Starting llama-server on http://${HOST}:${PORT}/v1 (${MODEL_PATH})"
  exec llama-server -m "${MODEL_PATH}" --host "${HOST}" --port "${PORT}" -ngl 99 -c 4096 "$@"
elif command -v vllm >/dev/null 2>&1; then
  MODEL="${VLLM_MODEL:-Qwen/Qwen3.5-4B}"
  echo "[isr-linux] Starting vLLM on http://${HOST}:${PORT}/v1 (${MODEL})"
  exec vllm serve "${MODEL}" --host "${HOST}" --port "${PORT}" --max-model-len 4096 "$@"
else
  echo "Install llama-server (llama.cpp) or vllm, or run ISR with --fast-backend mock for testing." >&2
  exit 1
fi
