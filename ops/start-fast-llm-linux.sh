#!/usr/bin/env bash
# Launch a fast Linux OpenAI-compatible + WebSocket toggleable server (xbabe0-xbabe3).
#
# Usage:
#   ./ops/start-fast-llm-linux.sh 4b                         # Toggleable PyTorch/CUDA/CPU HTTP+WS server
#   ./ops/start-fast-llm-linux.sh 35b --load-in-4bit         # Qwen3.5-35B-A3B 4-bit toggleable HTTP+WS server
#   ./ops/start-fast-llm-linux.sh /path/to/model.gguf        # llama-server + WebSocket bridge
#   VLLM_MODEL=Qwen/Qwen3.5-4B ./ops/start-fast-llm-linux.sh # vLLM + WebSocket bridge
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
PORT="${ISR_FAST_PORT:-8080}"
WS_PORT="${ISR_FAST_WS_PORT:-$((PORT + 1))}"
HOST="${ISR_FAST_HOST:-127.0.0.1}"

export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"

# Keep large HF/data files off small root partitions on xbabe1-xbabe3.
if [ -d "/mnt/xbabe3-external" ] && [ -w "/mnt/xbabe3-external" ]; then
  export HF_HOME="${HF_HOME:-/mnt/xbabe3-external/isr/hf-cache}"
  export ISR_DATA_DIR="${ISR_DATA_DIR:-/mnt/xbabe3-external/isr/data}"
elif [ -d "/mnt/jope-build-native" ] && [ -w "/mnt/jope-build-native" ]; then
  export HF_HOME="${HF_HOME:-/mnt/jope-build-native/isr/hf-cache}"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-/mnt/jope-build-native/isr/uv-cache}"
elif [ -d "/mnt/jope-archive" ] && [ -w "/mnt/jope-archive" ]; then
  export HF_HOME="${HF_HOME:-/mnt/jope-archive/isr/hf-cache}"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-/mnt/jope-archive/isr/uv-cache}"
fi

if [ -n "${1:-}" ] && [ -f "${1}" ] && command -v llama-server >/dev/null 2>&1; then
  MODEL_PATH="$1"
  shift
  echo "[isr-linux] Starting llama-server on http://${HOST}:${PORT}/v1 + ws://${HOST}:${WS_PORT}/v1/ws (${MODEL_PATH})"
  python3 "${REPO_ROOT}/ops/ws_server_common.py" --host "${HOST}" --port "${WS_PORT}" --upstream "http://127.0.0.1:${PORT}/v1" &
  WS_PID=$!
  trap 'kill "${WS_PID}" 2>/dev/null || true' EXIT INT TERM
  exec llama-server -m "${MODEL_PATH}" --host "${HOST}" --port "${PORT}" -ngl 99 -c 4096 "$@"
elif [ -n "${VLLM_MODEL:-}" ] && command -v vllm >/dev/null 2>&1; then
  echo "[isr-linux] Starting vLLM on http://${HOST}:${PORT}/v1 + ws://${HOST}:${WS_PORT}/v1/ws (${VLLM_MODEL})"
  python3 "${REPO_ROOT}/ops/ws_server_common.py" --host "${HOST}" --port "${WS_PORT}" --upstream "http://127.0.0.1:${PORT}/v1" &
  WS_PID=$!
  trap 'kill "${WS_PID}" 2>/dev/null || true' EXIT INT TERM
  exec vllm serve "${VLLM_MODEL}" --host "${HOST}" --port "${PORT}" --max-model-len 4096 "$@"
else
  PRESET="${1:-4b}"
  if [ $# -ge 1 ]; then
    shift
  fi
  echo "[isr-linux] Starting toggleable PyTorch server on http://${HOST}:${PORT}/v1 + ws://${HOST}:${WS_PORT}/v1/ws (preset=${PRESET})"
  if [ -x "${HOME}/.local/share/isr-venv/bin/python" ]; then
    exec "${HOME}/.local/share/isr-venv/bin/python" "${REPO_ROOT}/ops/torch_toggle_server.py" \
      --model "${PRESET}" --host "${HOST}" --port "${PORT}" --ws-port "${WS_PORT}" "$@"
  elif command -v uv >/dev/null 2>&1; then
    exec uv run --with torch --with transformers --with accelerate --with safetensors --with bitsandbytes \
      python "${REPO_ROOT}/ops/torch_toggle_server.py" \
      --model "${PRESET}" --host "${HOST}" --port "${PORT}" --ws-port "${WS_PORT}" "$@"
  else
    exec python3 "${REPO_ROOT}/ops/torch_toggle_server.py" \
      --model "${PRESET}" --host "${HOST}" --port "${PORT}" --ws-port "${WS_PORT}" "$@"
  fi
fi
