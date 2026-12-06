#!/usr/bin/env bash
# Launch an ultra-fast local Apple Silicon MLX OpenAI-compatible server for ISR
# with instant live Standard (SAFE) <-> Abliterated (ABLIT) toggle support.
#
# Usage:
#   ./ops/start-fast-llm-mac.sh 35b                         # Qwen3.5-35B-A3B-4bit (35B MoE, 3B active, ~19 GB)
#   ./ops/start-fast-llm-mac.sh 30b                         # Qwen3-30B-A3B-Instruct-2507-4bit (30B MoE, 3B active, ~16 GB)
#   ./ops/start-fast-llm-mac.sh 4b                          # Qwen3.5-4B-4bit (recommended lightweight default)
#   ./ops/start-fast-llm-mac.sh 2b                          # Qwen3.5-2B-4bit (faster on 16 GB Macs)
#   ./ops/start-fast-llm-mac.sh 1b                          # LFM2.5-1.2B-Instruct-4bit (max raw speed)
#   ./ops/start-fast-llm-mac.sh 4b --adapter-path ./adapters # Use nightly fine-tuned LoRA adapter
#   ./ops/start-fast-llm-mac.sh 4b --abliterated-model PATH  # Serve explicit Heretic MLX checkpoint for :abliterated
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
PRESET="${1:-4b}"
shift || true

BASE_PRESET="${PRESET%:abliterated}"
BASE_PRESET="${BASE_PRESET%-abliterated}"

DATA_DIR="${ISR_DATA_DIR:-${HOME}/.local/share/isr}"
case "${BASE_PRESET}" in
  35b|35b-a3b|qwen3.5-35b|qwen35b|30b+)
    if [ -f "${DATA_DIR}/models/Qwen3.5-35B-A3B-4bit/config.json" ]; then
      MODEL="${DATA_DIR}/models/Qwen3.5-35B-A3B-4bit"
    else
      MODEL="mlx-community/Qwen3.5-35B-A3B-4bit"
    fi
    ;;
  30b|30b-a3b|qwen3-30b|qwen30b)        MODEL="mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit" ;;
  4b|qwen3.5-4b)                        MODEL="mlx-community/Qwen3.5-4B-4bit" ;;
  2b|qwen3.5-2b)                        MODEL="mlx-community/Qwen3.5-2B-4bit" ;;
  1b|1.2b|lfm)                          MODEL="mlx-community/LFM2.5-1.2B-Instruct-4bit" ;;
  *)                                    MODEL="${BASE_PRESET}" ;;
esac

PORT="${ISR_FAST_PORT:-8080}"
HOST="${ISR_FAST_HOST:-127.0.0.1}"

EXTRA_ARGS=()
if [ -n "${ISR_ABLITERATED_MODEL:-}" ]; then
  EXTRA_ARGS+=(--abliterated-model "${ISR_ABLITERATED_MODEL}")
fi
if [ -n "${ISR_ABLITERATION_DIR:-}" ]; then
  EXTRA_ARGS+=(--abliteration-dir "${ISR_ABLITERATION_DIR}")
fi

echo "[isr-mlx] Starting toggleable MLX server on http://${HOST}:${PORT}/v1"
echo "[isr-mlx] Standard    : ${MODEL} (safeties ON)"
echo "[isr-mlx] Abliterated : ${MODEL}:abliterated (safeties OFF; press 'a' in ISR TUI to toggle)"
echo "[isr-mlx] Extra args  : ${EXTRA_ARGS[*]:-} $*"

export PATH="${HOME}/.local/bin:/opt/homebrew/bin:${PATH}"

if command -v uvx >/dev/null 2>&1; then
  exec uvx --from mlx-lm python "${REPO_ROOT}/ops/mlx_toggle_server.py" \
    --model "${MODEL}" --host "${HOST}" --port "${PORT}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@"
else
  exec python3 "${REPO_ROOT}/ops/mlx_toggle_server.py" \
    --model "${MODEL}" --host "${HOST}" --port "${PORT}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@"
fi
