#!/usr/bin/env bash
# Launch an ultra-fast local Apple Silicon MLX OpenAI-compatible server for ISR.
#
# Usage:
#   ./ops/start-fast-llm-mac.sh 4b                          # Qwen3.5-4B-4bit (recommended default)
#   ./ops/start-fast-llm-mac.sh 2b                          # Qwen3.5-2B-4bit (faster on 16 GB Macs)
#   ./ops/start-fast-llm-mac.sh 1b                          # LFM2.5-1.2B-Instruct-4bit (max raw speed)
#   ./ops/start-fast-llm-mac.sh 4b --adapter-path ./adapters # Use nightly fine-tuned LoRA adapter
set -euo pipefail

PRESET="${1:-4b}"
shift || true

case "${PRESET}" in
  4b|qwen3.5-4b) MODEL="mlx-community/Qwen3.5-4B-4bit" ;;
  2b|qwen3.5-2b) MODEL="mlx-community/Qwen3.5-2B-4bit" ;;
  1b|1.2b|lfm)   MODEL="mlx-community/LFM2.5-1.2B-Instruct-4bit" ;;
  *)             MODEL="${PRESET}" ;;
esac

PORT="${ISR_FAST_PORT:-8080}"
HOST="${ISR_FAST_HOST:-127.0.0.1}"

echo "[isr-mlx] Starting mlx_lm.server on http://${HOST}:${PORT}/v1"
echo "[isr-mlx] Model: ${MODEL} (fast path sends enable_thinking=false)"
echo "[isr-mlx] Extra args: $*"

export PATH="${HOME}/.local/bin:/opt/homebrew/bin:${PATH}"

if command -v uvx >/dev/null 2>&1; then
  exec uvx --from mlx-lm mlx_lm.server --model "${MODEL}" --host "${HOST}" --port "${PORT}" "$@"
else
  exec python3 -m mlx_lm.server --model "${MODEL}" --host "${HOST}" --port "${PORT}" "$@"
fi
