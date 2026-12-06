#!/usr/bin/env bash
# Calibrate a zero-extra-RAM runtime directional-ablation ("abliteration") vector
# for the local Apple Silicon MLX model used by ISR.
#
# Usage:
#   ./ops/abliterate-mac.sh                 # defaults to Qwen3.5-4B-4bit (preset 4b)
#   ./ops/abliterate-mac.sh 35b             # Qwen3.5-35B-A3B-4bit (35B MoE, 3B active, ~19 GB)
#   ./ops/abliterate-mac.sh 30b             # Qwen3-30B-A3B-Instruct-2507-4bit (30B MoE, 3B active, ~16 GB)
#   ./ops/abliterate-mac.sh 2b              # Qwen3.5-2B-4bit
#   ./ops/abliterate-mac.sh 4b --scale 1.0  # pass extra options to abliterate_qwen_mlx.py
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
PRESET="${1:-4b}"
shift || true

export PATH="${HOME}/.local/bin:/opt/homebrew/bin:${PATH}"

if command -v uvx >/dev/null 2>&1; then
  exec uvx --from mlx-lm python "${REPO_ROOT}/ops/abliterate_qwen_mlx.py" --model "${PRESET}" "$@"
else
  exec python3 "${REPO_ROOT}/ops/abliterate_qwen_mlx.py" --model "${PRESET}" "$@"
fi
