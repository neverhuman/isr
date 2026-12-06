#!/usr/bin/env bash
# Calibrate a zero-extra-VRAM PyTorch/CUDA/CPU directional-ablation bundle on Linux (xbabe0-xbabe3).
#
# Usage:
#   ./ops/abliterate-linux.sh 4b
#   ./ops/abliterate-linux.sh 35b --load-in-4bit
#   ./ops/abliterate-linux.sh 30b --load-in-4bit
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
PRESET="${1:-4b}"
shift || true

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

if [ -x "${HOME}/.local/share/isr-venv/bin/python" ]; then
  exec "${HOME}/.local/share/isr-venv/bin/python" "${REPO_ROOT}/ops/abliterate_qwen_torch.py" --model "${PRESET}" "$@"
elif command -v uv >/dev/null 2>&1; then
  exec uv run --with torch --with transformers --with accelerate --with safetensors --with bitsandbytes \
    python "${REPO_ROOT}/ops/abliterate_qwen_torch.py" --model "${PRESET}" "$@"
else
  exec python3 "${REPO_ROOT}/ops/abliterate_qwen_torch.py" --model "${PRESET}" "$@"
fi
