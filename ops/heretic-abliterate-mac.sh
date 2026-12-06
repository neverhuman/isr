#!/usr/bin/env bash
# Optional weight-level Heretic 2.0 (ARA) abliteration pipeline -> MLX 4-bit checkpoint
# for ISR's Standard <-> Abliterated (`a`) live toggle.
#
# Modes:
#   ./ops/heretic-abliterate-mac.sh --from-prebuilt
#       Converts the existing Heretic 2.0 ARA build (`saidutta69/Qwen3.5-4B-heretic`,
#       13/100 refusals @ 0.0081 KL) directly to MLX 4-bit (~15 GB free disk needed temporarily).
#
#   ./ops/heretic-abliterate-mac.sh --run-heretic [extra heretic args...]
#       Runs `heretic Qwen/Qwen3.5-4B` locally on Apple Silicon MPS, saves the merged
#       BF16 checkpoint, and quantizes it to MLX 4-bit (~20 GB free disk needed).
#
# Note: If disk space is tight (<15 GB free), use `./ops/abliterate-mac.sh 4b` instead —
# it calibrates a ~350 KB runtime MLX directional-ablation bundle on the already-cached
# `Qwen3.5-4B-4bit` model with 0 extra RAM and 0 ms toggle latency.
set -euo pipefail

export PATH="${HOME}/.local/bin:/opt/homebrew/bin:${PATH}"

MODE="${1:---from-prebuilt}"
if [ $# -ge 1 ]; then
  shift
fi

DATA_DIR="${ISR_DATA_DIR:-${HOME}/.local/share/isr}"
TARGET_SLUG="mlx-community--Qwen3.5-4B-4bit"
MLX_OUT="${DATA_DIR}/abliterated-models/${TARGET_SLUG}"
WORK_DIR="${DATA_DIR}/heretic-work/Qwen3.5-4B-heretic-bf16"

# Preflight disk check (require >= 14 GB free for BF16 download + MLX 4-bit output).
AVAIL_KB="$(df -k "${HOME}" | awk 'NR==2 {print $4}')"
AVAIL_GB="$((AVAIL_KB / 1024 / 1024))"
if [ "${AVAIL_GB}" -lt 14 ]; then
  echo "[heretic-mac] ERROR: Only ~${AVAIL_GB} GB free on disk; Heretic BF16 weights + MLX 4-bit export require >= 14 GB free." >&2
  echo "[heretic-mac] Tip  : Free disk space first, or use the ~350 KB zero-extra-RAM runtime abliterator:" >&2
  echo "                     ./ops/abliterate-mac.sh 4b" >&2
  exit 1
fi

mkdir -p "$(dirname "${MLX_OUT}")"

case "${MODE}" in
  --from-prebuilt)
    HF_SRC="${ISR_HERETIC_PREBUILT:-saidutta69/Qwen3.5-4B-heretic}"
    echo "[heretic-mac] Quantizing prebuilt Heretic 2.0 ARA model ${HF_SRC} -> MLX 4-bit: ${MLX_OUT}"
    rm -rf "${MLX_OUT}"
    uvx --from mlx-lm mlx_lm.convert \
      --hf-path "${HF_SRC}" \
      --mlx-path "${MLX_OUT}" \
      -q --q-bits 4 --q-group-size 64
    ;;
  --run-heretic)
    echo "[heretic-mac] Running Heretic 2.0 on Qwen/Qwen3.5-4B (MPS) -> ${WORK_DIR}"
    mkdir -p "$(dirname "${WORK_DIR}")"
    uvx --from heretic-llm heretic \
      --model "Qwen/Qwen3.5-4B" \
      --export-strategy MERGE \
      --model-action save \
      --save-directory "${WORK_DIR}" \
      "$@"
    echo "[heretic-mac] Quantizing Heretic output -> MLX 4-bit: ${MLX_OUT}"
    rm -rf "${MLX_OUT}"
    uvx --from mlx-lm mlx_lm.convert \
      --hf-path "${WORK_DIR}" \
      --mlx-path "${MLX_OUT}" \
      -q --q-bits 4 --q-group-size 64
    ;;
  *)
    echo "Usage: $0 [--from-prebuilt | --run-heretic [extra heretic args...]]" >&2
    exit 2
    ;;
esac

echo "[heretic-mac] Done! MLX 4-bit Heretic checkpoint saved to: ${MLX_OUT}"
echo "[heretic-mac] Start ISR normally (./ops/launch-mac.sh 4b) and press 'a' to toggle SAFE <-> ABLIT."
