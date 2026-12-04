#!/usr/bin/env bash
# Nightly fast-model LoRA fine-tuning script on Apple Silicon (`mlx_lm.lora`).
# Exports collected turns + Teacher ideal rewrites -> trains a LoRA adapter for voice & routing.
#
# Usage:
#   ./ops/train-mlx-lora.sh 4b
#   ./ops/train-mlx-lora.sh 2b --iters 300
set -euo pipefail

PRESET="${1:-4b}"
shift || true

case "${PRESET}" in
  4b|qwen3.5-4b) MODEL="mlx-community/Qwen3.5-4B-4bit" ;;
  2b|qwen3.5-2b) MODEL="mlx-community/Qwen3.5-2B-4bit" ;;
  1b|1.2b|lfm)   MODEL="mlx-community/LFM2.5-1.2B-Instruct-4bit" ;;
  *)             MODEL="${PRESET}" ;;
esac

EXPORT_DIR="${ISR_EXPORT_DIR:-./exports}"
ADAPTER_DIR="${ISR_ADAPTER_DIR:-./adapters/${PRESET}}"
ITERS="${ISR_LORA_ITERS:-200}"

echo "[isr-train] 1/2 Exporting Teacher-curated SFT & DPO dataset -> ${EXPORT_DIR}"
cargo run --release -p isr-cli -- export-dataset --out "${EXPORT_DIR}"

if [ ! -s "${EXPORT_DIR}/sft/train.jsonl" ]; then
  echo "[isr-train] No SFT training rows yet in ${EXPORT_DIR}/sft/train.jsonl. Have a few conversations with a Teacher provider enabled first!" >&2
  exit 1
fi

echo "[isr-train] 2/2 Running mlx_lm.lora on ${MODEL} (${ITERS} iters) -> ${ADAPTER_DIR}"
mkdir -p "${ADAPTER_DIR}"
python3 -m mlx_lm.lora \
  --model "${MODEL}" \
  --train \
  --data "${EXPORT_DIR}/sft" \
  --iters "${ITERS}" \
  --batch-size 2 \
  --num-layers 8 \
  --adapter-path "${ADAPTER_DIR}" \
  "$@"

echo ""
echo "[isr-train] Done! Serve your fine-tuned fast voice model with:"
echo "  ./ops/start-fast-llm-mac.sh ${PRESET} --adapter-path ${ADAPTER_DIR}"
