# Python Runtime Boundary Exception (`python/isr_forge/`)

- **Date:** 2026-12-05
- **Review By:** 2027-06-05
- **Jankurai Rule:** `HLT-005-PYTHON-PRODUCT-TRUTH`, `HLT-028-BOUNDARY-EVIDENCE-GAP`
- **Scope:** Offline LoRA SFT / DPO weight training (`mlx_lm.lora` on Apple Silicon; `TRL`/`PEFT` on Linux CUDA) reading immutable `isr-forge` snapshot manifests and emitting `train_receipt.json`.
- **Hard Invariants:**
  1. Zero Python executes on live audio, ASR, TTS, floor, MCP, or tool-execution paths.
  2. Python never scores promotion gates `G1–G7` or mutates `adapters/ACTIVE`; Rust (`isr-forge`) verifies receipts and gates every promotion.
