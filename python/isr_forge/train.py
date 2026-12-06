"""Offline Forge SFT/DPO trainer launcher (quarantined under python/isr_forge/EXCEPTION.md)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="ISR Forge offline LoRA trainer")
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", default="mlx-community/Qwen3.5-4B-4bit")
    parser.add_argument("--objective", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest_path = args.snapshot / "MANIFEST.json"
    if not manifest_path.is_file():
        print(f"error: missing snapshot manifest {manifest_path}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--model",
        args.base,
        "--train",
        "--data",
        str(args.snapshot),
        "--iters",
        str(args.iters),
        "--adapter-path",
        str(args.out),
    ]
    if not args.dry_run:
        subprocess.run(cmd, check=True)

    receipt = {
        "schema": "isr.train-receipt/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": args.base,
        "objective": args.objective,
        "iters": args.iters,
        "dry_run": args.dry_run,
        "snapshot_manifest_sha256": sha256_file(manifest_path),
        "command": cmd,
    }
    (args.out / "train_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
