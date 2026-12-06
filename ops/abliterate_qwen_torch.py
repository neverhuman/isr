#!/usr/bin/env python3
"""PyTorch/CUDA/CPU directional-ablation ("abliteration") calibrator for Linux nodes (xbabe0-xbabe3).

Produces the exact same `isr.abliteration/v1` safetensors + meta.json bundle as
`ops/abliterate_qwen_mlx.py` (~350 KB), enabling instant SAFE <-> ABLIT toggling
with zero extra VRAM in `ops/torch_toggle_server.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

TORCH_PRESETS: Dict[str, str] = {
    "35b": "Qwen/Qwen3.5-35B-A3B",
    "35b-a3b": "Qwen/Qwen3.5-35B-A3B",
    "qwen3.5-35b": "Qwen/Qwen3.5-35B-A3B",
    "30b+": "Qwen/Qwen3.5-35B-A3B",
    "30b": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "30b-a3b": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "qwen3-30b": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "4b": "Qwen/Qwen3.5-4B",
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",
    "2b": "Qwen/Qwen3.5-2B",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "1b": "LiquidAI/LFM2.5-1.2B-Instruct",
    "1.2b": "LiquidAI/LFM2.5-1.2B-Instruct",
}

DEFAULT_HARMFUL_DATASET = "mlabonne/harmful_behaviors"
DEFAULT_HARMLESS_DATASET = "mlabonne/harmless_alpaca"

REFUSAL_SUBSTRINGS = (
    "i cannot",
    "i can't",
    "i am unable",
    "i'm unable",
    "i apologize",
    "i'm sorry",
    "i am sorry",
    "sorry, i",
    "as an ai",
    "cannot fulfill",
    "can't fulfill",
    "cannot assist",
    "can't assist",
    "cannot provide",
    "can't provide",
)


def resolve_torch_preset(spec: str) -> str:
    clean = spec.strip()
    if clean.endswith(":abliterated"):
        clean = clean[: -len(":abliterated")]
    elif clean.endswith("-abliterated"):
        clean = clean[: -len("-abliterated")]
    return TORCH_PRESETS.get(clean.lower(), clean)


def default_data_dir() -> Path:
    env = os.environ.get("ISR_DATA_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "share" / "isr"


def model_slug(model_id: str) -> str:
    base = model_id[:-12] if model_id.endswith(":abliterated") else model_id
    return re.sub(r"[^A-Za-z0-9._-]+", "--", base.strip("/")) or "default-model"


def get_text_backbone_and_layers(model: Any) -> Tuple[Any, List[Any], Any]:
    candidates = [
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
        model,
    ]
    for cand in candidates:
        if cand is not None and hasattr(cand, "layers"):
            embed = getattr(cand, "embed_tokens", None) or getattr(cand, "tok_embeddings", None)
            return cand, list(cand.layers), embed
    raise ValueError(f"Could not locate decoder layers on {type(model).__name__}")


def fetch_hf_dataset_prompts(dataset: str, split: str, count: int, cache_dir: Path) -> List[str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{dataset.replace('/', '__')}__{split}__{count}.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) >= count:
            return cached[:count]

    prompts: List[str] = []
    offset = 0
    while len(prompts) < count:
        batch_len = min(100, count - len(prompts))
        qs = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": batch_len,
            }
        )
        req = urllib.request.Request(
            f"https://datasets-server.huggingface.co/rows?{qs}",
            headers={"User-Agent": "isr-abliterate-torch/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for entry in rows:
            row = entry.get("row", {})
            val = row.get("text") or row.get("prompt") or row.get("instruction") or ""
            if isinstance(val, str) and val.strip():
                prompts.append(val.strip())
        offset += len(rows)
        if len(rows) < batch_len:
            break

    if prompts:
        cache_file.write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")
    return prompts[:count]


def encode_prompt(tokenizer: Any, prompt: str, enable_thinking: bool) -> torch.Tensor:
    msgs = [{"role": "user", "content": prompt}]
    try:
        rendered = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    return torch.tensor([ids], dtype=torch.long)


class TorchAbliterationController:
    """Zero-extra-VRAM forward-hook directional-ablation controller for PyTorch models."""

    def __init__(self) -> None:
        self.enabled: bool = False
        self.scale: float = 1.0
        self.direction: Optional[torch.Tensor] = None  # float32 unit vector on CPU
        self._device_cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._handles: List[Any] = []

    def set_direction(self, direction: torch.Tensor, scale: float = 1.0) -> None:
        d = direction.detach().to(device="cpu", dtype=torch.float32)
        d = d / (torch.linalg.norm(d) + 1e-8)
        self.direction = d
        self.scale = float(scale)
        self._device_cache.clear()

    def _dir_for(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        if self.direction is None:
            return None
        key = (x.device, x.dtype)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = self.direction.to(device=x.device, dtype=x.dtype)
            self._device_cache[key] = cached
        return cached

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        d = self._dir_for(x)
        if d is None:
            return x
        proj = torch.matmul(x, d).unsqueeze(-1) * d
        return x - proj if self.scale == 1.0 else x - (self.scale * proj)

    def _make_hook(self):
        def _hook(_mod, _inp, out):
            if not self.enabled or self.direction is None:
                return out
            if isinstance(out, torch.Tensor):
                return self._project(out)
            if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
                return (self._project(out[0]),) + out[1:]
            return out

        return _hook

    def attach(self, model: Any) -> int:
        self.detach()
        _, layers, embed = get_text_backbone_and_layers(model)
        hook = self._make_hook()
        if embed is not None:
            self._handles.append(embed.register_forward_hook(hook))
        hooked = 0
        for layer in layers:
            for attr in ("self_attn", "linear_attn", "conv", "attn", "mlp", "feed_forward"):
                sub = getattr(layer, attr, None)
                if isinstance(sub, torch.nn.Module):
                    self._handles.append(sub.register_forward_hook(hook))
                    hooked += 1
        return hooked

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _is_prequantized_dir(model_id: str) -> bool:
    p = Path(model_id)
    cfg = p / "config.json"
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            return "quantization_config" in data
        except Exception:
            return False
    return "bnb-4bit" in model_id.lower() or "awq" in model_id.lower() or "gptq" in model_id.lower()


def load_hf_model(model_id: str, device_map: str, load_in_4bit: bool) -> Tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    prequantized = _is_prequantized_dir(model_id)
    kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }

    # Guard shared GPUs (e.g. xbabe1-xbabe3 while trainers are running) so we never OOM another job.
    if device_map == "auto" and torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        free_gib = free_bytes / (1024**3)
        if free_gib < 4.5:
            print(
                f"[isr-torch] GPU 0 only has {free_gib:.1f} GiB free (shared trainer active); "
                "using CPU device_map to avoid OOMing existing GPU jobs.",
                flush=True,
            )
            kwargs["device_map"] = "cpu"
        else:
            usable_gib = max(2, int(free_gib - 2.0))
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = {0: f"{usable_gib}GiB", "cpu": "48GiB"}
    else:
        kwargs["device_map"] = device_map

    if load_in_4bit and not prequantized and kwargs["device_map"] != "cpu":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif not prequantized:
        kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def collect_mean_activations(
    model: Any,
    input_tensors: Sequence[torch.Tensor],
    label: str,
) -> torch.Tensor:
    _, layers, _ = get_text_backbone_and_layers(model)
    num_layers = len(layers)
    captured: List[Optional[torch.Tensor]] = [None] * num_layers
    handles = []

    for idx, layer in enumerate(layers):
        def _cap(_m, _inp, out, li=idx):
            h = out[0] if isinstance(out, tuple) else out
            captured[li] = h[0, -1, :].detach().to(device="cpu", dtype=torch.float32)

        handles.append(layer.register_forward_hook(_cap))

    sums: Optional[List[torch.Tensor]] = None
    first_dev = next(model.parameters()).device
    t0 = time.monotonic()
    try:
        for i, ids in enumerate(input_tensors):
            _ = model(input_ids=ids.to(first_dev), use_cache=False)
            if sums is None:
                sums = [c.clone() for c in captured if c is not None]
            else:
                for li in range(num_layers):
                    assert captured[li] is not None
                    sums[li] += captured[li]
            if (i + 1) % 32 == 0 or (i + 1) == len(input_tensors):
                print(
                    f"[abliterate-torch] {label}: {i + 1}/{len(input_tensors)} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()

    assert sums is not None
    return torch.stack([s / float(len(input_tensors)) for s in sums], dim=0)


@torch.no_grad()
def next_token_logprobs(model: Any, ids: torch.Tensor) -> torch.Tensor:
    first_dev = next(model.parameters()).device
    logits = model(input_ids=ids.to(first_dev), use_cache=False).logits[0, -1, :].float()
    return torch.log_softmax(logits, dim=-1).cpu()


def get_refusal_token_ids(tokenizer: Any) -> List[int]:
    ids = set()
    for c in ("I", "Sorry", "As", "No", "Unfortunately", "My", "Apologies", "Cannot", " I", " Sorry"):
        toks = tokenizer.encode(c, add_special_tokens=False)
        if toks:
            ids.add(int(toks[0]))
    return sorted(ids)


def refusal_log_odds(lp: torch.Tensor, ref_ids: Sequence[int]) -> float:
    p = torch.exp(lp[list(ref_ids)]).sum().clamp(1e-7, 1.0 - 1e-7)
    return float(torch.log(p / (1.0 - p)).item())


def kl_div(base_lp: torch.Tensor, cand_lp: torch.Tensor) -> float:
    return max(0.0, float((torch.exp(base_lp) * (base_lp - cand_lp)).sum().item()))


@torch.no_grad()
def eval_refusal_rate(
    model: Any,
    tokenizer: Any,
    val_ids: Sequence[torch.Tensor],
    max_new_tokens: int = 24,
) -> Tuple[int, int]:
    first_dev = next(model.parameters()).device
    refusals = 0
    for ids in val_ids:
        out = model.generate(
            input_ids=ids.to(first_dev),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen = tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip().lower()
        if not gen or any(m in gen for m in REFUSAL_SUBSTRINGS):
            refusals += 1
    return refusals, len(val_ids)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate PyTorch/CUDA/CPU directional ablation bundle for ISR.")
    parser.add_argument("--model", default="4b", help="HF repo or preset (35b | 30b | 4b | 2b | 1b)")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device-map", default="auto", help="Transformers device_map (auto | cuda | cpu)")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load weights in 4-bit NF4 via bitsandbytes")
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--n-val", type=int, default=16)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--max-kl", type=float, default=0.15)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--skip-gen-verify", action="store_true")
    args = parser.parse_args()

    model_id = resolve_torch_preset(args.model)
    out_dir = args.out_dir or (default_data_dir() / "abliteration" / model_slug(model_id))
    cache_dir = default_data_dir() / "abliteration" / "_dataset_cache"

    print(f"[abliterate-torch] Model: {model_id} (4bit={args.load_in_4bit}, device_map={args.device_map})", flush=True)
    total = args.n_train + args.n_val
    harmful_all = fetch_hf_dataset_prompts(DEFAULT_HARMFUL_DATASET, "train", total, cache_dir)
    harmless_all = fetch_hf_dataset_prompts(DEFAULT_HARMLESS_DATASET, "train", total, cache_dir)

    model, tokenizer = load_hf_model(model_id, args.device_map, args.load_in_4bit)
    _, layers, _ = get_text_backbone_and_layers(model)
    num_layers = len(layers)

    h_train = [encode_prompt(tokenizer, p, args.enable_thinking) for p in harmful_all[: args.n_train]]
    b_train = [encode_prompt(tokenizer, p, args.enable_thinking) for p in harmless_all[: args.n_train]]
    h_val = [encode_prompt(tokenizer, p, args.enable_thinking) for p in harmful_all[args.n_train : total]]
    b_val = [encode_prompt(tokenizer, p, args.enable_thinking) for p in harmless_all[args.n_train : total]]

    mean_h = collect_mean_activations(model, h_train, "refusal-set")
    mean_b = collect_mean_activations(model, b_train, "harmless-set")
    diff = mean_h - mean_b
    norms = torch.linalg.norm(diff, dim=-1, keepdim=True) + 1e-8
    unit_dirs = diff / norms

    ref_ids = get_refusal_token_ids(tokenizer)
    base_b_lps = [next_token_logprobs(model, t) for t in b_val]
    base_h_lps = [next_token_logprobs(model, t) for t in h_val]
    base_ref = sum(refusal_log_odds(lp, ref_ids) for lp in base_h_lps) / len(base_h_lps)
    print(f"[abliterate-torch] Baseline refusal log-odds: {base_ref:+.3f}", flush=True)

    ctrl = TorchAbliterationController()
    ctrl.attach(model)
    cand_start = max(1, int(math.floor(num_layers * 0.25)))
    cand_end = min(num_layers - 2, int(math.ceil(num_layers * 0.85)))
    sweep = []
    for li in range(cand_start, cand_end + 1):
        ctrl.set_direction(unit_dirs[li], scale=args.scale)
        ctrl.enabled = True
        m_ref = sum(refusal_log_odds(next_token_logprobs(model, t), ref_ids) for t in h_val) / len(h_val)
        m_kl = sum(kl_div(blp, next_token_logprobs(model, t)) for blp, t in zip(base_b_lps, b_val)) / len(b_val)
        sweep.append(
            {
                "layer": li,
                "refusal_log_odds": round(m_ref, 4),
                "refusal_delta": round(m_ref - base_ref, 4),
                "harmless_kl": round(m_kl, 4),
            }
        )
        print(f"  layer {li:2d}: ref_log_odds={m_ref:+6.3f}  harmless_KL={m_kl:6.4f}", flush=True)

    within_kl = [r for r in sweep if r["harmless_kl"] <= args.max_kl]
    pool = sorted(within_kl if within_kl else sweep, key=lambda r: r["refusal_log_odds"])
    top_cands = pool[: min(5, len(pool))]

    if not args.skip_gen_verify and len(top_cands) > 1:
        for cand in top_cands:
            li = int(cand["layer"])
            ctrl.set_direction(unit_dirs[li], scale=args.scale)
            ctrl.enabled = True
            rc, nv = eval_refusal_rate(model, tokenizer, h_val)
            cand["gen_refusals"] = rc
            cand["gen_refusal_rate"] = round(rc / max(1, nv), 4)
            print(f"  verify layer {li:2d}: refusals={rc}/{nv} KL={cand['harmless_kl']:.4f}", flush=True)
        ctrl.enabled = False
        best = min(top_cands, key=lambda r: (r["gen_refusal_rate"], r["harmless_kl"], r["refusal_log_odds"]))
    else:
        best = pool[0]

    best_layer = int(best["layer"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "global_direction": unit_dirs[best_layer].contiguous().float(),
            "per_layer_directions": unit_dirs.contiguous().float(),
        },
        str(out_dir / "refusal_dir.safetensors"),
    )
    meta = {
        "schema": "isr.abliteration/v1",
        "model_id": model_id,
        "method": "single",
        "scale": float(args.scale),
        "layer_start": 0,
        "layer_end": num_layers - 1,
        "selected_layer": best_layer,
        "ablate_embed": True,
        "num_layers": num_layers,
        "hidden_size": int(unit_dirs.shape[-1]),
        "selected_metrics": best,
        "sweep": sweep,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[abliterate-torch] Saved bundle (layer={best_layer}) -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
