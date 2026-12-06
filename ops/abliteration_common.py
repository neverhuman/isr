"""Shared MLX directional-ablation (abliteration) primitives for ISR.

Implements runtime residual-write orthogonalization (mathematically equivalent to
Arditi et al., 2024 weight orthogonalization, without 4-bit dequant/requant loss
and with zero extra model RAM when toggling between Standard and Abliterated).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

PRESET_MODELS: Dict[str, str] = {
    "35b": "mlx-community/Qwen3.5-35B-A3B-4bit",
    "35b-a3b": "mlx-community/Qwen3.5-35B-A3B-4bit",
    "qwen3.5-35b": "mlx-community/Qwen3.5-35B-A3B-4bit",
    "qwen35b": "mlx-community/Qwen3.5-35B-A3B-4bit",
    "30b+": "mlx-community/Qwen3.5-35B-A3B-4bit",
    "30b": "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
    "30b-a3b": "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
    "qwen3-30b": "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
    "qwen30b": "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
    "4b": "mlx-community/Qwen3.5-4B-4bit",
    "qwen3.5-4b": "mlx-community/Qwen3.5-4B-4bit",
    "qwen4b": "mlx-community/Qwen3.5-4B-4bit",
    "2b": "mlx-community/Qwen3.5-2B-4bit",
    "qwen3.5-2b": "mlx-community/Qwen3.5-2B-4bit",
    "qwen2b": "mlx-community/Qwen3.5-2B-4bit",
    "1b": "mlx-community/LFM2.5-1.2B-Instruct-4bit",
    "1.2b": "mlx-community/LFM2.5-1.2B-Instruct-4bit",
    "lfm": "mlx-community/LFM2.5-1.2B-Instruct-4bit",
    "lfm2.5": "mlx-community/LFM2.5-1.2B-Instruct-4bit",
}

ABLITERATED_SUFFIX = ":abliterated"
WEIGHTS_FILENAME = "refusal_dir.safetensors"
META_FILENAME = "meta.json"


def resolve_model_preset(spec: str) -> str:
    """Resolve ISR shorthand presets (35b, 30b, 4b, 2b, 1b) to local paths or full MLX model IDs."""
    key = spec.strip()
    low = key.lower()
    if low in ("35b", "35b-a3b", "qwen3.5-35b", "qwen35b", "30b+"):
        local_35b = default_data_dir() / "models" / "Qwen3.5-35B-A3B-4bit"
        if (local_35b / "config.json").is_file():
            return str(local_35b)
    if low in PRESET_MODELS:
        return PRESET_MODELS[low]
    return key


def strip_abliterated_suffix(model_id: str) -> Tuple[str, bool]:
    """Return `(base_model_id, is_abliterated)` for a requested model string."""
    if model_id.endswith(ABLITERATED_SUFFIX):
        return model_id[: -len(ABLITERATED_SUFFIX)], True
    return model_id, False


def default_data_dir() -> Path:
    env = os.environ.get("ISR_DATA_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "share" / "isr"


def model_slug(model_id: str) -> str:
    base, _ = strip_abliterated_suffix(model_id)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "--", base.strip("/"))
    return cleaned or "default-model"


def abliteration_dir_for_model(
    model_id: str,
    explicit_dir: Optional[str | Path] = None,
) -> Path:
    if explicit_dir:
        return Path(explicit_dir).expanduser()
    return default_data_dir() / "abliteration" / model_slug(model_id)


def find_abliteration_bundle(
    model_id: str,
    explicit_dir: Optional[str | Path] = None,
) -> Optional[Path]:
    """Locate an existing abliteration bundle directory containing refusal_dir.safetensors."""
    cand = abliteration_dir_for_model(model_id, explicit_dir)
    if (cand / WEIGHTS_FILENAME).is_file():
        return cand
    return None


def get_text_backbone(model: Any) -> Any:
    """Return the underlying text transformer module containing embed_tokens and layers."""
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise ValueError(f"Unsupported MLX model architecture: {type(model).__name__}")


def get_decoder_layers(model: Any) -> List[Any]:
    backbone = get_text_backbone(model)
    if hasattr(backbone, "layers"):
        return list(backbone.layers)
    if hasattr(model, "layers"):
        return list(model.layers)
    raise ValueError(f"Could not find decoder layers on {type(model).__name__}")


def get_embed_tokens(model: Any) -> Any:
    backbone = get_text_backbone(model)
    if hasattr(backbone, "embed_tokens"):
        return backbone.embed_tokens
    if hasattr(backbone, "tok_embeddings"):
        return backbone.tok_embeddings
    raise ValueError(f"Could not find embedding layer on {type(backbone).__name__}")


def project_out_direction(
    x: mx.array,
    direction: mx.array,
    scale: float = 1.0,
) -> mx.array:
    """Project out unit vector `direction` from the last dimension of `x`."""
    d = direction.astype(x.dtype)
    proj = mx.matmul(x, d)[..., None] * d
    if scale == 1.0:
        return x - proj
    return x - (mx.array(scale, dtype=x.dtype) * proj)


@dataclass
class AbliterationBundle:
    """Loaded refusal direction bundle ready to attach to an MLX model."""

    model_id: str
    method: str  # "single" or "per_layer"
    scale: float
    layer_start: int
    layer_end: int
    selected_layer: int
    global_direction: Optional[mx.array]  # shape (hidden_size,)
    per_layer_directions: Optional[mx.array]  # shape (num_layers, hidden_size)
    ablate_embed: bool
    meta: Dict[str, Any]

    def direction_for_layer(self, layer_idx: int) -> Optional[mx.array]:
        if layer_idx < self.layer_start or layer_idx > self.layer_end:
            return None
        if self.method == "per_layer" and self.per_layer_directions is not None:
            if 0 <= layer_idx < self.per_layer_directions.shape[0]:
                return self.per_layer_directions[layer_idx]
        return self.global_direction

    def direction_for_embed(self) -> Optional[mx.array]:
        if not self.ablate_embed:
            return None
        return self.global_direction


def save_bundle(
    out_dir: Path,
    *,
    model_id: str,
    method: str,
    scale: float,
    layer_start: int,
    layer_end: int,
    selected_layer: int,
    global_direction: mx.array,
    per_layer_directions: Optional[mx.array] = None,
    ablate_embed: bool = True,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, mx.array] = {
        "global_direction": global_direction.astype(mx.float32),
    }
    if per_layer_directions is not None:
        tensors["per_layer_directions"] = per_layer_directions.astype(mx.float32)
    mx.save_safetensors(str(out_dir / WEIGHTS_FILENAME), tensors)

    meta: Dict[str, Any] = {
        "schema": "isr.abliteration/v1",
        "model_id": model_id,
        "method": method,
        "scale": float(scale),
        "layer_start": int(layer_start),
        "layer_end": int(layer_end),
        "selected_layer": int(selected_layer),
        "ablate_embed": bool(ablate_embed),
        "hidden_size": int(global_direction.shape[-1]),
    }
    if extra_meta:
        meta.update(extra_meta)
    (out_dir / META_FILENAME).write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_dir


def load_bundle(bundle_dir: Path) -> AbliterationBundle:
    weights_path = bundle_dir / WEIGHTS_FILENAME
    meta_path = bundle_dir / META_FILENAME
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing abliteration weights: {weights_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing abliteration metadata: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tensors = mx.load(str(weights_path))
    global_dir = tensors.get("global_direction")
    per_layer = tensors.get("per_layer_directions")
    if global_dir is not None:
        global_dir = global_dir.astype(mx.float32)
        global_dir = global_dir / (mx.linalg.norm(global_dir) + 1e-8)
    if per_layer is not None:
        per_layer = per_layer.astype(mx.float32)
        norms = mx.linalg.norm(per_layer, axis=-1, keepdims=True) + 1e-8
        per_layer = per_layer / norms

    return AbliterationBundle(
        model_id=meta["model_id"],
        method=meta.get("method", "single"),
        scale=float(meta.get("scale", 1.0)),
        layer_start=int(meta.get("layer_start", 0)),
        layer_end=int(meta.get("layer_end", 10_000)),
        selected_layer=int(meta.get("selected_layer", 0)),
        global_direction=global_dir,
        per_layer_directions=per_layer,
        ablate_embed=bool(meta.get("ablate_embed", True)),
        meta=meta,
    )


_WRAPPED_CLASSES: Dict[type, type] = {}


def _wrap_module_output(
    module: nn.Module,
    controller: "AbliterationController",
    direction_key: Tuple[str, int],
) -> None:
    """Attach a zero-overhead toggleable output-projection hook to an MLX nn.Module.

    Preserves isinstance(), parameters(), and all attributes (e.g. layer.is_linear,
    make_cache, BatchGenerator) without replacing the module object itself.
    """
    orig_cls = module.__class__
    if not getattr(orig_cls, "_isr_abliteration_wrapped", False):
        wrapped_cls = _WRAPPED_CLASSES.get(orig_cls)
        if wrapped_cls is None:

            class _AbliteratedModule(orig_cls):  # type: ignore[valid-type, misc]
                _isr_abliteration_wrapped = True

                def __call__(self, *args, **kwargs):
                    out = super().__call__(*args, **kwargs)
                    ctrl = self.__dict__.get("_isr_ablit_ctrl")
                    if ctrl is not None and ctrl.enabled:
                        key = self.__dict__.get("_isr_ablit_key")
                        direction = ctrl.get_direction(key)
                        if direction is not None:
                            if isinstance(out, mx.array):
                                return project_out_direction(out, direction, ctrl.scale)
                            if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], mx.array):
                                return (project_out_direction(out[0], direction, ctrl.scale),) + out[1:]
                    return out

            _AbliteratedModule.__name__ = f"Abliterated{orig_cls.__name__}"
            _WRAPPED_CLASSES[orig_cls] = _AbliteratedModule
            wrapped_cls = _AbliteratedModule
        module.__class__ = wrapped_cls

    # Store directly in __dict__ so MLX nn.Module.__setattr__ does NOT register
    # them as trainable/serialized parameters or child modules.
    module.__dict__["_isr_ablit_ctrl"] = controller
    module.__dict__["_isr_ablit_key"] = direction_key


class AbliterationController:
    """Runtime controller toggling directional ablation ON/OFF on a loaded MLX model."""

    def __init__(self, bundle: Optional[AbliterationBundle] = None):
        self.enabled: bool = False
        self.scale: float = 1.0
        self._directions: Dict[Tuple[str, int], mx.array] = {}
        self._attached_model_id: Optional[int] = None
        if bundle is not None:
            self.set_bundle(bundle)

    def set_bundle(self, bundle: AbliterationBundle, num_layers: Optional[int] = None) -> None:
        self.scale = bundle.scale
        self._directions.clear()
        embed_d = bundle.direction_for_embed()
        if embed_d is not None:
            self._directions[("embed", -1)] = embed_d
        n = num_layers if num_layers is not None else max(bundle.layer_end + 1, 128)
        for idx in range(n):
            d = bundle.direction_for_layer(idx)
            if d is not None:
                self._directions[("layer", idx)] = d

    def set_single_direction(
        self,
        direction: mx.array,
        num_layers: int,
        *,
        scale: float = 1.0,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        ablate_embed: bool = True,
    ) -> None:
        d = direction.astype(mx.float32)
        d = d / (mx.linalg.norm(d) + 1e-8)
        self.scale = scale
        self._directions.clear()
        if ablate_embed:
            self._directions[("embed", -1)] = d
        end = (num_layers - 1) if layer_end is None else min(layer_end, num_layers - 1)
        for idx in range(max(0, layer_start), end + 1):
            self._directions[("layer", idx)] = d

    def get_direction(self, key: Optional[Tuple[str, int]]) -> Optional[mx.array]:
        if key is None:
            return None
        return self._directions.get(key)

    def attach(self, model: Any) -> int:
        """Attach toggleable directional-ablation hooks to embed_tokens + every layer's write blocks."""
        layers = get_decoder_layers(model)
        embed = get_embed_tokens(model)
        _wrap_module_output(embed, self, ("embed", -1))

        hooked = 0
        for idx, layer in enumerate(layers):
            key = ("layer", idx)
            # Attention / linear-attention / conv residual write module
            for attr in ("self_attn", "linear_attn", "conv", "attn"):
                sub = getattr(layer, attr, None)
                if isinstance(sub, nn.Module):
                    _wrap_module_output(sub, self, key)
                    hooked += 1
            # MLP / MoE residual write module
            for attr in ("mlp", "feed_forward"):
                sub = getattr(layer, attr, None)
                if isinstance(sub, nn.Module):
                    _wrap_module_output(sub, self, key)
                    hooked += 1

        self._attached_model_id = id(model)
        return hooked
