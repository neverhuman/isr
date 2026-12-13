#!/usr/bin/env python3
"""Drop-in toggleable MLX OpenAI-compatible server for ISR.

Wraps `mlx_lm.server` so a SINGLE loaded MLX model in unified memory serves BOTH:
  - <model>              (standard, safeties ON)
  - <model>:abliterated  (runtime directional ablation ON, safeties OFF)

Switching between standard and abliterated happens in <0.1 ms with:
  - Zero extra model RAM (single set of weights loaded)
  - Zero reload stall
  - Separate LRUPromptCache keys so KV/SSM caches never bleed across modes
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from pathlib import Path
from typing import Optional

from mlx_lm.server import (
    APIHandler,
    DEFAULT_QUANTIZED_KV_START,
    LRUPromptCache,
    ModelProvider,
    ResponseGenerator,
    ThreadingHTTPServer,
    _parse_size,
    _run_http_server,
    maybe_set_recommended_wired_limit,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from abliteration_common import (  # noqa: E402
    ABLITERATED_SUFFIX,
    AbliterationBundle,
    AbliterationController,
    default_data_dir,
    find_abliteration_bundle,
    get_decoder_layers,
    load_bundle,
    model_slug,
    resolve_model_preset,
    strip_abliterated_suffix,
)
from ws_server_common import start_ws_bridge_thread  # noqa: E402


def find_abliterated_checkpoint(
    base_model_id: str,
    explicit_model: Optional[str] = None,
) -> Optional[str]:
    """Return an explicit or locally converted Heretic/abliterated MLX checkpoint if present."""
    if explicit_model:
        return resolve_model_preset(explicit_model)
    cand = default_data_dir() / "abliterated-models" / model_slug(base_model_id)
    if (cand / "config.json").is_file():
        return str(cand)
    return None


class ToggleAbliterationModelProvider(ModelProvider):
    """ModelProvider that toggles between Standard (safe) and Abliterated (unsafe).

    Supports two backends transparently behind `<model>` vs `<model>:abliterated`:
      1. Runtime directional ablation (default when a ~350 KB bundle exists):
         single set of weights in unified memory, 0 extra RAM, <0.1 ms switch.
      2. Standalone weight-abliterated MLX checkpoint (e.g. Heretic 2.0 converted
         to MLX 4-bit via `--abliterated-model` or `~/.local/share/isr/abliterated-models/<slug>`):
         loads the weight-abliterated model when `:abliterated` is requested.
    """

    def __init__(self, cli_args: argparse.Namespace):
        super().__init__(cli_args)
        self._abliteration_dir: Optional[str] = getattr(cli_args, "abliteration_dir", None)
        self._abliteration_scale: Optional[float] = getattr(cli_args, "abliteration_scale", None)
        self._abliterated_model_override: Optional[str] = getattr(
            cli_args, "abliterated_model", None
        )
        self._loaded_base_key = None
        self._controller: Optional[AbliterationController] = None
        self._bundle: Optional[AbliterationBundle] = None
        self._bundle_dir: Optional[Path] = None

    @property
    def abliteration_available(self) -> bool:
        if self._bundle is not None:
            return True
        if self.cli_args.model:
            base, _ = strip_abliterated_suffix(self.cli_args.model)
            return find_abliterated_checkpoint(base, self._abliterated_model_override) is not None
        return False

    @property
    def abliteration_enabled(self) -> bool:
        if self.model_key and len(self.model_key) >= 4 and self.model_key[3] == "abliterated":
            return True
        return bool(self._controller is not None and self._controller.enabled)

    def reset(self) -> None:
        super().reset()
        self._loaded_base_key = None
        self._controller = None
        self._bundle = None
        self._bundle_dir = None

    def _attach_abliteration_if_present(self, base_model_path: str) -> None:
        bundle_dir = find_abliteration_bundle(base_model_path, self._abliteration_dir)
        if bundle_dir is None:
            self._bundle = None
            self._bundle_dir = None
            self._controller = None
            if find_abliterated_checkpoint(base_model_path, self._abliterated_model_override) is None:
                logging.warning(
                    "No abliteration bundle or checkpoint found for %s "
                    "(run `./ops/abliterate-mac.sh` to enable %s)",
                    base_model_path,
                    f"{base_model_path}{ABLITERATED_SUFFIX}",
                )
            return

        bundle = load_bundle(bundle_dir)
        if self._abliteration_scale is not None:
            bundle.scale = float(self._abliteration_scale)

        num_layers = len(get_decoder_layers(self.model))
        ctrl = AbliterationController()
        ctrl.set_bundle(bundle, num_layers=num_layers)
        hooked = ctrl.attach(self.model)
        ctrl.enabled = False

        self._bundle = bundle
        self._bundle_dir = bundle_dir
        self._controller = ctrl
        logging.info(
            "Loaded runtime abliteration bundle for %s from %s (layer=%d, scale=%.2f, hooked=%d blocks)",
            base_model_path,
            bundle_dir,
            bundle.selected_layer,
            bundle.scale,
            hooked,
        )

    def load(self, model_path, adapter_path=None, draft_model_path=None):
        raw_model_path = model_path or "default_model"
        stripped_name, wants_abliterated = strip_abliterated_suffix(raw_model_path)

        adapter_path = self._adapter_map.get(stripped_name, adapter_path)
        resolved_base = self._model_map.get(stripped_name, stripped_name)
        if resolved_base is None:
            resolved_base = self._model_map.get("default_model")
        resolved_base, base_wants_ablit = strip_abliterated_suffix(resolved_base)
        wants_abliterated = wants_abliterated or base_wants_ablit
        draft_model_path = self._draft_model_map.get(draft_model_path, draft_model_path)

        # If a standalone Heretic/weight-abliterated MLX checkpoint is configured/installed,
        # route `:abliterated` to it; otherwise use zero-extra-RAM runtime directional ablation.
        ablit_ckpt = find_abliterated_checkpoint(resolved_base, self._abliterated_model_override)
        if wants_abliterated and ablit_ckpt is not None:
            target_key = (ablit_ckpt, adapter_path, draft_model_path)
            if self._loaded_base_key != target_key or self.model is None:
                logging.info("Toggle -> ABLITERATED checkpoint ON (%s)", ablit_ckpt)
                self._load(*target_key)
                self._loaded_base_key = target_key
                self._controller = None
            self.model_key = (ablit_ckpt, adapter_path, draft_model_path, "abliterated")
            return self.model, self.tokenizer

        base_key = (resolved_base, adapter_path, draft_model_path)
        if self._loaded_base_key != base_key or self.model is None:
            self._load(*base_key)
            self._loaded_base_key = base_key
            self._attach_abliteration_if_present(resolved_base)

        if wants_abliterated:
            if self._controller is None:
                raise ValueError(
                    f"Abliterated model '{resolved_base}{ABLITERATED_SUFFIX}' requested, but no "
                    f"abliteration bundle or checkpoint was found. Run `./ops/abliterate-mac.sh` first."
                )
            if not self._controller.enabled:
                logging.info("Toggle -> ABLITERATED ON (%s%s)", resolved_base, ABLITERATED_SUFFIX)
            self._controller.enabled = True
        else:
            if self._controller is not None and self._controller.enabled:
                logging.info("Toggle -> STANDARD / SAFE ON (%s)", resolved_base)
                self._controller.enabled = False

        mode_tag = "abliterated" if wants_abliterated else "standard"
        self.model_key = (resolved_base, adapter_path, draft_model_path, mode_tag)
        return self.model, self.tokenizer


class ToggleAPIHandler(APIHandler):
    """Extends /v1/models to advertise both standard and `:abliterated` model IDs."""

    def handle_models_request(self):
        provider = self.response_generator.model_provider
        default_model = self.response_generator.cli_args.model
        models = []
        if default_model:
            base, _ = strip_abliterated_suffix(default_model)
            models.append(
                {
                    "id": base,
                    "object": "model",
                    "created": self.created,
                    "abliterated": False,
                }
            )
            if isinstance(provider, ToggleAbliterationModelProvider) and (
                provider.abliteration_available
                or find_abliteration_bundle(base, provider._abliteration_dir) is not None
            ):
                models.append(
                    {
                        "id": f"{base}{ABLITERATED_SUFFIX}",
                        "object": "model",
                        "created": self.created,
                        "abliterated": True,
                    }
                )
        else:
            return super().handle_models_request()

        self._set_completion_headers(200)
        self.end_headers()
        response = {"object": "list", "data": models}
        self.wfile.write(json.dumps(response).encode())


class FixedChatHandler(APIHandler):
    """Expose a single resident text model to one local streaming client."""

    _slot = threading.BoundedSemaphore(1)

    def handle_models_request(self):
        name = self.response_generator.cli_args.fixed_model_id
        self._set_completion_headers(200)
        self.end_headers()
        self.wfile.write(json.dumps({"object": "list", "data": [{"id": name, "object": "model"}]}).encode())

    def do_POST(self):
        if self.path != "/v1/chat/completions" or self.headers.get("Origin") is not None:
            self.send_error(403)
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or len(length) > 6 or not 0 < int(length) <= 98304:
            self.send_error(413)
            return
        if not self._slot.acquire(blocking=False):
            self.send_error(429)
            return
        try:
            self.connection.settimeout(10)
            # mlx-lm 0.32.2 stops the generation context in its streaming
            # handler's finally block, including when a client disconnects.
            super().do_POST()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            self._slot.release()

    def validate_model_parameters(self):
        # Reject model, adapter, draft and multimodal overrides *before*
        # the parent handler can inline URLs or dispatch to ModelProvider.
        if set(self.body) - {
            "model", "messages", "stream", "stream_options", "temperature",
            "max_tokens", "chat_template_kwargs",
        }:
            raise ValueError("Unexpected chat parameter")
        args = self.response_generator.cli_args
        if self.requested_model != args.fixed_model_id or self.stream is not True:
            raise ValueError("Expected the resident model with streaming enabled")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= args.max_tokens:
            raise ValueError("Invalid token budget")
        if self.stream_options not in (None, {"include_usage": True}):
            raise ValueError("Unsupported stream options")
        kwargs = self.chat_template_kwargs
        if (not isinstance(kwargs, dict) or set(kwargs) != {"enable_thinking"}
                or type(kwargs["enable_thinking"]) is not bool):
            raise ValueError("An explicit boolean thinking mode is required")
        messages = self.body.get("messages")
        if not isinstance(messages, list) or not messages or not all(
            isinstance(m, dict) and set(m) == {"role", "content"}
            and m["role"] in ("system", "user", "assistant")
            and isinstance(m["content"], str)
            for m in messages
        ):
            raise ValueError("Expected text messages")
        super().validate_model_parameters()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ISR Toggleable MLX OpenAI-compatible Server (Standard <-> Abliterated)."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model ID, ISR preset (4b|2b|1b), or local path",
    )
    parser.add_argument(
        "--abliterated-model",
        type=str,
        default=None,
        help="Optional standalone MLX weight-abliterated checkpoint/repo (e.g. Heretic MLX 4-bit) to serve for `<model>:abliterated`",
    )
    parser.add_argument(
        "--abliteration-dir",
        type=str,
        default=None,
        help="Optional explicit runtime abliteration bundle dir (default: ~/.local/share/isr/abliteration/<slug>)",
    )
    parser.add_argument(
        "--abliteration-scale",
        type=float,
        default=None,
        help="Optional runtime override for ablation projection scale (default: bundle meta scale)",
    )
    parser.add_argument(
        "--fixed-model-id",
        help="Serve one preinstalled checkpoint under this exact ID, loopback text chat only",
    )
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--ws-port",
        type=int,
        default=None,
        help="Optional WebSocket streaming port (default: port + 1; set 0 to disable)",
    )
    parser.add_argument("--allowed-origins", type=lambda x: x.split(","), default="*")
    parser.add_argument("--draft-model", type=str, default=None)
    parser.add_argument("--num-draft-tokens", type=int, default=3)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    parser.add_argument("--chat-template", type=str, default="")
    parser.add_argument("--use-default-chat-template", action="store_true")
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--chat-template-args", type=json.loads, default="{}")
    parser.add_argument("--decode-concurrency", type=int, default=32)
    parser.add_argument("--prompt-concurrency", type=int, default=8)
    parser.add_argument("--prefill-step-size", type=int, default=2048)
    parser.add_argument("--prompt-cache-size", type=int, default=10)
    parser.add_argument("--prompt-cache-bytes", type=_parse_size, default=None)
    parser.add_argument("--kv-bits", type=int, default=None)
    parser.add_argument("--kv-group-size", type=int, default=64)
    parser.add_argument("--quantized-kv-start", type=int, default=DEFAULT_QUANTIZED_KV_START)
    parser.add_argument("--pipeline", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.fixed_model_id:
        if (args.host != "127.0.0.1" or args.trust_remote_code or args.adapter_path
                or args.draft_model or not Path(args.model).is_dir()):
            parser.error("Fixed chat requires an installed local model and literal loopback")
        args.ws_port = 0
        args.prompt_cache_size = 0
        args.allowed_origins = []
        args.decode_concurrency = args.prompt_concurrency = 1
        # Upstream debug and bad-JSON logging can include request bodies.
        args.log_level = "CRITICAL"
    else:
        args.model = resolve_model_preset(args.model)
    _ = maybe_set_recommended_wired_limit()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    if args.fixed_model_id:
        provider = ModelProvider(args)
        provider._model_map[args.fixed_model_id] = args.model
    else:
        provider = ToggleAbliterationModelProvider(args)
    prompt_cache = LRUPromptCache(provider.cli_args.prompt_cache_size)
    response_generator = ResponseGenerator(provider, prompt_cache)

    ws_port = (args.port + 1) if args.ws_port is None else args.ws_port
    if ws_port > 0:
        upstream_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
        start_ws_bridge_thread(args.host, ws_port, f"http://{upstream_host}:{args.port}/v1")

    _run_http_server(
        args.host,
        args.port,
        response_generator,
        server_class=ThreadingHTTPServer,
        handler_class=FixedChatHandler if args.fixed_model_id else ToggleAPIHandler,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
