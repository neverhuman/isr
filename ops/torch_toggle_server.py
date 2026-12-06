#!/usr/bin/env python3
"""Toggleable PyTorch/CUDA/CPU OpenAI-compatible HTTP SSE + WebSocket server for Linux (xbabe0-xbabe3).

Serves BOTH:
  - <model>              (standard, safeties ON)
  - <model>:abliterated  (runtime directional ablation ON, safeties OFF)
from a SINGLE loaded model with zero extra VRAM and <0.1 ms switching, over:
  - OpenAI HTTP SSE: http://<host>:<port>/v1/chat/completions & /v1/models
  - Native WebSocket: ws://<host>:<ws_port>/v1/ws
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from safetensors.torch import load_file
from transformers import TextIteratorStreamer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from abliterate_qwen_torch import (  # noqa: E402
    TorchAbliterationController,
    default_data_dir,
    load_hf_model,
    model_slug,
    resolve_torch_preset,
)
from ws_server_common import start_ws_bridge_thread  # noqa: E402

ABLITERATED_SUFFIX = ":abliterated"


class TorchToggleEngine:
    def __init__(
        self,
        model_id: str,
        *,
        device_map: str = "auto",
        load_in_4bit: bool = False,
        abliteration_dir: Optional[str] = None,
        abliteration_scale: Optional[float] = None,
    ) -> None:
        self.model_id = model_id
        self.model, self.tokenizer = load_hf_model(model_id, device_map, load_in_4bit)
        self.first_device = next(self.model.parameters()).device
        self.lock = threading.Lock()
        self.controller = TorchAbliterationController()
        self.abliteration_available = False

        bundle_dir = (
            Path(abliteration_dir).expanduser()
            if abliteration_dir
            else (default_data_dir() / "abliteration" / model_slug(model_id))
        )
        weights_file = bundle_dir / "refusal_dir.safetensors"
        meta_file = bundle_dir / "meta.json"
        if weights_file.is_file():
            tensors = load_file(str(weights_file))
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
            scale = float(abliteration_scale if abliteration_scale is not None else meta.get("scale", 1.0))
            direction = tensors["global_direction"]
            self.controller.set_direction(direction, scale=scale)
            hooked = self.controller.attach(self.model)
            self.abliteration_available = True
            logging.info(
                "Loaded PyTorch abliteration bundle from %s (layer=%s, scale=%.2f, hooked=%d)",
                bundle_dir,
                meta.get("selected_layer", "?"),
                scale,
                hooked,
            )
        else:
            logging.warning(
                "No abliteration bundle at %s (run `./ops/abliterate-linux.sh` to enable :abliterated)",
                bundle_dir,
            )

    def stream_chat(
        self,
        *,
        requested_model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        enable_thinking: bool,
    ):
        wants_ablit = requested_model.endswith(ABLITERATED_SUFFIX)
        if wants_ablit and not self.abliteration_available:
            raise ValueError(
                f"Abliterated model '{requested_model}' requested, but no bundle was found. "
                "Run `./ops/abliterate-linux.sh` first."
            )

        with self.lock:
            if self.controller.enabled != wants_ablit:
                logging.info(
                    "Toggle -> %s (%s)",
                    "ABLITERATED ON" if wants_ablit else "STANDARD / SAFE ON",
                    requested_model or self.model_id,
                )
            self.controller.enabled = wants_ablit

            try:
                rendered = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                rendered = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            enc = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(self.first_device)
            attention_mask = enc.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.first_device)

            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )
            gen_kwargs: Dict[str, Any] = {
                "input_ids": input_ids,
                "max_new_tokens": max(1, int(max_tokens)),
                "streamer": streamer,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if attention_mask is not None:
                gen_kwargs["attention_mask"] = attention_mask
            if temperature > 1e-4:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
            else:
                gen_kwargs["do_sample"] = False

            t = threading.Thread(target=self.model.generate, kwargs=gen_kwargs, daemon=True)
            t.start()
            for piece in streamer:
                if piece:
                    yield piece
            t.join(timeout=2.0)


def make_handler(engine: TorchToggleEngine):
    created = int(time.time())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            logging.debug(fmt, *args)

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.startswith("/v1/models") or self.path == "/models":
                models = [
                    {
                        "id": engine.model_id,
                        "object": "model",
                        "created": created,
                        "abliterated": False,
                    }
                ]
                if engine.abliteration_available:
                    models.append(
                        {
                            "id": f"{engine.model_id}{ABLITERATED_SUFFIX}",
                            "object": "model",
                            "created": created,
                            "abliterated": True,
                        }
                    )
                self._send_json(200, {"object": "list", "data": models})
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": engine.model_id})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            req_model = body.get("model") or engine.model_id
            messages = body.get("messages") or []
            max_tokens = int(body.get("max_tokens") or 160)
            temperature = float(body.get("temperature") or 0.6)
            stream = bool(body.get("stream", False))
            ctk = body.get("chat_template_kwargs") or {}
            enable_thinking = bool(ctk.get("enable_thinking", False))
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"

            if not stream:
                try:
                    full = "".join(
                        engine.stream_chat(
                            requested_model=req_model,
                            messages=messages,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            enable_thinking=enable_thinking,
                        )
                    )
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                    return
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": req_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": full},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                for piece in engine.stream_chat(
                    requested_model=req_model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    enable_thinking=enable_thinking,
                ):
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": req_model,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except BrokenPipeError:
                pass
            except Exception as exc:
                err_chunk = {"error": {"message": str(exc)}}
                try:
                    self.wfile.write(f"data: {json.dumps(err_chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except Exception:
                    pass

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="ISR Linux PyTorch/CUDA Toggleable HTTP + WS Server.")
    parser.add_argument("--model", default="4b", help="HF repo or preset (35b | 30b | 4b | 2b | 1b)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ws-port", type=int, default=None, help="WebSocket port (default: port + 1; 0 disables)")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--abliteration-dir", default=None)
    parser.add_argument("--abliteration-scale", type=float, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    model_id = resolve_torch_preset(args.model)
    engine = TorchToggleEngine(
        model_id,
        device_map=args.device_map,
        load_in_4bit=args.load_in_4bit,
        abliteration_dir=args.abliteration_dir,
        abliteration_scale=args.abliteration_scale,
    )

    ws_port = (args.port + 1) if args.ws_port is None else args.ws_port
    if ws_port > 0:
        upstream_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
        start_ws_bridge_thread(args.host, ws_port, f"http://{upstream_host}:{args.port}/v1")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    logging.info("Toggleable PyTorch server listening on http://%s:%d/v1", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
