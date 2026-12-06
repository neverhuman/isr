#!/usr/bin/env python3
"""Zero-dependency RFC 6455 WebSocket streaming bridge for ISR toggleable LLM servers.

Runs concurrently alongside the OpenAI-compatible HTTP server (MLX on Mac/xbabe4,
PyTorch/vLLM/llama-server on Linux xbabe0-xbabe3) so ISR's TUI can stream chat turns
and toggle SAFE <-> ABLIT live over `ws://<host>:<ws_port>/v1/ws`.

Protocol (JSON text frames):
  Client -> Server:
    {"type": "chat", "id": "...", "model": "<model or :abliterated>",
     "messages": [...], "temperature": 0.6, "max_tokens": 160,
     "chat_template_kwargs": {"enable_thinking": false}}
    {"type": "cancel", "id": "..."}
    {"type": "ping"}
  Server -> Client:
    {"type": "delta", "id": "...", "content": "..."}
    {"type": "reasoning", "id": "...", "content": "..."}
    {"type": "done", "id": "...", "usage": {...}}
    {"type": "error", "id": "...", "message": "..."}
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import http.client
import json
import logging
import struct
import threading
import urllib.parse
from typing import Optional, Tuple

WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _ws_accept_key(sec_key: str) -> str:
    digest = hashlib.sha1((sec_key.strip() + WS_MAGIC_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _encode_frame(opcode: int, payload: bytes) -> bytes:
    header = bytearray()
    header.append(0x80 | (opcode & 0x0F))
    n = len(payload)
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    return bytes(header) + payload


async def _read_frame(reader: asyncio.StreamReader) -> Optional[Tuple[int, bytes]]:
    try:
        hdr = await reader.readexactly(2)
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
        return None
    b0, b1 = hdr[0], hdr[1]
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F
    try:
        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]
        mask_key = await reader.readexactly(4) if masked else b""
        data = await reader.readexactly(length)
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
        return None
    if masked and data:
        data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
    return opcode, data


async def _send_json(writer: asyncio.StreamWriter, obj: dict, lock: asyncio.Lock) -> None:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    async with lock:
        writer.write(_encode_frame(0x1, raw))
        await writer.drain()


def _stream_sse_to_ws(
    upstream_base: str,
    req_payload: dict,
    req_id: str,
    cancel_ev: threading.Event,
    loop: asyncio.AbstractEventLoop,
    writer: asyncio.StreamWriter,
    write_lock: asyncio.Lock,
) -> None:
    parsed = urllib.parse.urlparse(upstream_base.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    path = f"{base_path}/chat/completions" if base_path.endswith("/v1") else f"{base_path}/v1/chat/completions"

    body = {
        "model": req_payload.get("model", ""),
        "messages": req_payload.get("messages", []),
        "stream": True,
        "temperature": req_payload.get("temperature", 0.6),
        "max_tokens": req_payload.get("max_tokens", 160),
    }
    if "chat_template_kwargs" in req_payload:
        body["chat_template_kwargs"] = req_payload["chat_template_kwargs"]
    elif "enable_thinking" in req_payload:
        body["chat_template_kwargs"] = {"enable_thinking": bool(req_payload["enable_thinking"])}

    conn: Optional[http.client.HTTPConnection] = None
    last_usage = None

    def emit(obj: dict) -> None:
        if loop.is_closed():
            return
        fut = asyncio.run_coroutine_threadsafe(_send_json(writer, obj, write_lock), loop)
        try:
            fut.result(timeout=5.0)
        except Exception:
            pass

    try:
        conn = (
            http.client.HTTPSConnection(host, port, timeout=180)
            if parsed.scheme == "https"
            else http.client.HTTPConnection(host, port, timeout=180)
        )
        conn.request(
            "POST",
            path,
            body=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            err_txt = resp.read().decode("utf-8", errors="replace")[:300]
            emit({"type": "error", "id": req_id, "message": f"upstream HTTP {resp.status}: {err_txt}"})
            return

        while not cancel_ev.is_set():
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "usage" in chunk and chunk["usage"]:
                last_usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning:
                    emit({"type": "reasoning", "id": req_id, "content": reasoning})
                content = delta.get("content")
                if content:
                    emit({"type": "delta", "id": req_id, "content": content})

        if not cancel_ev.is_set():
            done_obj: dict = {"type": "done", "id": req_id}
            if last_usage:
                done_obj["usage"] = last_usage
            emit(done_obj)
    except Exception as exc:
        if not cancel_ev.is_set():
            emit({"type": "error", "id": req_id, "message": str(exc)})
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


async def _handle_ws_client(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    upstream_base: str,
) -> None:
    write_lock = asyncio.Lock()
    active_cancels: dict[str, threading.Event] = {}
    try:
        raw_req = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
    except Exception:
        writer.close()
        return

    lines = raw_req.decode("latin-1", errors="replace").split("\r\n")
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    sec_key = headers.get("sec-websocket-key")
    if not sec_key:
        writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()
        return

    accept = _ws_accept_key(sec_key)
    handshake = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    )
    writer.write(handshake.encode("ascii"))
    await writer.drain()

    loop = asyncio.get_running_loop()
    try:
        while True:
            frame = await _read_frame(reader)
            if frame is None:
                break
            opcode, data = frame
            if opcode == 0x8:  # close
                async with write_lock:
                    writer.write(_encode_frame(0x8, b""))
                    await writer.drain()
                break
            if opcode == 0x9:  # ping
                async with write_lock:
                    writer.write(_encode_frame(0xA, data))
                    await writer.drain()
                continue
            if opcode != 0x1:  # ignore non-text
                continue

            try:
                msg = json.loads(data.decode("utf-8"))
            except Exception:
                continue

            kind = msg.get("type", "")
            req_id = str(msg.get("id", "default"))
            if kind == "ping":
                await _send_json(writer, {"type": "pong", "id": req_id}, write_lock)
            elif kind == "cancel":
                ev = active_cancels.get(req_id)
                if ev is not None:
                    ev.set()
            elif kind == "chat":
                cancel_ev = threading.Event()
                active_cancels[req_id] = cancel_ev
                t = threading.Thread(
                    target=_stream_sse_to_ws,
                    args=(upstream_base, msg, req_id, cancel_ev, loop, writer, write_lock),
                    daemon=True,
                )
                t.start()
    finally:
        for ev in active_cancels.values():
            ev.set()
        try:
            writer.close()
        except Exception:
            pass


def start_ws_bridge_thread(
    host: str,
    ws_port: int,
    upstream_http_url: str,
) -> threading.Thread:
    """Launch the WebSocket streaming bridge in a daemon background thread."""

    def _runner() -> None:
        async def _serve() -> None:
            server = await asyncio.start_server(
                lambda r, w: _handle_ws_client(r, w, upstream_http_url),
                host,
                ws_port,
            )
            logging.info(
                "WebSocket streaming endpoint ready at ws://%s:%d/v1/ws -> %s",
                host,
                ws_port,
                upstream_http_url,
            )
            async with server:
                await server.serve_forever()

        asyncio.run(_serve())

    t = threading.Thread(target=_runner, name="isr-ws-bridge", daemon=True)
    t.start()
    return t


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone WebSocket bridge for OpenAI-compat SSE servers.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--upstream", default="http://127.0.0.1:8080/v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    t = start_ws_bridge_thread(args.host, args.port, args.upstream)
    t.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
