#!/usr/bin/env bash
# Prestage a pinned 35B checkpoint once. Only the explicit install command downloads.
#   bash ops/deep-mlx-mac.sh install
#   bash ops/launch-mac.sh 4b --deep 35b
# An optional second Mac can run "serve" using its own cache and ISR_DEEP_PATH.
# Forward its loopback port yourself, then use "launch-mac.sh 4b --deep tunnel".
set -euo pipefail
umask 077
export PATH="${HOME}/.local/bin:/opt/homebrew/bin:$PATH"
here="$(cd "$(dirname "$0")" && pwd -P)"
model=mlx-community/Qwen3.5-35B-A3B-4bit
revision=1e20fd8d42056f870933bf98ca6211024744f7ec
folder=/Volumes/playground/isr/models/Qwen3.5-35B-A3B-4bit-${revision}
path="${ISR_DEEP_PATH:-$folder}"
port="${ISR_DEEP_PORT:-18902}"
package=mlx-lm==0.32.2

die() { echo "[isr-deep] $*" >&2; exit 1; }
[[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] && [ "$port" -le 65535 ] || die "Invalid ISR_DEEP_PORT."

# Gate on current headroom after the fast model has loaded. Free, inactive
# and speculative pages are only an estimate. Never rely on installed RAM alone.
admit() {
  local level bytes
  level="$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || true)"
  [ "$level" = 1 ] || die "Memory pressure elevated or unavailable. Keep 4B or use the tunnel."
  bytes="$(vm_stat | awk '
    /page size of/ { page=$8 }
    /^Pages (free|inactive|speculative):/ { available += $3 }
    END { printf "%.0f", page * available }
  ')" || die "Cannot evaluate memory headroom."
  [ "$bytes" -ge 23622320128 ] || die "Less than 22 GiB potentially reclaimable. Keep 4B or use the tunnel."
}

install() {
  [ "$path" = "$folder" ] || die "Unset ISR_DEEP_PATH to install on playground."
  df -P /Volumes/playground | grep -Eq ' /Volumes/playground$' || die "Mount playground first."
  command -v hf >/dev/null || die "Install the Hugging Face CLI first."
  command -v uvx >/dev/null || die "Install uv first."
  # Resolve the external inference environment during installation only.
  uvx --from "$package" python -B "$here/mlx_toggle_server.py" --help >/dev/null
  mkdir -p "$folder"
  # Interrupted transfers can resume, but cannot become the active bundle.
  rm -f "$folder/.isr-verified"
  HF_HOME=/Volumes/playground/isr/models/hf HF_HUB_DISABLE_TELEMETRY=1 \
    hf download "$model" --revision "$revision" --local-dir "$folder" \
      --include '*.json' '*.safetensors' 'chat_template.jinja'
  verify
  printf '%s\n' "$revision" >"$folder/.isr-verified"
}

verify() {
  cd "$path" || die "Run bash ops/deep-mlx-mac.sh install first."
  shasum -a 256 -c - <<'SUMS'
0952c2fd5ec5f6163a045003eb0e60465290ac0ebedbe2cecde35dd95abed345  model-00001-of-00004.safetensors
ddf163fcbaa7fc1ff2e93ee2e3306b1c31c4fe3c7dd46990cd2737d0cc30197f  model-00002-of-00004.safetensors
5e7d8deca9240eec828c9a451fbd8a95389a7cc18494f400c330d0717c41f6e1  model-00003-of-00004.safetensors
b540bac1ef081d7011e32428e0c2da77f00699db2f4f1508da73ee3b8de40551  model-00004-of-00004.safetensors
c0cf317cba802cfb1d2984d4b4afc98ceb3d86450ed757e028383bfb03643964  config.json
4f25002776b741773666203dcea8f54619f177ace3ae483d311102092a4658e0  generation_config.json
56f02123353b7fe444b287a46a779a836cb939860502908da4a79e3b43931cdb  model.safetensors.index.json
27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516  preprocessor_config.json
14932921ca485d458a04dafd8069fbb0a4505622a48208d19ed247115801385b  processor_config.json
87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4  tokenizer.json
e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182  tokenizer_config.json
7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13  video_preprocessor_config.json
ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003  vocab.json
a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715  chat_template.jinja
SUMS
}

serve() {
  admit
  [ -s "$path/config.json" ] && [ -s "$path/tokenizer.json" ] || die "Prestage the model with bash ops/deep-mlx-mac.sh install."
  if [ "$path" = "$folder" ] && ! grep -qxF "$revision" "$folder/.isr-verified"; then
    die "Incomplete installation. Re-run bash ops/deep-mlx-mac.sh install."
  fi
  local i python size
  local sizes=(0 5285828971 5366101807 5364643286 4375105375)
  for i in 1 2 3 4; do
    size="$(stat -Lf '%z' "$path/model-0000$i-of-00004.safetensors")" || die "Missing 35B shard $i."
    [ "$size" = "${sizes[$i]}" ] || die "Wrong size for 35B shard $i. Verify the snapshot."
  done
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
  # Own the actual Python PID, so shutdown cannot leave a uvx child holding 20 GB.
  python="$(uvx --offline --from "$package" python -B -c 'import sys; print(sys.executable)')" || die "Prestage mlx-lm with the install command."
  exec "$python" -B "$here/mlx_toggle_server.py" \
    --host 127.0.0.1 --port "$port" --model "$path" --fixed-model-id "$model" \
    --max-tokens 4096 --prefill-step-size 512 --chat-template-args '{"enable_thinking":true}'
}

probe() {
  # A model list alone can be a cold cache. Require the correct identity
  # and an actual SSE answer to a synthetic prompt, without sending memory.
  python3 -I - "$port" "$model" <<'PY'
import http.client, json, signal, sys
port, model = sys.argv[1:]
signal.alarm(45)
def request(method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=40)
    conn.request(method, "/v1/" + path, body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise ValueError("unexpected status")
    return response

def check():
    models = json.loads(request("GET", "models").read(65536))["data"]
    if not any(m.get("id") == model for m in models):
        return False
    body = json.dumps(dict(model=model, messages=[dict(role="user", content="Reply with OK.")],
                           temperature=0.0, stream=True, max_tokens=12,
                           chat_template_kwargs={"enable_thinking": False}))
    stream = request("POST", "chat/completions", body)
    if stream.headers.get_content_type() != "text/event-stream":
        return False
    visible = stopped = False
    for _ in range(128):
        line = stream.readline(16384)
        if not line:
            break
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return visible and stopped
        event = json.loads(data)
        if event.get("model") != model:
            return False
        choice = event["choices"][0]
        delta = choice.get("delta", {})
        if delta.get("reasoning") or delta.get("reasoning_content") or delta.get("tool_calls"):
            return False
        visible |= bool((delta.get("content") or "").strip())
        stopped |= choice.get("finish_reason") == "stop"
    return False
try:
    if check():
        sys.exit(0)
except (OSError, http.client.HTTPException, ValueError, TypeError, LookupError, AttributeError):
    pass
sys.exit("[isr-deep] The exact streaming answer probe failed for " + model + ".")
PY
}

case "${1:-}" in
  id) echo "$model" ;;
  install) install ;;
  verify) verify ;;
  serve) serve ;;
  probe) probe ;;
  probe-fast) model=mlx-community/Qwen3.5-4B-4bit; probe ;;
  admit) admit ;;
  *) die "Use install, verify, serve, probe, admit or id." ;;
esac
