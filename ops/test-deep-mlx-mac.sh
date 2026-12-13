#!/usr/bin/env bash
# Synthetic loopback-only checks. No executable, model, mic, or SSH service required.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -I - <<'PY'
import http.server, json, os, pathlib, shutil, subprocess, tempfile, threading
from contextlib import contextmanager

FAST="mlx-community/Qwen3.5-4B-4bit"
DEEP="mlx-community/Qwen3.5-35B-A3B-4bit"

class Chat(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        assert self.path=="/v1/models"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"data":[{"id":self.server.model}]}).encode())
    def do_POST(self):
        request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert self.path=="/v1/chat/completions"
        assert request['model']==self.server.model
        assert request['chat_template_kwargs']=={"enable_thinking":False}
        assert request['messages']==[{"role":"user","content":"Reply with OK."}]
        self.server.calls+=1
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.end_headers()
        choice={"delta":{self.server.field:"OK"},"finish_reason":"stop"}
        chunk=json.dumps({"choices":[choice],"model":self.server.model})
        self.wfile.write(("data: "+chunk+"\n\ndata: [DONE]\n\n").encode())

@contextmanager
def service(model):
    s=http.server.ThreadingHTTPServer(("127.0.0.1",0),Chat)
    s.model,s.calls,s.field=model,0,"content"
    thread=threading.Thread(target=s.serve_forever,daemon=True)
    thread.start()
    try:
        yield s
    finally:
        s.shutdown()
        thread.join()
        s.server_close()

with tempfile.TemporaryDirectory() as directory, service(FAST) as fast, service(DEEP) as deep:
    d=pathlib.Path(directory)
    for folder in ("ops","target/release","crates",".local/bin"):
        (d/folder).mkdir(parents=True)
    for file in ("launch-mac.sh","deep-mlx-mac.sh"):
        shutil.copy2("ops/"+file,d/"ops")
    for file in ("arch.json","MANIFEST.json"):
        (d/file).touch()
    def executable(file,body):
        (d/file).write_text("#!/bin/bash\n"+body+"\n")
        (d/file).chmod(0o700)
    executable(".local/bin/sysctl","echo 2")
    executable("target/release/isr", """echo "ROUTE=${ISR_DEEP_URL:-off}|${ISR_DEEP_MODEL:-off}|${ISR_DEEP_TUNNEL:-off}|${ISR_DEEP_ENABLED:-off}" """)
    f,p=str(fast.server_port),str(deep.server_port)
    def launch(*flags,error=False,**overrides):
        env=dict(HOME=str(d),PATH=os.environ["PATH"],ISR_FAST_PORT=f,ISR_FAST_WS_PORT="18915",
                 ISR_DEEP_PORT=p,ISOSYLL_MODEL=str(d),XSR_MODEL=str(d))
        env.update(overrides)
        run=subprocess.run(["bash","ops/launch-mac.sh","4b",*flags],cwd=d,env=env,
                           timeout=10,text=True,capture_output=True)
        if error:
            assert run.returncode and "ROUTE=" not in run.stdout,run
        else:
            assert not run.returncode and "ROUTE=" in run.stdout,run
            return run.stdout.split("ROUTE=")[1].splitlines()[0]
    off="off|off|off|off"
    assert launch()==off
    assert fast.calls==deep.calls==0
    assert launch("--deep","tunnel")==f"http://127.0.0.1:{p}/v1|{DEEP}|1|off"
    assert deep.calls==1
    assert launch("--deep","35b")==off # pressure high, never attach to the existing service
    deep.model="another-model"
    assert launch("--deep","tunnel",ISR_DEEP_URL="http://127.0.0.1:1",ISR_DEEP_ENABLED="1")==off
    assert deep.calls==1
    deep.model,deep.field=DEEP,"reasoning"
    assert launch("--deep","tunnel")==off
    launch("--deep","tunnel",ISR_DEEP_PORT=f,error=True)
    launch("--deep","tunnel",ISR_FAST_HOST="192.0.2.1",error=True)
    launch("--deep","wrong",error=True)
    fast.model="another-fast-model"
    launch("--deep","tunnel",error=True)
print("Passed offline launcher checks, exact model probe, memory guard, tunnel and fail-closed controls.")
PY

# Optional integration with the actual pinned request parser, no weights.
if [ "${1:-}" = --with-mlx ]; then
  uvx --offline --from mlx-lm==0.32.2 python -I -B - <<'PY'
import http.client, json, logging, pathlib, sys, threading, types
sys.path.insert(0,str(pathlib.Path("ops").resolve()))
from mlx_toggle_server import FixedChatHandler, ThreadingHTTPServer, build_parser
logging.disable(logging.CRITICAL)
args=build_parser().parse_args(["--model","/unused","--fixed-model-id","test-model"])
args.allowed_origins=[]
class Stub(FixedChatHandler):
    def log_message(self, *args):
        pass
    def handle_completion(self,*args):
        self.send_response(204)
        self.end_headers()
generator=types.SimpleNamespace(cli_args=args)
def handler(*a):
    return Stub(generator,*a,system_fingerprint="test")
with ThreadingHTTPServer(("127.0.0.1",0),handler) as server:
    t=threading.Thread(target=server.serve_forever,daemon=True)
    t.start()
    def status(extra,headers=None):
        body={"model":"test-model","messages":[{"role":"user","content":"Example"}],
              "stream":True,"temperature":0.1,"max_tokens":64,"stream_options":{"include_usage":True},
              "chat_template_kwargs":{"enable_thinking":True}}
        body.update(extra)
        connection=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=4)
        connection.request("POST","/v1/chat/completions",json.dumps(body),headers or {})
        result=connection.getresponse()
        result.read()
        connection.close()
        return result.status
    assert status({})==204
    for params in ({"model":"other"},{"draft_model":"unknown"},{"adapters":"other"},
                   {"stream":False},{"max_tokens":99999},{"chat_template_kwargs":{}},
                   {"messages":[{"role":"user","content":[{"type":"image_url"}]}]}):
        assert status(params)==400,params
    assert status({},{"Origin":"https://example.invalid"})==403
    assert status({"chat_template_kwargs":{"enable_thinking":False}})==204
    server.shutdown()
    t.join()
print("Passed fixed MLX text-only handler checks.")
PY
fi
