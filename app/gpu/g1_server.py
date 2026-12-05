"""G1 server for the GPU notebooks: loads G1 once with the frozen LlavaBackend and serves one image plus one Library B caption.

Run by g1_colab.ipynb or g1_vast.ipynb in the G1 environment:  <G1 python> g1_server.py --port 8601
The bearer token comes from the APP1_G1_TOKEN environment variable only; it is never logged or returned.
Endpoints (all need "Authorization: Bearer <token>"): GET /health, POST /generate.
"""

import argparse
import base64
import datetime
import hashlib
import hmac
import io
import json
import os
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import active_prompt as AP
import colab_runtime as R
import prompts as P

SERVER_VERSION = "app1-g1-server-v1"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_CAPTION_CHARS = 20000
PINS = {"colab_runtime.py": "8c6f5923703055d785ffecf0025401e8", "prompts.py": "3ecacf9c471658a24f49a9d23f4e9ce4",
        "prompts_step10.py": "f4c868a7450f517ab078b414944b8e8c", "active_prompt.py": "e7494e012cb8804f54e29c08ee186d67"}
STATE = {"status": "starting", "error": None, "load": None, "requests": 0, "started": time.time()}
LOCK = threading.Lock()
BACKEND = None
TOKEN = os.environ.get("APP1_G1_TOKEN", "")
TMP = tempfile.mkdtemp(prefix="app1_g1_")


def log(event, **kw):
    """One JSON line per event; never includes the token, image bytes or caption text."""
    print(json.dumps({"t": datetime.datetime.now().isoformat(timespec="seconds"), "event": event, **kw}), flush=True)


def md5_file(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def check_pins():
    bad = {f: md5_file(os.path.join(HERE, f)) for f, m in PINS.items() if md5_file(os.path.join(HERE, f)) != m}
    if bad:
        raise SystemExit(f"pinned files differ: {bad}")
    if AP.ACTIVE_PROMPT != "C1" or hashlib.md5(AP.body().encode()).hexdigest() != AP.ACTIVE_PROMPT_MD5:
        raise SystemExit("active prompt is not the frozen C1")
    if R.GEN != {"do_sample": False, "num_beams": 1, "max_new_tokens": 256, "use_cache": True}:
        raise SystemExit(f"decoding settings differ from the freeze: {R.GEN}")


def config():
    m = R.MODELS["G1"]
    return {"generator": "G1", "repo": m["repo"], "revision": m["revision"], "prompt": AP.ACTIVE_PROMPT,
            "prompt_md5": AP.ACTIVE_PROMPT_MD5, "decoding": R.GEN, "seed": P.GEN_SETTINGS["seed"], "k": 1,
            "note_max_words": P.NOTE_MAX_WORDS, "runtime_md5": PINS["colab_runtime.py"], "server": SERVER_VERSION}


def load():
    global BACKEND
    try:
        be = R.LlavaBackend("G1")
        info = be.load()
        STATE["load"] = {"load_seconds": round(info["load_seconds"], 1), "end_token_ids": info["end_token_ids"],
                         "model_settings": info["model_settings"], "env": R.env()}
        BACKEND = be
        STATE["status"] = "ready"
        log("ready", load_seconds=STATE["load"]["load_seconds"], gpu=STATE["load"]["env"].get("gpu"))
    except Exception as e:  # reported through /health
        STATE["status"], STATE["error"] = "failed", f"{type(e).__name__}: {e}"
        log("load_failed", error=STATE["error"], trace=traceback.format_exc()[-2000:])


def generate(image_bytes, suffix, caption):
    """Frozen C1 prompt with one note, frozen describe(); a fresh file name each call (describe caches by file name)."""
    from PIL import Image
    img = Image.open(io.BytesIO(image_bytes))
    img.verify()
    prompt = AP.generator_prompt([caption])
    path = os.path.join(TMP, f"{uuid.uuid4().hex}{suffix}")
    with open(path, "wb") as f:
        f.write(image_bytes)
    try:
        with LOCK:
            r = BACKEND.describe(path, prompt)
            peak = round(BACKEND.peak_gpu_gb(), 2)
    finally:
        os.remove(path)
    stop = R.stop_reason(r["new"], BACKEND.end_ids["effective"], R.GEN["max_new_tokens"])
    return {"description": r["text"], "tokens": len(r["new"]), "stop": stop, "seconds": round(r["seconds"], 2),
            "peak_gpu_gb": peak, "prompt_md5": hashlib.md5(prompt.encode()).hexdigest(),
            "image_md5": hashlib.md5(image_bytes).hexdigest()}


class Handler(BaseHTTPRequestHandler):
    server_version = SERVER_VERSION

    def log_message(self, fmt, *args):  # replaces the default access log (which would print client details)
        pass

    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        got = self.headers.get("Authorization", "")
        ok = bool(TOKEN) and hmac.compare_digest(got.encode(), f"Bearer {TOKEN}".encode())
        if not ok:
            log("unauthorized", path=self.path)
            self.reply(401, {"error": "unauthorized"})
        return ok

    def do_GET(self):
        if not self.authorized():
            return
        if self.path != "/health":
            return self.reply(404, {"error": "not found"})
        self.reply(200, {"status": STATE["status"], "error": STATE["error"], "backend": "live", "config": config(),
                         "load": STATE["load"], "requests": STATE["requests"],
                         "uptime_seconds": round(time.time() - STATE["started"])})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/generate":
            return self.reply(404, {"error": "not found"})
        if STATE["status"] != "ready":
            return self.reply(503, {"error": f"G1 not ready ({STATE['status']})"})
        rid = "?"
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_IMAGE_BYTES * 2:
                return self.reply(413, {"error": "request too large or empty"})
            req = json.loads(self.rfile.read(n))
            rid = str(req.get("request_id", "?"))[:80]
            img = base64.b64decode(req["image_b64"], validate=True)
            cap = str(req["caption"])
            suffix = os.path.splitext(str(req.get("filename", "")))[1].lower()
            if suffix not in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"):
                suffix = ".img"
            if not img or len(img) > MAX_IMAGE_BYTES or not cap.strip() or len(cap) > MAX_CAPTION_CHARS:
                return self.reply(400, {"error": "image or caption missing or too large"})
            out = generate(img, suffix, cap)
            STATE["requests"] += 1
            log("generate", request_id=rid, seconds=out["seconds"], tokens=out["tokens"], stop=out["stop"])
            self.reply(200, {"request_id": rid, "backend": "live", "config": config(), **out})
        except Exception as e:
            log("generate_failed", request_id=rid, error=f"{type(e).__name__}")
            self.reply(500, {"error": f"{type(e).__name__}: {str(e)[:300]}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8601)
    a = ap.parse_args()
    if len(TOKEN) < 32:
        raise SystemExit("APP1_G1_TOKEN is missing or shorter than 32 characters; set it in Colab Secrets")
    check_pins()
    threading.Thread(target=load, daemon=True).start()
    log("listening", host="127.0.0.1", port=a.port, config=config())
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
