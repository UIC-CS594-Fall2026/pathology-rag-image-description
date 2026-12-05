"""DEVELOPMENT STAND-IN for the GPU G1 server: same API and token, no model. Never used for the real demo.

Usage:  python app/backend/standin_g1.py --port 8602     then start the backend with --g1-url http://127.0.0.1:8602
Every reply says backend "standin", and the text starts with "[STAND-IN, NOT LLaVA-Med]".
"""

import argparse
import base64
import hashlib
import hmac
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from make_token import STANDIN_PATH, read_token

TOKEN = read_token(STANDIN_PATH)  # its own development token, never the live token
CONFIG = {"generator": "STAND-IN (no model)", "repo": "standin", "revision": "standin", "prompt": "C1", "prompt_md5": "standin",
          "decoding": {"max_new_tokens": 256}, "server": "app1-standin-g1-v1"}
COUNT = {"n": 0}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def ok(self):
        good = bool(TOKEN) and hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {TOKEN}".encode())
        if not good:
            self.reply(401, {"error": "unauthorized"})
        return good

    def do_GET(self):
        if self.ok():
            self.reply(200, {"status": "ready", "backend": "standin", "config": CONFIG, "load": None, "requests": COUNT["n"],
                             "uptime_seconds": 0})

    def do_POST(self):
        if not self.ok():
            return
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        COUNT["n"] += 1
        time.sleep(0.5)
        words = " ".join(req["caption"].split()[:8])
        text = (f"[STAND-IN, NOT LLaVA-Med] Development placeholder; no model ran. It received the image and the retrieved "
                f"note beginning \"{words}...\".")
        self.reply(200, {"request_id": req.get("request_id"), "backend": "standin", "config": CONFIG, "description": text,
                         "tokens": 0, "stop": "standin", "seconds": 0.5, "peak_gpu_gb": 0,
                         "prompt_md5": "standin", "image_md5": hashlib.md5(base64.b64decode(req["image_b64"])).hexdigest()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8602)
    a = ap.parse_args()
    if not TOKEN:
        sys.exit("dev token missing: run python app/make_token.py --standin")
    print(f"STAND-IN G1 (not the real model) on http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
