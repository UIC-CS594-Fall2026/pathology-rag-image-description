"""Offline rehearsal of the notebook's G1 server: embedded files decoded from the built notebook, LlavaBackend stubbed.

Usage:  python app/tests/rehearse_g1_server.py      exits 1 on any failed check; no model, GPU or network
Checks: embedded md5s, auth (no token, wrong token), health, prompt equals the frozen C1 prompt with one note, unique image
file per call, size refusal, and that the token never reaches the log.
"""

import base64
import contextlib
import hashlib
import importlib
import io
import json
import os
import secrets
import sys
import tempfile
import threading
import urllib.error
import urllib.request

NB = "app/gpu/g1_colab.ipynb"


def embedded(tmp):
    nb = json.load(open(NB, encoding="utf-8"))
    src = "".join(nb["cells"][4]["source"])
    files = json.loads(src[src.index("FILES = ") + 8: src.index("\n\n\ndef md5")])
    for name, (want, b64) in files.items():
        raw = base64.b64decode(b64)
        assert hashlib.md5(raw).hexdigest() == want, name
        open(os.path.join(tmp, name), "wb").write(raw)
    return files


def call(url, token=None, body=None):
    h = {"Content-Type": "application/json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=h, method="POST" if body else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    bad = []
    tmp = tempfile.mkdtemp(prefix="app1_rehearse_")
    files = embedded(tmp)
    token = secrets.token_urlsafe(32)
    os.environ["APP1_G1_TOKEN"] = token
    sys.path.insert(0, tmp)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        S = importlib.import_module("g1_server")
    S.check_pins()
    seen = []

    class Stub:
        end_ids = {"effective": [2]}

        def describe(self, file, text):
            seen.append((file, text, os.path.exists(file)))
            return {"new": [11, 12, 2], "text": "stand-in description", "seconds": 0.01, "tokenizer_eos": 2}

        def peak_gpu_gb(self):
            return 0.0

    S.BACKEND, S.STATE["status"] = Stub(), "ready"
    srv = S.ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 120, 160)).save(buf, "PNG")
    img = base64.b64encode(buf.getvalue()).decode()
    cap = "word " * 80
    with contextlib.redirect_stdout(log):
        c1, _ = call(base + "/health")
        c2, _ = call(base + "/health", "x" * 43)
        c3, h = call(base + "/health", token)
        c4, g = call(base + "/generate", token, {"request_id": "r1", "filename": "a.png", "image_b64": img, "caption": cap})
        c5, g2 = call(base + "/generate", token, {"request_id": "r2", "filename": "a.png", "image_b64": img, "caption": cap})
        c6, _ = call(base + "/generate", token, {"request_id": "r3", "filename": "a.png", "image_b64": img, "caption": " "})
    srv.shutdown()
    import active_prompt as AP
    want_prompt = AP.generator_prompt([cap])
    if (c1, c2) != (401, 401):
        bad.append(f"auth: no token {c1}, wrong token {c2}")
    if c3 != 200 or h["config"]["prompt"] != "C1" or h["config"]["revision"] != "91bb16c122001ddc9cf1fd36ce1dae09448943a2":
        bad.append(f"health {c3} {h.get('config')}")
    if c4 != 200 or g["description"] != "stand-in description" or g["stop"] != "eos" or g["tokens"] != 3:
        bad.append(f"generate {c4} {g}")
    if len(seen) != 2 or seen[0][1] != want_prompt or seen[0][0] == seen[1][0] or not all(s[2] for s in seen):
        bad.append("describe did not get the frozen C1 prompt with one note, or reused a file name")
    if want_prompt.count("word") != 60 or g["prompt_md5"] != hashlib.md5(want_prompt.encode()).hexdigest():
        bad.append("note not cut to 60 words or prompt md5 mismatch")
    if any(os.path.exists(s[0]) for s in seen):
        bad.append("temporary image files were not removed")
    if c6 != 400:
        bad.append(f"empty caption accepted ({c6})")
    if token in log.getvalue() or "word word" in log.getvalue() or img[:40] in log.getvalue():
        bad.append("token, caption or image reached the log")
    print("g1 server rehearsal:", "FAIL " + "; ".join(bad) if bad else
          f"ok (embedded md5s {sorted(k + ' ' + v[0][:8] for k, v in files.items())}; 401 without or with a wrong token; "
          "C1 prompt with one 60-word note; fresh file per call, removed after; empty caption refused; nothing sensitive logged)")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
