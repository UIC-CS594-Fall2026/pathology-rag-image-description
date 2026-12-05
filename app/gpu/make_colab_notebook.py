"""Build app/gpu/g1_colab.ipynb: the G1 server for the app on a Colab L4, frozen files embedded with md5 pins.

Usage:  python app/gpu/make_colab_notebook.py            write the notebook (overwrites this notebook only)
        python app/gpu/make_colab_notebook.py --check    rebuild in memory; exit 1 if it differs from the file
"""

import argparse
import base64
import hashlib
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "app", "gpu", "g1_colab.ipynb")
EMBED = {"colab_runtime.py": ("pipeline/generation/colab_runtime.py", "8c6f5923703055d785ffecf0025401e8"),
         "prompts.py": ("pipeline/generation/prompts.py", "3ecacf9c471658a24f49a9d23f4e9ce4"),
         "prompts_step10.py": ("pipeline/generation/prompts_step10.py", "f4c868a7450f517ab078b414944b8e8c"),
         "active_prompt.py": ("pipeline/generation/active_prompt.py", "e7494e012cb8804f54e29c08ee186d67"),
         "g1_server.py": ("app/gpu/g1_server.py", None)}


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def files():
    out = {}
    for name, (path, want) in EMBED.items():
        b = open(os.path.join(REPO, path), "rb").read()
        if want and md5_bytes(b) != want:
            raise SystemExit(f"{path} md5 {md5_bytes(b)} differs from the pin {want}")
        out[name] = (md5_bytes(b), base64.b64encode(b).decode())
    return out


INTRO = """# LLaVA-Med (G1) server on Colab

This notebook loads **G1** (`microsoft/llava-med-v1.5-mistral-7b` @ `91bb16c1`) **once** with the frozen runtime
(`colab_runtime.py` md5 `8c6f5923`, `LlavaBackend` unchanged), prompt **C1** (`3bf99f50`) and the frozen decoding settings
(greedy, `num_beams` 1, `max_new_tokens` 256, seed 0). It serves one request at a time: **one uploaded image plus one
retrieved Library B caption** in, one description out. Retrieval (FUSION3-v1 over Library B, k1, reranking off) runs on
your laptop, not here. The notebook holds no test data and writes nothing to Drive.

**Steps**
1. Colab Secrets (key icon, left bar): add `APP1_G1_TOKEN` with the value from `data/secrets/app1_g1_token.txt` (made by `python app/make_token.py`)
   on your laptop, and switch on notebook access. The token is never printed or saved by this notebook.
2. Runtime > Change runtime type > **L4** GPU. Then **Runtime > Run all**.
3. Wait for the **G1 READY** banner in section 3 (first run: install a few minutes, weights download and load about
   5 to 10 minutes). A self-test generation on a synthetic image runs right after load.
4. Section 4, the tunnel, is **off** (`ENABLE_TUNNEL = False`). Turn it on only after approving it (see below): set
   `ENABLE_TUNNEL = True` in section 0 and run sections 0 and 4 again. It prints the `https://...trycloudflare.com` URL and
   sends nothing through it; on the laptop, start the backend with `--approve-g1-origin <that URL>` and Connect. The
   laptop client checks the tunnel (ready, live, complete frozen configuration) before any image is sent.
5. Section 5 is a localhost health check you can rerun at any time.
6. Section 6 is a **manual** shutdown: Run all skips it. Set `CONFIRM_STOP = True` in that cell and run it to stop.

**Why a tunnel.** `localhost` on your laptop and `localhost` on this Colab VM are different machines, and Colab accepts
no inbound connections. A Cloudflare quick tunnel (`cloudflared`, no account) gives the server a temporary public HTTPS
URL. **What passes through Cloudflare:** each uploaded image (base64), the one retrieved caption, the generated
description, timing and config fields, and the bearer token in the `Authorization` header. TLS ends at Cloudflare's edge,
so Cloudflare can technically see that content. Anyone who learns the URL still gets `401` without the token. The URL
changes every time the tunnel starts and dies with the session. Do not upload images you may not share with a third party.
"""

CONFIG = r'''ENABLE_TUNNEL = False  # set True only after you approve the Cloudflare quick tunnel (see the text above)
PORT = 8601
APP = "/content/app1"
ENVS = "/content/envs"
PY = f"{ENVS}/G1/bin/python"
SERVER_LOG = f"{APP}/g1_server.log"
TUNNEL_LOG = f"{APP}/cloudflared.log"
REPO = ["https://github.com/microsoft/LLaVA-Med", "30697ca50b5c29a8e955c99330b259776aef27b9", "/content/LLaVA-Med"]
INSTALL = ["pip install -e . --no-deps",
           "pip install transformers==4.36.2 huggingface_hub==0.20.3 accelerate==0.21.0 timm==0.9.12 einops==0.6.1 einops-exts==0.0.4 sentencepiece shortuuid protobuf"]
REQUIRES = {"transformers": "4.36.2", "accelerate": "0.21.0"}  # pins used in the reported test run; refused if different
RECORD_ONLY = {"torch": "2.14.1+cu130"}  # the reported test run; recorded and shown if different, not refused
CLOUDFLARED = ("2024.12.2", "https://github.com/cloudflare/cloudflared/releases/download/2024.12.2/cloudflared-linux-amd64")
'''

HELPERS = r'''import base64, datetime, hashlib, json, os, re, shutil, subprocess, sys, time, urllib.request

FILES = __FILES__


def md5(b):
    return hashlib.md5(b).hexdigest()


def run(cmd, cwd=None, env=None):
    """Stream a shell command; raise on a nonzero exit so Run all stops here."""
    print(f"$ {cmd}")
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"exit {p.returncode}: {cmd}")


def stage_env(extra=None):
    e = dict(os.environ)
    e["PATH"] = os.path.dirname(PY) + os.pathsep + e.get("PATH", "")
    e["VIRTUAL_ENV"] = f"{ENVS}/G1"
    e.pop("PYTHONHOME", None)
    e.update(extra or {})
    return e


def health(url, token, timeout=10):
    req = urllib.request.Request(url.rstrip("/") + "/health", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


os.makedirs(APP, exist_ok=True)
for name, (want, b64) in FILES.items():
    raw = base64.b64decode(b64)
    if md5(raw) != want:
        raise RuntimeError(f"embedded {name} md5 {md5(raw)} != {want}")
    with open(os.path.join(APP, name), "wb") as f:
        f.write(raw)
print("files written and md5-checked:", {k: v[0][:8] for k, v in FILES.items()})
gpu = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True)
if gpu.returncode != 0 or not gpu.stdout.strip():
    raise RuntimeError("no GPU: Runtime > Change runtime type > L4")
print("GPU:", gpu.stdout.strip())
'''

INSTALL_CELL = r'''ready = f"{ENVS}/G1/.app1_ready.json"
plan = {"repo": REPO, "install": INSTALL}
if os.path.exists(ready) and json.load(open(ready)).get("plan") == plan:
    print("G1 environment ready; reused")
else:
    if os.path.exists(f"{ENVS}/G1"):
        shutil.rmtree(f"{ENVS}/G1")
    run(f"python3 -m venv --system-site-packages --without-pip {ENVS}/G1")
    with open(f"{ENVS}/G1/bin/pip", "w", newline="\n") as f:  # chr(64) is the shell's all-arguments sign
        f.write(f'#!/bin/sh\nexec "{PY}" -m pip "$' + chr(64) + '"\n')
    os.chmod(f"{ENVS}/G1/bin/pip", 0o755)
    url, commit, path = REPO
    if not os.path.exists(path):
        run(f"git clone {url} {path}")
    run(f"git checkout {commit}", cwd=path)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True).stdout.strip()
    if head != commit:
        raise RuntimeError(f"{path} is at {head}, not {commit}")
    for cmd in INSTALL:
        run(f"{PY} -m {cmd}", cwd=path, env=stage_env())
code = ("import importlib.metadata as m, json\nout = {}\nfor p in %r:\n    try:\n        out[p] = m.version(p)\n"
        "    except m.PackageNotFoundError:\n        out[p] = None\nprint(json.dumps(out))" % sorted({*REQUIRES, *RECORD_ONLY}))
v = json.loads(subprocess.run([PY, "-c", code], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
wrong = {p: [v.get(p), w] for p, w in REQUIRES.items() if v.get(p) != w}
if wrong:
    if os.path.exists(ready):
        os.remove(ready)
    raise RuntimeError(f"G1 environment pins differ {wrong}; nothing loaded. Run all again to rebuild the environment")
json.dump({"plan": plan, "versions": v}, open(ready, "w"))
drift = {p: [v.get(p), w] for p, w in RECORD_ONLY.items() if v.get(p) != w}
print("versions ok:", v, "| differs from the reported test run (recorded, not refused):" if drift else "", drift or "")
'''

START = r'''from google.colab import userdata

TOKEN = userdata.get("APP1_G1_TOKEN")  # Colab Secrets; never printed
if not TOKEN or len(TOKEN) < 32:
    raise RuntimeError("add APP1_G1_TOKEN (from data/secrets/app1_g1_token.txt) in Colab Secrets and allow notebook access")
LOCAL = f"http://127.0.0.1:{PORT}"
try:
    h = health(LOCAL, TOKEN, timeout=3)
    print("server already running:", h["status"])
except Exception:
    busy = subprocess.run("nvidia-smi --query-compute-apps=pid --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    if busy:
        raise RuntimeError(f"the GPU is in use by {busy}; run section 6 with CONFIRM_STOP = True, or restart the runtime")
    logf = open(SERVER_LOG, "a")
    SERVER = subprocess.Popen([PY, "g1_server.py", "--port", str(PORT)], cwd=APP, stdout=logf, stderr=subprocess.STDOUT,
                              env=stage_env({"APP1_G1_TOKEN": TOKEN}), start_new_session=True)
    print("server started, pid", SERVER.pid, "| log", SERVER_LOG)
t0, last = time.time(), ""
while True:
    try:
        h = health(LOCAL, TOKEN, timeout=5)
    except Exception as e:
        h = {"status": f"not answering yet ({type(e).__name__})"}
    if h.get("status") == "ready":
        break
    if h.get("status") == "failed":
        raise RuntimeError(f"G1 load failed: {h.get('error')}; see {SERVER_LOG}")
    tail = open(SERVER_LOG).read().strip().splitlines()[-1:] if os.path.exists(SERVER_LOG) else []
    if tail and tail[-1] != last:
        last = tail[-1]
        print(f"[{int(time.time() - t0)} s] {h['status']} | {last[:160]}")
    if time.time() - t0 > 3600:
        raise RuntimeError("G1 not ready after 60 min; see the log")
    time.sleep(10)

# self-test on a synthetic image (no real data); checks the full generate path once
from PIL import Image
import io, numpy as np
buf = io.BytesIO()
Image.fromarray((np.random.default_rng(0).random((224, 224, 3)) * 255).astype("uint8")).save(buf, "PNG")
req = urllib.request.Request(LOCAL + "/generate", method="POST", headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
                             data=json.dumps({"request_id": "selftest", "filename": "selftest.png", "image_b64": base64.b64encode(buf.getvalue()).decode(),
                                              "caption": "Synthetic self-test note."}).encode())
st = json.loads(urllib.request.urlopen(req, timeout=300).read())
cfg = h["config"]
print("\n" + "=" * 72)
print(f"G1 READY  {cfg['repo']} @ {cfg['revision'][:8]} | prompt {cfg['prompt']} | max_new_tokens {cfg['decoding']['max_new_tokens']}")
print(f"GPU {h['load']['env']['gpu']} | load {h['load']['load_seconds']} s | self-test {st['seconds']} s, {st['tokens']} tokens, stop {st['stop']}")
print("Next: section 4 (tunnel), only after you approve it.")
print("=" * 72)
'''

TUNNEL = r'''if not ENABLE_TUNNEL:
    print("Tunnel OFF. The G1 server answers only inside this VM. To connect your laptop, approve the Cloudflare quick tunnel,\n"
          "set ENABLE_TUNNEL = True in section 0, then run section 0 and this cell again.")
else:
    ver, url = CLOUDFLARED
    exe = f"{APP}/cloudflared-{ver}"
    if not os.path.exists(exe):
        run(f"curl -fsSL -o {exe} {url}")
        os.chmod(exe, 0o755)
    sha = hashlib.sha256(open(exe, "rb").read()).hexdigest()
    print("cloudflared", ver, "sha256", sha)
    running = subprocess.run(["pgrep", "-f", "cloudflared-"], capture_output=True, text=True).stdout.strip()
    if not running:
        open(TUNNEL_LOG, "w").close()
        TUNNEL_PROC = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", f"http://127.0.0.1:{PORT}"],
                                       stdout=open(TUNNEL_LOG, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    PUBLIC = None
    for _ in range(60):
        m = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", open(TUNNEL_LOG).read())
        if m:
            PUBLIC = m[-1]
            break
        time.sleep(2)
    if not PUBLIC:
        raise RuntimeError(f"no tunnel URL after 120 s; see {TUNNEL_LOG}")
    # no request through the tunnel from here: the token stays on this VM; the approved laptop client verifies the tunnel
    print("\n" + "=" * 72)
    print("Tunnel URL (approve it on the laptop with --approve-g1-origin, then Connect on the app page):")
    print(PUBLIC)
    print("Not checked from here; the laptop's preflight checks it (ready, live, complete frozen config).")
    print("=" * 72)
'''

HEALTH = r'''LOCAL = f"http://127.0.0.1:{PORT}"  # localhost only; the tunnel is verified by the laptop client
try:
    h = health(LOCAL, TOKEN)
    print(f"local: {h['status']} | requests served {h['requests']} | uptime {h['uptime_seconds']} s | "
          f"{h['config']['repo']} @ {h['config']['revision'][:8]}, prompt {h['config']['prompt']}")
except Exception as e:
    print(f"local: NOT ANSWERING ({type(e).__name__}: {str(e)[:120]})")
tunnel = subprocess.run(["pgrep", "-f", "cloudflared-"], capture_output=True, text=True).stdout.strip()
print("tunnel process:", "running" if tunnel else "not running", "| URL:", globals().get("PUBLIC") or "none")
print("last server log lines (no token, image or caption is ever logged):")
print("\n".join(open(SERVER_LOG).read().strip().splitlines()[-5:]))
'''

STOP = r'''CONFIRM_STOP = False  # manual shutdown: set True and run this cell only; Run all never stops the server
if not CONFIRM_STOP:
    print("Shutdown is manual and was skipped. To stop the G1 server and the tunnel: set CONFIRM_STOP = True in this cell and run it.")
else:
    subprocess.run(["pkill", "-f", "cloudflared-"])
    subprocess.run(["pkill", "-f", "g1_server.py"])
    PUBLIC = None
    time.sleep(3)
    print("stopped; GPU apps now:", subprocess.run("nvidia-smi --query-compute-apps=pid --format=csv,noheader", shell=True,
                                                     capture_output=True, text=True).stdout.strip() or "none")
'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def build():
    emb = {k: list(v) for k, v in files().items()}
    helpers = HELPERS.replace("__FILES__", json.dumps(emb, indent=0))
    cells = [md(INTRO), md("## 0. Settings"), code(CONFIG), md("## 1. Files (md5-checked) and GPU"), code(helpers),
             md("## 2. G1 environment (same pins as the reported test run)"), code(INSTALL_CELL),
             md("## 3. Start the G1 server, wait for G1 READY, self-test"), code(START),
             md("## 4. Tunnel to your laptop (off until you approve it)"), code(TUNNEL),
             md("## 5. Health check, localhost only (rerun any time)"), code(HEALTH),
             md("## 6. Manual shutdown (skipped by Run all; set CONFIRM_STOP = True to stop)"), code(STOP)]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    text = json.dumps(nb, indent=1) + "\n"
    if "\u2014" in text or "\u2013" in text:
        raise SystemExit("long dash in the notebook")
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = build()
    if a.check:
        same = os.path.exists(OUT) and open(OUT, encoding="utf-8").read() == text
        print("notebook check:", "ok" if same else "FAIL (differs from a fresh build)")
        sys.exit(0 if same else 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote", OUT, "md5", md5_bytes(text.encode()))
