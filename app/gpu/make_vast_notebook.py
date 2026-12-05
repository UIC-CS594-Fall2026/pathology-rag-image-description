"""Build app/gpu/g1_vast.ipynb: the G1 server notebook for a rented Vast.ai GPU (PyTorch (Vast) image).

Usage:  python app/gpu/make_vast_notebook.py            write the Vast notebook (the Colab notebook is untouched)
        python app/gpu/make_vast_notebook.py --check    rebuild in memory; exit 1 if it differs from the file
Built from the Colab builder's cells with asserted replacements only: same embedded files (frozen runtime, prompts, G1
server), same pins, same tunnel, localhost-only health and manual shutdown. Differences: /workspace paths, the token from
a hidden prompt, a G1 environment that sees the image's PyTorch through a .pth file, and a 20 GB GPU memory check.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_colab_notebook as C

OUT = os.path.join(C.REPO, "app", "gpu", "g1_vast.ipynb")

INTRO = """# LLaVA-Med (G1) server on a Vast.ai GPU

Same server as the Colab notebook: **G1** (`microsoft/llava-med-v1.5-mistral-7b` @ `91bb16c1`) loaded **once** with the
frozen runtime (`colab_runtime.py` md5 `8c6f5923`, `LlavaBackend` unchanged), prompt **C1** (`3bf99f50`), greedy decoding,
`max_new_tokens` 256, seed 0. One uploaded image plus one retrieved Library B caption in, one description out. Retrieval
runs on your laptop. No test data is here. Only the GPU type and the PyTorch build differ from the reported test run (recorded).

**Rent (billing starts at once)**
1. Vast.ai > Search: On-Demand, 1 GPU with **24 GB** (e.g. RTX 3090), verified, reliability 0.98 or more.
2. Template **PyTorch (Vast)**, launch mode **Jupyter**, disk about **60 GB**. Rent.
3. Instances page: wait for Running, then **Open** (Jupyter). Upload this notebook (Upload button) and open it.

**Run**
4. **Run All**. Section 3 shows a hidden box: paste the token from `data/secrets/app1_g1_token.txt` on your laptop
   (the live token from `python app/make_token.py`, not the stand-in token) and press Enter. It is kept in memory only; never printed or saved.
5. Wait for **G1 READY** in section 3 (install a few minutes, weights download about 3 to 5 minutes, load about 2).
6. Section 4, the tunnel, is **off** (`ENABLE_TUNNEL = False`). Turn it on only after approving it: set
   `ENABLE_TUNNEL = True` in section 0, run sections 0 and 4. With `NGROK_DOMAIN` blank (default) section 4 starts a
   Cloudflare quick tunnel (no account) and prints a new `https://...trycloudflare.com` URL each time. With
   `NGROK_DOMAIN` set to your own free static ngrok domain, it asks for your ngrok authtoken in a hidden box and serves
   that domain, the same every session. Start the laptop backend with `--approve-g1-origin` set to the URL; the laptop
   checks the tunnel.

**Finish (billing continues until you Destroy)**
7. Section 6 is a **manual** shutdown: set `CONFIRM_STOP = True` there and run it.
8. Vast.ai > **Instances** > **Destroy** this instance. Closing the browser or Jupyter does **not** stop billing; Stop
   still bills for the disk. Nothing here needs keeping: results and run records are on your laptop.

**What passes through the tunnel (ngrok or Cloudflare):** each uploaded image, the one retrieved caption, the
description, timing and config fields, and the bearer token in the `Authorization` header. TLS ends at the tunnel
provider, so it can technically see that content. Without the token the server answers `401`.
"""


NGROK = r'''if ENABLE_TUNNEL and globals().get("TUNNEL_KIND", "cloudflare") == "ngrok":
    import getpass, tarfile
    exe = f"{APP}/ngrok"
    if not os.path.exists(exe):
        run(f"curl -fsSL -o {APP}/ngrok.tgz {NGROK_TGZ}")
        with tarfile.open(f"{APP}/ngrok.tgz") as t:
            t.extract("ngrok", APP, filter="data")
        os.chmod(exe, 0o755)
    print(subprocess.run([exe, "version"], capture_output=True, text=True).stdout.strip(),
          "| sha256", hashlib.sha256(open(exe, "rb").read()).hexdigest())
    if not globals().get("NGROK_AUTH"):  # hidden box; passed to ngrok only through its environment, never printed or saved
        NGROK_AUTH = getpass.getpass("Paste your ngrok authtoken (hidden), then Enter: ").strip()
    subprocess.run(["pkill", "-f", "cloudflared-"])  # one tunnel at a time
    subprocess.run(["pkill", "-f", f"{exe} http"])
    time.sleep(1)

    def ngrok_start(flag):
        open(NGROK_LOG, "w").close()
        return subprocess.Popen([exe, "http", str(PORT), f"{flag}=https://{NGROK_DOMAIN}", "--log=stdout", "--log-format=logfmt"],
                                stdout=open(NGROK_LOG, "a"), stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, "NGROK_AUTHTOKEN": NGROK_AUTH})

    NGROK_PROC, PUBLIC = ngrok_start("--url"), None
    for i in range(40):
        log = open(NGROK_LOG).read()
        if NGROK_PROC.poll() is not None and "unknown flag" in log and i < 3:
            NGROK_PROC = ngrok_start("--domain")  # older ngrok builds name the flag --domain
            continue
        m = re.findall(r"url=(https://[a-z0-9.-]+)", log)
        if m and NGROK_DOMAIN in m[-1]:
            PUBLIC = m[-1]
            break
        if NGROK_PROC.poll() is not None:
            break
        time.sleep(2)
    if not PUBLIC:
        print(open(NGROK_LOG).read().replace(NGROK_AUTH, "***")[-2000:])
        raise RuntimeError("ngrok tunnel did not start; the log above says why (authtoken masked)")
    print("\n" + "=" * 72)
    print("ngrok tunnel URL (the same every session):", PUBLIC)
    print("Not checked from here; the laptop's preflight checks it.")
    print("=" * 72)
'''


def swap(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"replacement anchor not found exactly once: {old[:70]!r}")
    return text.replace(old, new)


def cells():
    config = C.CONFIG
    for old, new in (('APP = "/content/app1"', 'APP = "/workspace/app1"'), ('ENVS = "/content/envs"', 'ENVS = "/workspace/envs"'),
                     ('"/content/LLaVA-Med"]', '"/workspace/LLaVA-Med"]')):
        config = swap(config, old, new)
    config += "MIN_VRAM_GB = 20  # G1 peaked at 16.07 GB on an L4 in the reported test run\n"
    config += ('NGROK_DOMAIN = ""  # your own free static ngrok domain (authtoken asked in a hidden box); blank = Cloudflare quick tunnel\n'
               'TUNNEL_KIND = "ngrok" if NGROK_DOMAIN else "cloudflare"\n'
               'NGROK_TGZ = "https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz"  # ngrok official Linux build\n'
               'NGROK_LOG = f"{APP}/ngrok.log"\n')

    helpers = swap(C.HELPERS, 'print("GPU:", gpu.stdout.strip())\n',
                   'print("GPU:", gpu.stdout.strip())\n'
                   'mib = int(re.findall(r"(\\d+) MiB", gpu.stdout)[0])\n'
                   'if mib / 1024 < MIN_VRAM_GB:\n'
                   '    raise RuntimeError(f"{mib} MiB GPU memory is below {MIN_VRAM_GB} GB; G1 will not fit. Destroy this instance and rent a 24 GB GPU")\n'
                   'import importlib.util\n'
                   'if importlib.util.find_spec("torch") is None:\n'
                   '    raise RuntimeError("no PyTorch in this Jupyter kernel; use the PyTorch (Vast) template")\n')

    install = swap(C.INSTALL_CELL, '    run(f"python3 -m venv --system-site-packages --without-pip {ENVS}/G1")\n',
                   '    run(f"{sys.executable} -m venv --without-pip {ENVS}/G1")  # same Python as the image\'s PyTorch\n'
                   '    import sysconfig\n'
                   '    g1_site = subprocess.run([PY, "-c", "import sysconfig; print(sysconfig.get_paths()[\'purelib\'])"],\n'
                   '                             capture_output=True, text=True, check=True).stdout.strip()\n'
                   '    with open(os.path.join(g1_site, "vast_image_site.pth"), "w") as f:  # image packages after the pins; addsitedir also runs\n'
                   '        f.write("import site; site.addsitedir(%r)\\n" % sysconfig.get_paths()["purelib"])  # their .pth files (distutils shim)\n')
    install = swap(install, '        run(f"{PY} -m {cmd}", cwd=path, env=stage_env())\n',
                   '        run(f"{PY} -m {cmd}", cwd=path, env=stage_env())\n'
                   '    run(f"{PY} -c \\"import torch, transformers, llava; print(\'torch\', torch.__version__, \'cuda\', torch.cuda.is_available(), '
                   '\'transformers\', transformers.__version__)\\"")\n')

    install = swap(install, '        run(f"git clone {url} {path}")\n',
                   '        run(f"git clone {url} {path}", env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})  # code only; skip example images\n')
    tunnel = NGROK + "else:\n" + "".join("    " + ln if ln.strip() else ln for ln in C.TUNNEL.splitlines(keepends=True))
    start = swap(C.START, '''from google.colab import userdata

TOKEN = userdata.get("APP1_G1_TOKEN")  # Colab Secrets; never printed
if not TOKEN or len(TOKEN) < 32:
    raise RuntimeError("add APP1_G1_TOKEN (from data/secrets/app1_g1_token.txt) in Colab Secrets and allow notebook access")
''', '''import getpass

if not globals().get("TOKEN"):  # hidden prompt; kept in this kernel's memory only, never printed or saved
    TOKEN = getpass.getpass("Paste the live APP1_G1_TOKEN (hidden), then Enter: ").strip()
if not TOKEN or len(TOKEN) < 32:
    TOKEN = None
    raise RuntimeError("no valid token (32 or more characters from data/secrets/app1_g1_token.txt); run this cell again")
''')
    stop = swap(C.STOP, '                                                     capture_output=True, text=True).stdout.strip() or "none")',
                '                                                     capture_output=True, text=True).stdout.strip() or "none")\n'
                '    print("Now Vast.ai > Instances > Destroy this instance; until then it keeps billing.")')
    stop = swap(stop, '    subprocess.run(["pkill", "-f", "cloudflared-"])\n',
                '    subprocess.run(["pkill", "-f", "cloudflared-"])\n    subprocess.run(["pkill", "-f", f"{APP}/ngrok http"])\n')
    stop = swap(stop, 'print("Shutdown is manual and was skipped. To stop the G1 server and the tunnel: set CONFIRM_STOP = True in this cell and run it.")',
                'print("Shutdown is manual and was skipped. To stop: set CONFIRM_STOP = True in this cell and run it, then Destroy the instance on Vast.ai.")')
    health = swap(C.HEALTH, 'subprocess.run(["pgrep", "-f", "cloudflared-"]', 'subprocess.run(["pgrep", "-f", "cloudflared-|ngrok http"]')
    return config, helpers, install, start, stop, tunnel, health


def build():
    config, helpers, install, start, stop, tunnel, health = cells()
    emb = {k: list(v) for k, v in C.files().items()}
    helpers = helpers.replace("__FILES__", json.dumps(emb, indent=0))
    out = [C.md(INTRO), C.md("## 0. Settings"), C.code(config), C.md("## 1. Files (md5-checked), GPU memory and PyTorch"), C.code(helpers),
           C.md("## 2. G1 environment (same pins as the reported test run; sees the image's PyTorch)"), C.code(install),
           C.md("## 3. Paste the token (hidden), start the G1 server, wait for G1 READY, self-test"), C.code(start),
           C.md("## 4. Tunnel to your laptop (off until you approve it; Cloudflare unless NGROK_DOMAIN is set)"), C.code(tunnel),
           C.md("## 5. Health check, localhost only (rerun any time)"), C.code(health),
           C.md("## 6. Manual shutdown (skipped by Run All; set CONFIRM_STOP = True), then Destroy on Vast.ai"), C.code(stop)]
    nb = {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                     "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    text = json.dumps(nb, indent=1) + "\n"
    if "\u2014" in text or "\u2013" in text or "google.colab" in text or "/content/" in text:
        raise SystemExit("long dash, Colab import or Colab path in the Vast notebook")
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = build()
    if a.check:
        same = os.path.exists(OUT) and open(OUT, encoding="utf-8").read() == text
        print("vast notebook check:", "ok" if same else "FAIL (differs from a fresh build)")
        sys.exit(0 if same else 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote", OUT, "md5", C.md5_bytes(text.encode()))
