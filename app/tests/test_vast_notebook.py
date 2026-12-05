"""Offline test of the Vast notebook: no Vast, no GPU rental, no tunnel, no network. Exits 1 on any failure.

Usage:  python app/tests/test_vast_notebook.py
Checks: cells parse; embedded files equal the Colab notebook's; token prompt (hidden, never printed, short refused);
GPU memory check (24 GB passes, 16 GB refused); sections 4 to 6 as in the Colab notebook (stubs); and the .pth
environment trick on this laptop, from a venv that holds torch, as the Vast image does.
"""

import ast
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import test_binding as TB

VAST = "app/gpu/g1_vast.ipynb"
COLAB = "app/gpu/g1_colab.ipynb"
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from pipeline.paths import VENV_QWEN_PY as TORCH_VENV_PY  # any python with torch serves as the base


def files_of(nb):
    src = TB.cell(nb, "## 1.")
    return json.loads(src[src.index("FILES = ") + 8: src.index("\n\n\ndef md5")])


def run_quiet(src, ns):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(src, "<cell>", "exec"), ns)
    return out.getvalue()


def main():
    bad, rows = [], []
    nb, cnb = json.load(open(VAST, encoding="utf-8")), json.load(open(COLAB, encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    fv, fc = files_of(nb), files_of(cnb)
    rows.append(("embedded files", {k: v[0][:8] for k, v in fv.items()}, "equal to Colab" if fv == fc else "DIFFER", ""))
    if fv != fc:
        bad.append("embedded files differ from the Colab notebook")
    text = json.dumps(nb)
    if "google.colab" in text or "/content/" in text:
        bad.append("Colab-only code or path left in the Vast notebook")

    # token prompt: hidden, kept in memory, never printed; short input refused
    start = TB.cell(nb, "## 3.")
    head = start[: start.index("LOCAL = ")]
    secret = "s" * 43
    ns = {}
    with mock.patch("getpass.getpass", return_value=secret):
        out = run_quiet(head, ns)
    if ns.get("TOKEN") != secret or secret in out:
        bad.append("token not taken from the hidden prompt or printed")
    ns2 = {}
    with mock.patch("getpass.getpass", return_value="short"):
        try:
            run_quiet(head, ns2)
            bad.append("short token accepted")
        except RuntimeError:
            pass
    printed_token = [ln for ln in start.splitlines() if "print(" in ln and "TOKEN" in ln]
    rows.append(("token", "hidden prompt; kept in memory", f"short refused, TOKEN now {ns2.get('TOKEN')}", f"print lines with TOKEN: {len(printed_token)}"))
    if printed_token or ns2.get("TOKEN") is not None:
        bad.append("token handling")

    # GPU memory check inside section 1 (files written to a temp APP)
    helpers = TB.cell(nb, "## 1.")
    for gpu, ok in (("NVIDIA GeForce RTX 3090, 24576 MiB", True), ("Tesla T4, 16384 MiB", False)):
        tmp = tempfile.mkdtemp(prefix="app1_vast_")
        fake = types.SimpleNamespace(returncode=0, stdout=gpu + "\n")
        with mock.patch("subprocess.run", return_value=fake):
            try:
                run_quiet(helpers, {"APP": tmp, "ENVS": tmp, "PY": "x", "MIN_VRAM_GB": 20})
                passed = True
            except RuntimeError:
                passed = False
        written = sorted(os.listdir(tmp))
        shutil.rmtree(tmp, ignore_errors=True)
        rows.append(("GPU check", gpu, "passes" if passed else "refused", f"{len(written)} files written"))
        if passed != ok:
            bad.append(f"GPU check wrong for {gpu}")

    # sections 4 to 6 with the same stub harness as the Colab notebook
    saved = TB.NB
    TB.NB = VAST
    try:
        nb_bad, nb_rows = [], []
        TB.notebook_checks(nb_bad, nb_rows)
    finally:
        TB.NB = saved
    rows += nb_rows
    bad += nb_bad
    stop_skip = run_quiet(TB.cell(nb, "## 6."), {"subprocess": types.SimpleNamespace(run=lambda *a, **k: bad.append("stop ran"))})
    if "Destroy" not in stop_skip:
        bad.append("shutdown text does not mention Destroy")

    # ngrok path of section 4 (stubs): authtoken from the hidden box, only in ngrok's environment, never printed
    tmp = tempfile.mkdtemp(prefix="app1_ngrok_")
    try:
        auth, dom = "ngrok-authtoken-fixture-" + "x" * 20, "fixture-static-domain.ngrok-free.dev"
        log = os.path.join(tmp, "ngrok.log")
        open(os.path.join(tmp, "ngrok"), "wb").write(b"fixture binary")
        seen = {"env": None, "args": None, "pkill": []}

        class FakeProc:
            def __init__(self, args, env=None, **kw):
                seen["args"], seen["env"] = args, env
                open(log, "a").write(f'lvl=info msg="started tunnel" obj=tunnels name=command_line url=https://{dom}\n')

            def poll(self):
                return None

        def fake_run(args, **kw):
            if args[:1] == ["pkill"]:
                seen["pkill"].append(args[-1])
            return types.SimpleNamespace(stdout="3.x fixture", returncode=0)

        ns = {"subprocess": types.SimpleNamespace(run=fake_run, Popen=FakeProc, STDOUT=-2), "os": os, "re": __import__("re"),
              "time": types.SimpleNamespace(sleep=lambda s: None), "hashlib": __import__("hashlib"), "APP": tmp, "PORT": 8601,
              "ENABLE_TUNNEL": True, "TUNNEL_KIND": "ngrok", "NGROK_DOMAIN": dom, "NGROK_LOG": log, "NGROK_TGZ": "x",
              "run": lambda *a, **k: bad.append("ngrok downloaded although present")}
        with mock.patch("getpass.getpass", return_value=auth):
            out = run_quiet(TB.cell(nb, "## 4."), ns)
        env_ok = (seen["env"] or {}).get("NGROK_AUTHTOKEN") == auth and not any(auth in a for a in seen["args"])
        rows.append(("ngrok path", ns.get("PUBLIC"), f"authtoken in env only: {env_ok}", f"printed: {auth in out}; pkill {seen['pkill']}"))
        if ns.get("PUBLIC") != f"https://{dom}" or not env_ok or auth in out or "cloudflared-" not in seen["pkill"]:
            bad.append(f"ngrok path: url {ns.get('PUBLIC')}, env ok {env_ok}, printed {auth in out}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # the .pth trick: a venv made from a venv that holds torch must import torch, with its own site-packages first
    tmp = tempfile.mkdtemp(prefix="app1_pth_")
    try:
        g1 = os.path.join(tmp, "G1")
        subprocess.run([TORCH_VENV_PY, "-m", "venv", "--without-pip", g1], check=True)
        py = os.path.join(g1, "Scripts", "python.exe")
        q = "import sysconfig; print(sysconfig.get_paths()['purelib'])"
        g1_site = subprocess.run([py, "-c", q], capture_output=True, text=True, check=True).stdout.strip()
        base_site = subprocess.run([TORCH_VENV_PY, "-c", q], capture_output=True, text=True, check=True).stdout.strip()
        before = subprocess.run([py, "-c", "import torch"], capture_output=True, text=True).returncode
        with open(os.path.join(g1_site, "vast_image_site.pth"), "w") as f:
            f.write("import site; site.addsitedir(%r)\n" % base_site)  # same line the notebook writes
        # a marker .pth in the base site stands in for setuptools' distutils shim: it must run
        marker = os.path.join(base_site, "zz_app1_test_marker.pth")
        with open(marker, "w") as f:
            f.write("import os; os.environ['APP1_PTH_RAN'] = '1'\n")
        probe = ("import sys, os, torch, transformers, pip; p=[os.path.normcase(x) for x in sys.path]; "
                 f"print(p.index(os.path.normcase({g1_site!r})) < p.index(os.path.normcase({base_site!r})), torch.__version__, transformers.__version__, "
                 "'base .pth ran' if os.environ.get('APP1_PTH_RAN') else 'base .pth NOT run')")
        r = subprocess.run([py, "-c", probe], capture_output=True, text=True)
        rows.append(("env trick", f"torch without .pth: {'fails' if before else 'imports'}", f"with .pth: {r.stdout.strip() or r.stderr[-120:]}",
                     "(own site first, torch, transformers)"))
        if before == 0 or r.returncode != 0 or not r.stdout.startswith("True"):
            bad.append(f"env trick: {r.stderr[-300:]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for row in rows:
        print(" | ".join(str(x) for x in row))
    print("app1 vast notebook test:", "FAIL " + "; ".join(bad) if bad else "ok")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
