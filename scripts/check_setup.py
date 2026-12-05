"""One command to check a finished setup: bundle, models, library, Qwen venv and tokens. Exit 1 if anything is missing.

Usage:  python scripts/check_setup.py [--full]     --full also re-hashes every model weight file (slower)
"""

import argparse
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from pipeline import paths as P

ap = argparse.ArgumentParser()
ap.add_argument("--full", action="store_true")
a = ap.parse_args()
steps = [("bundle", [sys.executable, "scripts/fetch_bundle.py", "--check"]),
         ("models", [sys.executable, "scripts/download_models.py", "--check"]) if a.full else None,
         ("library", [sys.executable, "scripts/build_library.py", "--verify"]),
         ("caption search", [sys.executable, "app/backend/caption_search.py", "--verify"]),
         ("live token", [sys.executable, "app/make_token.py", "--check"])]
bad = []
print(f"data folder: {P.DATA}")
for name, cmd in filter(None, steps):
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {name}: {(r.stdout.strip().splitlines() or [''])[-1][:150]}")
    if r.returncode:
        bad.append(name)
if not a.full:
    from pipeline.models import MODELS, weights_ok
    for n in MODELS:
        ok = weights_ok(n, full=False)
        print(f"{'ok  ' if ok else 'FAIL'} model {n} (size check; --full for sha256)")
        bad += [] if ok else [n]
ok = os.path.exists(P.VENV_QWEN_PY)
print(f"{'ok  ' if ok else 'FAIL'} Qwen venv python: {P.VENV_QWEN_PY}")
bad += [] if ok else ["qwen venv"]
print("setup check:", "ok" if not bad else f"FAIL {bad}")
sys.exit(1 if bad else 0)
