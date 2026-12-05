"""Download the pinned PLIP, CONCH and Qwen3-VL-Embedding-2B snapshots into data/models/<name>/, sha256-checked.

Usage:  python scripts/download_models.py                 all three (about 5.7 GB)
        python scripts/download_models.py --only conch    one model
        python scripts/download_models.py --check         verify the weights on disk; exit 1 if any is missing or differs
CONCH is gated: request access at https://huggingface.co/MahmoodLab/CONCH, then run `hf auth login` (or set HF_TOKEN).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.models import MODELS, model_dir, weights_ok

PATTERNS = {"plip": None, "conch": ["pytorch_model.bin", "*.json", "*.md"], "qwen3vl": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(MODELS))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    names = [a.only] if a.only else list(MODELS)
    if a.check:
        bad = [n for n in names if not weights_ok(n)]
        print("models:", "ok" if not bad else f"missing or wrong: {bad}")
        sys.exit(1 if bad else 0)
    from huggingface_hub import snapshot_download
    for n in names:
        m = MODELS[n]
        if weights_ok(n):
            print(f"ok   {n}")
            continue
        print(f"get  {n}: {m['repo']} @ {m['revision'][:8]} ({m['bytes'] / 1e9:.1f} GB); licence: {m['licence']}")
        try:
            snapshot_download(m["repo"], revision=m["revision"], local_dir=model_dir(n), allow_patterns=PATTERNS[n])
        except Exception as e:
            hint = " (gated: request access on Hugging Face, then hf auth login)" if m["gated"] else ""
            sys.exit(f"{n}: download failed: {type(e).__name__}: {str(e)[:200]}{hint}")
        if not weights_ok(n):
            sys.exit(f"{n}: weights differ from the pinned sha256")
        print(f"ok   {n}")


if __name__ == "__main__":
    main()
