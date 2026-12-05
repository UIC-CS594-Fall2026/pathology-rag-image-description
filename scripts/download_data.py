"""Download PathVQA (train) and ARCH from their official sources into data/raw/, each file sha256-checked.

Usage:  python scripts/download_data.py --accept-licences            download (about 6.2 GB; ARCH books_set is 5.3 GB)
        python scripts/download_data.py --accept-licences --from DIR use copies you already have (DIR/path-vqa/data, DIR/arch)
        python scripts/download_data.py --check                      verify what is on disk; exit 1 if anything is missing
Downloads resume from a .part file. Nothing from these datasets is redistributed by this repo.
"""

import argparse
import os
import shutil
import sys
import urllib.request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline import paths as P
from pipeline.sources import ARCH, PATHVQA


def targets():
    for name, (sha, size) in PATHVQA["files"].items():
        yield "pathvqa", name, os.path.join(P.PATHVQA_RAW, name), sha, size, None
    for name, (url, sha, size) in ARCH["files"].items():
        yield "arch", name, os.path.join(P.ARCH_RAW, name), sha, size, url


def ok(path, sha, size, full=True):
    return os.path.exists(path) and os.path.getsize(path) == size and (not full or P.sha256_file(path) == sha)


def fetch_url(url, dest, size):
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={"User-Agent": "s2-setup", **({"Range": f"bytes={have}-"} if have else {})})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
        done = have if r.status == 206 else 0
        for block in iter(lambda: r.read(1 << 22), b""):
            f.write(block)
            done += len(block)
            print(f"\r  {done / 1e9:.2f} / {size / 1e9:.2f} GB", end="", flush=True)
    print()
    os.replace(part, dest)


def fetch_pathvqa(name):
    from huggingface_hub import hf_hub_download
    hf_hub_download(PATHVQA["repo"], name, repo_type="dataset", revision=PATHVQA["revision"], local_dir=P.PATHVQA_RAW)


def from_local(src_root, kind, name, dest):
    src = os.path.join(src_root, "path-vqa" if kind == "pathvqa" else "arch", name)
    if not os.path.exists(src):
        raise SystemExit(f"{src} not found")
    try:
        os.link(src, dest)  # same volume: no extra disk
    except OSError:
        shutil.copyfile(src, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-licences", action="store_true")
    ap.add_argument("--from", dest="src")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        bad = [n for _, n, p, s, z, _ in targets() if not ok(p, s, z)]
        print("raw data:", "ok" if not bad else f"missing or wrong: {bad}")
        sys.exit(1 if bad else 0)
    for d in (PATHVQA, ARCH):
        print(f"{d['name']}\n  {d['page']}\n  licence: {d['licence']}\n  cite: {d['citation']}")
    if not a.accept_licences:
        sys.exit("read the terms above, then rerun with --accept-licences")
    for kind, name, dest, sha, size, url in targets():
        if ok(dest, sha, size):
            print(f"ok   {name}")
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest):
            os.remove(dest)
        print(f"get  {name} ({size / 1e6:,.0f} MB)")
        if a.src:
            from_local(a.src, kind, name, dest)
        elif kind == "pathvqa":
            fetch_pathvqa(name)
        else:
            fetch_url(url, dest, size)
        if not ok(dest, sha, size):
            sys.exit(f"{name}: sha256 or size differs from the pinned source file")
    print("raw data: ok (all files match the pinned sha256)")


if __name__ == "__main__":
    main()
