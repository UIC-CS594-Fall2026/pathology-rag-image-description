"""Fetch the release bundle (row IDs, vectors, test-guard fingerprints, checksums) and unpack it into data/bundle/.

Usage:  python scripts/fetch_bundle.py               download the GitHub Release asset (sha256-checked)
        python scripts/fetch_bundle.py --zip PATH    use a zip you already have (same check)
        python scripts/fetch_bundle.py --check       verify data/bundle file by file; exit 1 on any difference
"""

import argparse
import os
import shutil
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline import library as L
from pipeline import paths as P
from pipeline.sources import BUNDLE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        bad = L.verify_bundle()
        print("bundle:", "ok" if not bad else f"FAIL {bad}")
        sys.exit(1 if bad else 0)
    zpath = a.zip
    if not zpath:
        if not BUNDLE["url"]:
            sys.exit("no release URL set in pipeline/sources.py yet; pass --zip PATH")
        zpath = os.path.join(P.DATA, BUNDLE["file"])
        os.makedirs(P.DATA, exist_ok=True)
        print(f"get  {BUNDLE['url']} ({BUNDLE['bytes'] / 1e6:.0f} MB)")
        with urllib.request.urlopen(urllib.request.Request(BUNDLE["url"], headers={"User-Agent": "s2-setup"}), timeout=60) as r, \
                open(zpath + ".part", "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        os.replace(zpath + ".part", zpath)
    if os.path.getsize(zpath) != BUNDLE["bytes"] or P.sha256_file(zpath) != BUNDLE["sha256"]:
        sys.exit(f"{zpath}: size or sha256 differs from the pinned bundle")
    stage = P.BUNDLE + ".staging"
    shutil.rmtree(stage, ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        if any(os.path.isabs(n) or ".." in n or "/" in n for n in z.namelist()):
            sys.exit("unexpected paths in the bundle zip")
        z.extractall(stage)
    bad = L.verify_bundle(stage)
    if bad:
        sys.exit(f"bundle check failed: {bad}")
    shutil.rmtree(P.BUNDLE, ignore_errors=True)
    os.replace(stage, P.BUNDLE)
    print(f"bundle: ok ({L.N_ROWS:,} rows) in {P.BUNDLE}")


if __name__ == "__main__":
    main()
