"""Live encoders against the bundle, and the low-match refusal on synthetic non-pathology images. Exits 1 on failure.

Usage:  python tests/test_live_encoders.py [--n 8] [--photo PATH ...]
Needs data and models (setup done). Library images re-encoded live must match their bundle vectors (cosine >= 0.99 for
each encoder) and, excluded from their own pick, must not be refused as low match. Synthetic images are reported.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "app", "backend"), os.path.join(HERE, "..")]
import encoders_live as EL
import retrieval as RB


def synthetic(folder):
    rng = np.random.default_rng(0)
    W = H = 512
    imgs = {}

    def new(color=(255, 255, 255)):
        return Image.new("RGB", (W, H), color)

    im = new()
    d = ImageDraw.Draw(im)
    d.arc((60, 80, 460, 480), 200, 330, fill=(240, 210, 40), width=70)  # banana-like yellow arc on white
    imgs["yellow arc on white"] = im
    imgs["solid yellow"] = new((235, 200, 50))
    g = np.linspace(0, 255, W, dtype=np.uint8)
    imgs["blue to green gradient"] = Image.fromarray(np.stack([np.tile(g[::-1], (H, 1)) // 3, np.tile(g, (H, 1)), np.tile(g[::-1], (H, 1))], -1))
    imgs["rgb noise"] = Image.fromarray((rng.random((H, W, 3)) * 255).astype("uint8"))
    cb = ((np.indices((H, W)) // 64).sum(0) % 2 * 255).astype("uint8")
    imgs["checkerboard"] = Image.fromarray(np.stack([cb] * 3, -1))
    im = new()
    d = ImageDraw.Draw(im)
    for y in range(40, 480, 40):
        d.text((30, y), "the quick brown fox jumps over the lazy dog", fill=(0, 0, 0))
    imgs["black text on white"] = im
    im = new((135, 190, 235))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 330, W, H), fill=(60, 140, 60))
    d.ellipse((380, 40, 470, 130), fill=(250, 230, 120))
    imgs["sky, grass and sun"] = im
    im = new((240, 240, 240))
    d = ImageDraw.Draw(im)
    for _ in range(25):
        x, y, r = rng.integers(0, W), rng.integers(0, H), rng.integers(15, 60)
        d.ellipse((x - r, y - r, x + r, y + r), fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    imgs["coloured circles"] = im
    blob = np.full((H, W, 3), (235, 200, 225), dtype=float)  # pink and purple blotches: H&E-like colours, no tissue
    for _ in range(300):
        x, y, r = rng.integers(0, W), rng.integers(0, H), rng.integers(3, 12)
        yy, xx = np.ogrid[:H, :W]
        blob[(yy - y) ** 2 + (xx - x) ** 2 < r * r] = (110, 60, 150)
    imgs["H&E-coloured blotches (no tissue)"] = Image.fromarray(blob.astype("uint8"))
    paths = {}
    for name, im in imgs.items():
        p = os.path.join(folder, f"{len(paths):02d}.png")
        im.save(p)
        paths[name] = p
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--photo", action="append", default=[])
    a = ap.parse_args()
    lib, enc, bad, rows = RB.LibraryB(), EL.Encoders(), [], []
    tmp = tempfile.mkdtemp(prefix="s2_live_")
    try:
        for j in np.random.default_rng(0).choice(len(lib.row_ids), a.n, replace=False):
            rid = lib.row_ids[j]
            v, _ = enc.encode(lib.paths[rid])
            cos = {e: round(float(np.dot(v[e], lib.mats[e][j])), 5) for e in RB.ENCS}
            r = lib.retrieve(v, exclude=rid)
            rows.append({"image": rid[:24], "cos_live_vs_bundle": cos, "low_match": r["low_match"]})
            if min(cos.values()) < 0.99 or r["low_match"]:
                bad.append(f"{rid}: {cos}, low match {r['low_match']}")
        for name, p in [*synthetic(tmp).items(), *(("photo " + os.path.basename(p)[:28], p) for p in a.photo)]:
            v, _ = enc.encode(p)
            r = lib.retrieve(v)
            rows.append({"image": name, "qwen_top1": r["top1_similarity"]["qwen3vl"], "low_match": r["low_match"]})
    finally:
        enc.close()
        shutil.rmtree(tmp, ignore_errors=True)
    for x in rows:
        print(json.dumps(x))
    print(f"rule: refuse if Qwen top-1 < {RB.LOW_MATCH['thresholds']['qwen3vl']}; synthetic results are reported, not asserted")
    print("live encoder test:", "ok" if not bad else f"FAIL {bad}")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
