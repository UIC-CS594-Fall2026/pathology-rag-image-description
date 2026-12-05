"""Library B: 10,151 captioned reference images (PathVQA train + ARCH) and their PLIP, CONCH and Qwen3-VL vectors.

The release bundle holds row IDs, vectors, test-guard fingerprints and checksums (no images, no captions). Captions and
images are rebuilt locally by scripts/build_library.py and must match the bundle's per-row caption checksums.
"""

import hashlib
import json
import os

import numpy as np
import pandas as pd

from pipeline import fusion as F
from pipeline import paths as P

BUNDLE_VERSION = "s2-bundle-v1"
ROWS_MD5 = "db8ecc45523628bb6d99f3cf9f6170d9"  # md5 of "row_id\tdedup key" lines, the frozen Library B identity
N_ROWS = 10151
DIMS = {"plip": 512, "conch": 512, "qwen3vl": 2048}


def rows_md5(row_ids, keys):
    return hashlib.md5("\n".join(f"{r}\t{k}" for r, k in zip(row_ids, keys)).encode()).hexdigest()


def captions_md5(row_ids, captions):
    return hashlib.md5("\n".join(f"{r}\t{c}" for r, c in zip(row_ids, captions)).encode()).hexdigest()


def text_md5(s):
    return hashlib.md5(str(s).encode("utf-8")).hexdigest()


def manifest(bundle=P.BUNDLE):
    path = os.path.join(bundle, "MANIFEST.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing; run python scripts/fetch_bundle.py first")
    m = json.load(open(path, encoding="utf-8"))
    if m.get("bundle") != BUNDLE_VERSION or m.get("rows_md5") != ROWS_MD5:
        raise SystemExit(f"{path} is not the {BUNDLE_VERSION} bundle for Library B rows {ROWS_MD5[:8]}")
    return m


def verify_bundle(bundle=P.BUNDLE, quick=False):
    """Every listed file present with its size (and sha256 unless quick). Returns a list of problems."""
    m, bad = manifest(bundle), []
    for name, info in m["files"].items():
        p = os.path.join(bundle, name)
        if not os.path.exists(p) or os.path.getsize(p) != info["bytes"]:
            bad.append(f"{name}: missing or wrong size")
        elif not quick and P.sha256_file(p) != info["sha256"]:
            bad.append(f"{name}: sha256 differs")
    return bad


def bundle_rows(bundle=P.BUNDLE):
    r = pd.read_csv(os.path.join(bundle, "rows.tsv"), sep="\t", dtype=str, keep_default_na=False)
    if len(r) != N_ROWS or not r.row_id.is_unique:
        raise SystemExit("bundle rows.tsv is not 10,151 unique rows")
    return r


def load_vectors(name, bundle=P.BUNDLE):
    v = np.load(os.path.join(bundle, f"{name}.npy"))
    if v.dtype != np.float32 or not np.isfinite(v).all():
        raise SystemExit(f"{name}.npy: not finite float32")
    return v


def library_table():
    """The locally built Library B table, checked row by row against the bundle."""
    if not os.path.exists(P.LIBRARY_TABLE):
        raise SystemExit(f"{P.LIBRARY_TABLE} missing; run python scripts/build_library.py")
    t = pd.read_parquet(P.LIBRARY_TABLE)
    b = bundle_rows()
    if list(t.row_id) != list(b.row_id):
        raise SystemExit("library table rows differ from the bundle rows (rebuild with scripts/build_library.py)")
    if rows_md5(t.row_id, t.key) != ROWS_MD5 or captions_md5(t.row_id, t.caption) != manifest()["captions_md5"]:
        raise SystemExit("library captions differ from the bundle checksums")
    return t


class LibraryB:
    """Rows, captions, image paths and the three library matrices; loaded once. Search is exact (NumPy)."""

    def __init__(self):
        bad = verify_bundle(quick=True)
        if bad:
            raise SystemExit(f"bundle check failed: {bad}")
        t = library_table()
        self.row_ids = list(t.row_id)
        self.pos = {r: j for j, r in enumerate(self.row_ids)}
        self.keys, self.caps = t.key.to_numpy(), t.caption.to_numpy()
        self.paths = {r: os.path.join(P.LIBRARY, p) for r, p in zip(t.row_id, t.image_path)}
        self.mats = {e: load_vectors(e) for e in F.ENCODERS}
        self.guard = load_vectors("test_guard_conch")
        for e, m in self.mats.items():
            if m.shape != (N_ROWS, DIMS[e]) or np.abs(np.linalg.norm(m, axis=1) - 1).max() > 1e-2:
                raise SystemExit(f"{e}: library matrix shape or norm is wrong")
        if self.guard.shape != (858, 512):
            raise SystemExit("test guard fingerprints must be 858 x 512")

    def identity(self):
        m = manifest()
        return {**F.FUSION3, "library": "B", "k": 1, "rows": len(self.row_ids), "rows_md5": ROWS_MD5,
                "bundle": m["bundle"], "files_sha256": {k: v["sha256"][:12] for k, v in m["files"].items()}}

    def guard_max(self, conch_vec):
        return float((self.guard @ conch_vec.astype(np.float32)).max())

    def similarities(self, qv):
        return {e: self.mats[e] @ np.asarray(qv[e], dtype=np.float32) for e in F.ENCODERS}

    def retrieve(self, qv, exclude=None):
        """qv: {encoder: unit vector}. The k1 pick with its caption, the fused list and per-encoder top 10s."""
        sims = self.similarities(qv)
        lists = {e: F.exact_order(sims[e], self.row_ids, F.FUSION3["depth"]) for e in F.ENCODERS}
        fused, decided = F.rrf_order(lists)
        order = [d["row_id"] for d in fused]
        if F.independent_rrf(lists) != order:
            raise RuntimeError("fused order differs from the second RRF implementation")
        note, used = F.take_notes(order, self.pos, self.keys, self.caps, k=1, exclude=exclude)
        rid = used[0]
        j = self.pos[rid]
        return {"row_id": rid, "source": rid.split(":", 1)[0], "image_id": rid.split(":", 1)[1], "note": note[0],
                "caption": str(self.caps[j]), "caption_md5": text_md5(self.caps[j]),
                "fused_position": order.index(rid) + 1, "rank1_decided_by": decided,
                "ranks": next(d["ranks"] for d in fused if d["row_id"] == rid),
                "similarity": {e: round(float(sims[e][j]), 6) for e in F.ENCODERS},
                "top1_similarity": {e: round(float(sims[e][self.pos[lists[e][0]]]), 6) for e in F.ENCODERS},
                "lists": lists, "fused": [{"row_id": d["row_id"], "ranks": d["ranks"], "rrf": float(d["rrf"])} for d in fused]}
