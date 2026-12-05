"""Maintainer only: build the release bundle from the research data (read only). Users never run this.

Usage:  python scripts/maintainer/make_bundle.py --research C:/594_data --project <research project folder> --out DIR
Writes DIR/bundle/ (rows.tsv, plip.npy, conch.npy, qwen3vl.npy, test_guard_conch.npy, MANIFEST.json) and DIR/s2-bundle-v1.zip.
No image and no caption text goes into the bundle: rows.tsv holds row IDs and md5s of each caption and its dedup key.
"""

import argparse
import datetime
import hashlib
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline import fusion as F
from pipeline import library as L
from pipeline import paths as P

SOURCE_PINS = {"plip/pathvqa": ("vectors/pathvqa_images.npz", "9e975dd83567ff5d87017f1e881329c0"),
               "plip/arch": ("vectors/arch_images.npz", "2351eaad2114ac11a351b7c11590d758"),
               "conch/pathvqa": ("system2/vectors/conch/pathvqa_images.npz", "609a96295a98b587127d0111fdc60948"),
               "conch/arch": ("system2/vectors/conch/arch_images.npz", "1c87dca0ba71f6fc11f820f236c63f0a"),
               "qwen3vl": ("system2/vectors/qwen3vl_emb2b/8f10f15083/vectors.npz", "018c78957f5cbe971ba3455277fb8a11")}
TEST_IDS = ("system2/manifests/test_full_ids.txt", "ebc3167f45c3053be0d519828809bbd0")
REMOVED = "system2/reports/library_b/arch_ids_removed.txt"


def research_rows(research, project):
    """Library B exactly as the research reader built it (PathVQA filtered to train inside the reader)."""
    p = pd.read_parquet(os.path.join(research, "corpus", "pathvqa_captioned_open_only.parquet"),
                        columns=["image_id", "split", "caption"], filters=[("split", "==", "train")])
    p = p[p.caption.fillna("").str.strip() != ""].assign(corpus="pathvqa", source="pathvqa-train")
    a = pd.read_parquet(os.path.join(research, "corpus", "arch_captioned.parquet"), columns=["image_id", "source", "caption"])
    gone = {x.strip() for x in open(os.path.join(project, REMOVED), encoding="utf-8") if x.strip()}
    a = a[~a.image_id.isin(gone) & (a.caption.fillna("").str.strip() != "")].assign(corpus="arch")
    out = pd.concat([p, a]).sort_values(["corpus", "image_id"]).reset_index(drop=True)
    out["row_id"] = out.corpus + ":" + out.image_id
    out["key"] = out.caption.map(F.dedup_key)
    if len(out) != L.N_ROWS or L.rows_md5(out.row_id, out.key) != L.ROWS_MD5:
        raise SystemExit("research rows differ from the frozen Library B identity")
    return out


def npz(research, name):
    rel, want = SOURCE_PINS[name]
    path = os.path.join(research, rel)
    if P.md5_file(path) != want:
        raise SystemExit(f"{path} differs from its pin {want}")
    z = np.load(path, allow_pickle=True)
    return dict(zip([str(i) for i in z["ids"]], z["vectors"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = research_rows(a.research, a.project)
    bdir = os.path.join(a.out, "bundle")
    if os.path.exists(bdir):
        raise SystemExit(f"{bdir} exists; refusing to overwrite")
    os.makedirs(bdir)
    mats = {}
    for enc in ("plip", "conch"):
        vec = {f"{c}:{i}": v for c in ("pathvqa", "arch") for i, v in npz(a.research, f"{enc}/{c}").items()}
        mats[enc] = np.stack([vec[r] for r in rows.row_id]).astype(np.float32)
        if enc == "conch":
            tpath = os.path.join(a.project, TEST_IDS[0])
            if P.md5_file(tpath) != TEST_IDS[1]:
                raise SystemExit("test id list differs from its pin")
            test = [x.strip() for x in open(tpath, encoding="utf-8") if x.strip()]
            guard = np.stack([vec[f"pathvqa:{q}"] for q in test]).astype(np.float32)
    q = npz(a.research, "qwen3vl")
    mats["qwen3vl"] = np.stack([q[r] for r in rows.row_id]).astype(np.float32)
    for e, m in mats.items():
        np.save(os.path.join(bdir, f"{e}.npy"), m)
    np.save(os.path.join(bdir, "test_guard_conch.npy"), guard)
    t = pd.DataFrame({"row_id": rows.row_id, "corpus": rows.corpus, "image_id": rows.image_id, "source": rows.source,
                      "caption_md5": rows.caption.map(L.text_md5), "key_md5": rows.key.map(L.text_md5)})
    t.to_csv(os.path.join(bdir, "rows.tsv"), sep="\t", index=False, lineterminator="\n")
    files = {f: {"bytes": os.path.getsize(os.path.join(bdir, f)), "sha256": P.sha256_file(os.path.join(bdir, f))}
             for f in sorted(os.listdir(bdir))}
    man = {"bundle": L.BUNDLE_VERSION, "created": datetime.datetime.now().isoformat(timespec="seconds"),
           "rows": len(rows), "rows_md5": L.ROWS_MD5, "captions_md5": L.captions_md5(rows.row_id, rows.caption),
           "counts": rows.corpus.value_counts().to_dict(), "test_guard": {"images": len(guard), "encoder": "conch",
           "meaning": "CONCH vectors of the 858 held-out PathVQA test images; an upload with cosine >= 0.998 is refused"},
           "dims": {e: int(m.shape[1]) for e, m in mats.items()}, "order": "rows.tsv order (corpus, image_id)",
           "provenance": {k: v[1] for k, v in SOURCE_PINS.items()}, "files": files,
           "contains": "row IDs, caption and key md5s, image vectors, test-guard fingerprints; no images, no captions"}
    with open(os.path.join(bdir, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    zpath = os.path.join(a.out, f"{L.BUNDLE_VERSION}.zip")
    with zipfile.ZipFile(zpath, "x", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(bdir)):
            z.write(os.path.join(bdir, f), f)
    print(json.dumps({"rows": man["rows"], "counts": man["counts"], "captions_md5": man["captions_md5"],
                      "zip": zpath, "zip_bytes": os.path.getsize(zpath), "zip_sha256": P.sha256_file(zpath)}, indent=1))


if __name__ == "__main__":
    main()
