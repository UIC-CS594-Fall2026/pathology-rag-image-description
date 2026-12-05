"""Build Library B locally from the official raw files: images, captions and thumbnails, checked against the bundle.

Usage:  python scripts/build_library.py            build (about 10 to 20 minutes; reads data/raw, writes data/library)
        python scripts/build_library.py --verify   re-check the table, images and thumbnails; exit 1 on any problem
Every caption must equal its bundle md5, and the whole table must reproduce the frozen rows_md5 and captions_md5.
Needs the bundle (scripts/fetch_bundle.py) and the PLIP tokenizer (scripts/download_models.py --only plip).
"""

import argparse
import collections
import glob
import hashlib
import io
import json
import os
import sys
import time
import zipfile

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline import captions as C
from pipeline import fusion as F
from pipeline import library as L
from pipeline import paths as P
from pipeline.models import require

THUMB_PX, THUMB_Q, JPEG_Q = 256, 85, 95
ARCH_SETS = (("books_set.zip", "books_set"), ("pubmed_set.zip", "pubmed_set"))


def save_jpeg(raw, path):
    from PIL import Image
    if not os.path.exists(path):
        Image.open(io.BytesIO(raw)).convert("RGB").save(path, quality=JPEG_Q)


def pathvqa(want):
    """Train images keyed by md5 of their bytes; QA pairs normalised and de-duplicated in file order."""
    import pyarrow.parquet as pq
    qa, blobs = collections.defaultdict(list), {}
    files = sorted(glob.glob(os.path.join(P.PATHVQA_RAW, "data", "train-*.parquet")))
    if len(files) != 7:
        raise SystemExit(f"expected 7 PathVQA train files in {P.PATHVQA_RAW}/data; run scripts/download_data.py")
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["image", "question", "answer"]):
            for row in batch.to_pylist():
                raw = row["image"]["bytes"]
                key = hashlib.md5(raw).hexdigest()
                qa[key].append((C.norm(row["question"]), C.norm(row["answer"])))
                if key in want:
                    blobs.setdefault(key, raw)
    out = {}
    os.makedirs(os.path.join(P.IMAGES, "pathvqa"), exist_ok=True)
    for key in want:
        if key not in blobs:
            raise SystemExit(f"PathVQA image {key} not found in the train files")
        rel = f"images/pathvqa/{key}.jpg"
        save_jpeg(blobs[key], os.path.join(P.LIBRARY, rel))
        out[key] = (C.synthesise_open_only(list(dict.fromkeys(qa[key]))), rel)
    return out


def arch(want):
    out = {}
    os.makedirs(os.path.join(P.IMAGES, "arch"), exist_ok=True)
    for archive, inner in ARCH_SETS:
        with zipfile.ZipFile(os.path.join(P.ARCH_RAW, archive)) as zf:
            meta = json.loads(zf.read(f"{inner}/captions.json").decode("utf-8"))
            members = {e.split("/")[-1].split(".")[0]: e for e in zf.namelist()
                       if f"{inner}/images/" in e and not e.endswith("/") and "__MACOSX" not in e}
            for entry in meta.values():
                uuid, cap = entry["uuid"], (entry.get("caption") or "").strip()
                if uuid not in want or uuid not in members or not cap:
                    continue
                rel = f"images/arch/{uuid}.jpg"
                with zf.open(members[uuid]) as h:
                    save_jpeg(h.read(), os.path.join(P.LIBRARY, rel))
                out[uuid] = (C.clean_arch(cap), rel)
        print(f"  {archive}: {len(out):,} ARCH rows so far", flush=True)
    return out


def thumbnails(t):
    from PIL import Image
    os.makedirs(P.THUMBS, exist_ok=True)
    for i, (rid, rel) in enumerate(zip(t.row_id, t.image_path)):
        out = os.path.join(P.THUMBS, rid.replace(":", "_") + ".jpg")
        if not os.path.exists(out):
            with Image.open(os.path.join(P.LIBRARY, rel)) as im:
                im = im.convert("RGB")
                im.thumbnail((THUMB_PX, THUMB_PX))
                im.save(out, "JPEG", quality=THUMB_Q)
        if i % 2500 == 0:
            print(f"  thumbnails {i:,}/{len(t):,}", flush=True)


def build():
    t0 = time.time()
    b = L.bundle_rows()
    man = L.manifest()
    tok = C.load_tokenizer(require("plip"))
    print("PathVQA train ...", flush=True)
    pv = pathvqa(set(b.image_id[b.corpus == "pathvqa"]))
    print("ARCH ...", flush=True)
    ar = arch(set(b.image_id[b.corpus == "arch"]))
    got = {**{f"pathvqa:{k}": v for k, v in pv.items()}, **{f"arch:{k}": v for k, v in ar.items()}}
    missing = [r for r in b.row_id if r not in got]
    if missing:
        raise SystemExit(f"{len(missing)} Library B rows not found in the raw data, e.g. {missing[:3]}")
    caps = C.truncate([got[r][0] for r in b.row_id], tok)
    t = pd.DataFrame({"row_id": b.row_id, "corpus": b.corpus, "image_id": b.image_id, "caption": caps,
                      "image_path": [got[r][1] for r in b.row_id]})
    t["key"] = t.caption.map(F.dedup_key)
    wrong = [r for r, c, m in zip(t.row_id, t.caption, b.caption_md5) if L.text_md5(c) != m]
    if wrong:
        raise SystemExit(f"{len(wrong)} captions differ from the bundle md5s, e.g. {wrong[:3]}; check the raw files and the "
                         "transformers version (the PLIP tokenizer cuts long captions)")
    if L.rows_md5(t.row_id, t.key) != L.ROWS_MD5 or L.captions_md5(t.row_id, t.caption) != man["captions_md5"]:
        raise SystemExit("table checksums differ from the frozen Library B identity")
    t.to_parquet(P.LIBRARY_TABLE, index=False)
    thumbnails(t)
    print(f"library: ok ({len(t):,} rows, captions and rows_md5 equal the bundle) in {time.time() - t0:.0f} s -> {P.LIBRARY}")


def verify():
    t = L.library_table()  # rows, rows_md5 and captions_md5 checked here
    bad = [r for r, p in zip(t.row_id, t.image_path) if not os.path.exists(os.path.join(P.LIBRARY, p))]
    thumbs = [r for r in t.row_id if not os.path.exists(os.path.join(P.THUMBS, r.replace(":", "_") + ".jpg"))]
    print("library verify:", "ok" if not bad and not thumbs else f"FAIL {len(bad)} images and {len(thumbs)} thumbnails missing",
          f"({len(t):,} rows)")
    return not bad and not thumbs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    if ap.parse_args().verify:
        sys.exit(0 if verify() else 1)
    build()
