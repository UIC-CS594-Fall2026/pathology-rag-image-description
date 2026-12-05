"""Maintainer only: the repo's retrieval (bundle + rebuilt library) reproduces the frozen research picks.

Usage:  python scripts/maintainer/check_equivalence.py --research C:/594_data --project <research project folder> [--chroma]
Replays the 831 validation images from their cached research query vectors through pipeline.library.LibraryB (exact NumPy)
and, with --chroma, through the Chroma collections; every pick, note and top 10 must equal the recorded research picks.
Writes results/equivalence.json; exits 1 on any difference.
"""

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline import fusion as F
from pipeline import library as L
from pipeline import paths as P

STAGE2_B = ("system2/reports/stage2/retrieval/fusion3-s2-retr-B-e8a7901a76.json", "f6097fa13be37792326a6cba43175ef8",
            "08a3370f512f1fbb7383bc3f53c0d2a6")
QWEN = (("system2/vectors/qwen3vl_emb2b/8f10f15083/vectors.npz", "018c78957f5cbe971ba3455277fb8a11"),
        ("system2/vectors/qwen3vl_emb2b_val631/e9f8ebc782/vectors.npz", "2d046a2c72b540646bcd5a85ec590964"))
PC = {"plip": ("vectors/pathvqa_images.npz", "9e975dd83567ff5d87017f1e881329c0"),
      "conch": ("system2/vectors/conch/pathvqa_images.npz", "609a96295a98b587127d0111fdc60948")}


def pinned(path, want):
    if P.md5_file(path) != want:
        raise SystemExit(f"{path} differs from its pin")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--chroma", action="store_true")
    a = ap.parse_args()
    rec = json.load(open(pinned(os.path.join(a.project, STAGE2_B[0]), STAGE2_B[1]), encoding="utf-8"))
    s2 = json.load(open(pinned(rec["output"], STAGE2_B[2]), encoding="utf-8"))
    ids = sorted(s2)
    q = {}
    for e, (rel, want) in PC.items():
        z = np.load(pinned(os.path.join(a.research, rel), want), allow_pickle=True)
        v = dict(zip([str(i) for i in z["ids"]], z["vectors"]))
        q[e] = {i: v[i] for i in ids}
    qv = {}
    for rel, want in QWEN:
        z = np.load(pinned(os.path.join(a.research, rel), want))
        qv.update(zip([str(i) for i in z["ids"]], z["vectors"]))
    q["qwen3vl"] = {i: qv[f"pathvqa:{i}"] for i in ids}
    lib = L.LibraryB()
    out, bad = {"run_id": f"equivalence-{datetime.datetime.now():%Y%m%dT%H%M%S}", "images": len(ids)}, []
    t = time.time()
    same = lists = ties = differing = 0
    for i in ids:
        r = lib.retrieve({e: q[e][i] for e in F.ENCODERS})
        want = s2[i]["selection"]["fusion3"]
        ok = r["row_id"] == want["row_id"] and r["note"] == want["note"]
        same += ok
        lists += all(r["lists"][e] == s2[i]["lists"][e] for e in F.ENCODERS)
        sims = lib.similarities({e: q[e][i] for e in F.ENCODERS})
        for e in F.ENCODERS:
            if r["lists"][e] != s2[i]["lists"][e]:
                ties += all(a == b or abs(float(sims[e][lib.pos[a]] - sims[e][lib.pos[b]])) < 1e-6
                            for a, b in zip(r["lists"][e], s2[i]["lists"][e]))
                differing += 1
        if not ok:
            bad.append(f"exact {i}")
    if ties != differing:
        bad.append(f"{differing - ties} top 10 lists differ beyond rounding ties")
    out["exact_numpy"] = {"pick_and_note_equal": same, "all_three_top10_equal": lists,
                          "differing_lists": differing, "of_which_rounding_ties_below_1e-6": ties,
                          "ms_per_query": round(1000 * (time.time() - t) / len(ids), 2)}
    g = np.max(np.stack([q["conch"][i] for i in ids]).astype(np.float32) @ lib.guard.T, axis=1)
    out["test_guard"] = {"validation_max_cos_to_test": round(float(g.max()), 4), "validation_refused_at_0.998": int((g >= 0.998).sum()),
                         "test_self_cos": round(lib.guard_max(lib.guard[0]), 4)}
    if out["test_guard"]["validation_refused_at_0.998"] or out["test_guard"]["test_self_cos"] < 0.998:
        bad.append("test guard")
    if a.chroma:
        from pipeline import chroma_store as CS
        colls, same, t = CS.collections(), 0, time.time()
        for i in ids:
            rid, note, _ = CS.fused_pick(colls, {e: q[e][i] for e in F.ENCODERS}, lib.keys, lib.caps, lib.pos)
            want = s2[i]["selection"]["fusion3"]
            same += rid == want["row_id"] and note == want["note"]
        out["chroma"] = {"pick_and_note_equal": same, "ms_per_query": round(1000 * (time.time() - t) / len(ids), 2)}
        if same != len(ids):
            bad.append(f"chroma {len(ids) - same} differ")
    out["reference"] = {"artifact": os.path.basename(rec["output"]), "md5": STAGE2_B[2], "record": os.path.basename(STAGE2_B[0])}
    out["passed"] = not bad
    out["failures"] = bad[:20]
    os.makedirs(os.path.join(P.REPO, "results"), exist_ok=True)
    with open(os.path.join(P.REPO, "results", "equivalence.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
