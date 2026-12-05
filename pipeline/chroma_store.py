"""Chroma vector store for Library B: one persistent HNSW collection per encoder, built from the bundle vectors.

Usage:  python -m pipeline.chroma_store --build            create the three collections in data/chroma (skips existing ones)
        python -m pipeline.chroma_store --verify 500       Chroma top 10 vs exact NumPy top 10 for 500 library queries; exit 1 if any differ
        python -m pipeline.chroma_store --query ROW_ID     FUSION3-v1 pick for one library image through Chroma (itself excluded)
The research pipeline retrieved through these collections; the app searches the same vectors exactly in memory, which
gave the identical pick for all 831 validation images (results/equivalence.json).
"""

import argparse
import json
import sys

import numpy as np

from pipeline import fusion as F
from pipeline import library as L
from pipeline import paths as P

HNSW = {"space": "cosine", "ef_construction": 800, "max_neighbors": 64, "num_threads": 1}  # research settings
FETCH = 64  # Chroma top 64, re-sorted by (-round(sim, 6), row_id), first 10 kept


def client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=P.CHROMA, settings=Settings(anonymized_telemetry=False))


def name(enc):
    return f"libB-{enc}-{L.ROWS_MD5[:8]}"


def build():
    c, rows = client(), list(L.bundle_rows().row_id)
    have = {x.name for x in c.list_collections()}
    for enc in F.ENCODERS:
        if name(enc) in have:
            print(f"exists {name(enc)}")
            continue
        v = L.load_vectors(enc)
        coll = c.create_collection(name(enc), configuration={"hnsw": {**HNSW, "ef_search": len(rows)}}, embedding_function=None)
        step = c.get_max_batch_size()
        for s in range(0, len(rows), step):
            coll.add(ids=rows[s:s + step], embeddings=v[s:s + step])
        print(f"built  {name(enc)}: {coll.count():,} vectors")


def collections():
    c = client()
    return {e: c.get_collection(name(e)) for e in F.ENCODERS}


def chroma_top(coll, qvecs, k=F.FUSION3["depth"]):
    r = coll.query(query_embeddings=np.asarray(qvecs, dtype=np.float32), n_results=FETCH, include=["distances"])
    out = []
    for ids, ds in zip(r["ids"], r["distances"]):
        ranked = sorted(((i, 1.0 - d) for i, d in zip(ids, ds)), key=lambda t: (-round(t[1], 6), t[0]))
        out.append([i for i, _ in ranked[:k]])
    return out


def fused_pick(colls, qv, keys, caps, pos, exclude=None):
    lists = {e: chroma_top(colls[e], [qv[e]])[0] for e in F.ENCODERS}
    order = [d["row_id"] for d in F.rrf_order(lists)[0]]
    note, used = F.take_notes(order, pos, keys, caps, k=1, exclude=exclude)
    return used[0], note[0], lists


def verify(n):
    """Library images as queries (each excluded from its own pick): the FUSION3 k1 pick through Chroma must equal the
    exact NumPy pick; per-encoder top 10 differences are reported with the largest exact-cosine gap they involve."""
    t = L.library_table()
    rows = list(t.row_id)
    pos = {r: i for i, r in enumerate(rows)}
    keys, caps = t.key.to_numpy(), t.caption.to_numpy()
    pick = np.random.default_rng(0).choice(len(rows), n, replace=False)
    colls, mats = collections(), {e: L.load_vectors(e) for e in F.ENCODERS}
    got = {e: chroma_top(colls[e], mats[e][pick]) for e in F.ENCODERS}
    diff, gap, same = {e: 0 for e in F.ENCODERS}, {e: 0.0 for e in F.ENCODERS}, 0
    for qi, j in enumerate(pick):
        sims = {e: mats[e] @ mats[e][j] for e in F.ENCODERS}
        exact = {e: F.exact_order(sims[e], rows, 10) for e in F.ENCODERS}
        for e in F.ENCODERS:
            if got[e][qi] != exact[e]:
                diff[e] += 1
                gap[e] = max(gap[e], max(abs(float(sims[e][pos[a]] - sims[e][pos[b]])) for a, b in zip(got[e][qi], exact[e])))
        picks = [F.take_notes([d["row_id"] for d in F.rrf_order(ls)[0]], pos, keys, caps, exclude=rows[j])[1][0]
                 for ls in ({e: got[e][qi] for e in F.ENCODERS}, exact)]
        same += picks[0] == picks[1]
    print(json.dumps({"queries": n, "fused_pick_equal": same, "top10_lists_differing": diff,
                      "largest_exact_cosine_gap_in_a_swap": {e: float(f"{g:.2e}") for e, g in gap.items()}}))
    return same == n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", type=int)
    ap.add_argument("--query")
    a = ap.parse_args()
    if a.build:
        build()
    if a.verify:
        ok = verify(a.verify)
        print("chroma verify:", "ok" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if a.query:
        t = L.library_table()
        pos = {r: j for j, r in enumerate(t.row_id)}
        j = pos[a.query]
        qv = {e: L.load_vectors(e)[j] for e in F.ENCODERS}
        rid, note, lists = fused_pick(collections(), qv, t.key.to_numpy(), t.caption.to_numpy(), pos, exclude=a.query)
        print(json.dumps({"query": a.query, "pick": rid, "note": note, "lists": lists}, indent=1))
