"""FUSION3-v1: equal-weight reciprocal rank fusion of the PLIP, CONCH and Qwen3-VL image-to-image top 10s, then dedup-v1, k1.

Logic copied unchanged from the research code (fusion.py, libraries.py, retrieval_test858.py); tests/test_fusion.py
checks it against fixed cases.
"""

import hashlib
from fractions import Fraction

import numpy as np

ENCODERS = ("plip", "conch", "qwen3vl")
NOTE_MAX_WORDS = 60
FUSION3 = {"version": "fusion3-v1", "method": "reciprocal rank fusion, equal weights, three encoders", "c": 60, "depth": 10,
           "encoders": list(ENCODERS), "per_encoder_order": "exact top 10 by (-round(cosine, 6), row_id)",
           "score": "sum of 1 / (c + rank), exact rational arithmetic; absent from a top 10 contributes 0",
           "tie_break": ["higher RRF", "better PLIP rank (absent counts as depth + 1)", "row_id ascending"],
           "selection": "walk the fused order with dedup-v1, take k = 1 note, cut to 60 words", "reranking": "off"}
DEDUP_RULE = "dedup-v1: lowercase, collapse whitespace; skip a caption whose key was already taken"


def dedup_key(caption):
    return " ".join(str(caption).lower().split())


def cut(caption, n=NOTE_MAX_WORDS):
    return " ".join(str(caption).split()[:n])


def exact_order(sims, row_ids, k):
    """Exact top-k: -round(sim, 6), then row_id ascending."""
    rid_rank = np.argsort(np.argsort(np.array(row_ids, dtype=object)))
    order = np.lexsort((rid_rank, -np.round(sims.astype(np.float64), 6)))[:k]
    return [row_ids[j] for j in order]


def rrf_order(lists, c=FUSION3["c"], depth=FUSION3["depth"]):
    """lists: {encoder: [row_id, ...]} best first. Returns fused candidates (dicts), best first, and how rank 1 was decided."""
    ranks = {}
    for enc, ids in lists.items():
        if len(ids) != len(set(ids)):
            raise ValueError(f"{enc}: duplicate ids in its candidate list")
        for r, i in enumerate(ids[:depth], 1):
            ranks.setdefault(i, {})[enc] = r
    out = []
    for i, rk in ranks.items():
        score = sum((Fraction(1, c + rk[e]) for e in rk), Fraction(0))
        out.append({"row_id": i, "ranks": {e: rk.get(e) for e in lists}, "rrf": score,
                    "key": (-score, rk.get("plip", depth + 1), i)})
    out.sort(key=lambda d: d["key"])
    decided = "single candidate"
    if len(out) > 1:
        a, b = out[0]["key"], out[1]["key"]
        decided = next(n for n, x, y in zip(("rrf", "plip rank tie-break", "row_id"), a, b) if x != y)
    return out, decided


def independent_rrf(lists, c=60, depth=10):
    """Second implementation of the same order, used as a cross-check on every pick."""
    ranks = {e: {r: i for i, r in enumerate(lst[:depth], 1)} for e, lst in lists.items()}
    cand = sorted({r for rk in ranks.values() for r in rk})
    score = {r: sum((Fraction(1, c + rk[r]) for rk in ranks.values() if r in rk), Fraction(0)) for r in cand}
    return sorted(cand, key=lambda r: (-score[r], ranks["plip"].get(r, depth + 1), r))


def take_notes(ranked_rows, row_pos, keys, captions, k=1, exclude=None):
    """Walk ranked row ids, skipping repeated caption keys and the excluded row; returns notes and rows used."""
    seen, notes, used = set(), [], []
    for r in ranked_rows:
        j = row_pos[r]
        if r == exclude or keys[j] in seen:
            continue
        seen.add(keys[j])
        notes.append(cut(captions[j]))
        used.append(r)
        if len(notes) == k:
            break
    return notes, used


def random_first(row_ids, query_id, seed=0):
    """The random-note control (grid random rule at k1): first row of an md5-seeded permutation."""
    s = int(hashlib.md5(f"{seed}:{query_id}".encode()).hexdigest()[:8], 16)
    return row_ids[int(np.random.default_rng(s).permutation(len(row_ids))[0])]
