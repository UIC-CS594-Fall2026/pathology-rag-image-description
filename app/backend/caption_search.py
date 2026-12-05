"""Keyword search over Library B captions. A match means "this caption mentions the search term".

Usage:  python app/backend/caption_search.py --q TERM    one search from the command line
        python app/backend/caption_search.py --verify    reference count check (adenocarcinoma: 283, 37 PathVQA); exit 1 on failure
Rule: whole words or a whole phrase, case-insensitive; spaces and hyphens between words are interchangeable. Library B has
no cancer-type label: a match is a caption mention, never a diagnosis label, and no match means unknown. No model, no G1.
"""

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline import library as L
from pipeline import paths as P

RULE = {"version": "caption-search-v1", "match": "whole words or whole phrase, case-insensitive; spaces and hyphens between "
                                                  "words are interchangeable (signet ring = signet-ring)",
        "term": "2 to 60 characters: letters, digits, spaces, hyphens, apostrophes; starts and ends with a letter or digit",
        "meaning": "this caption mentions the search term; not a diagnosis label; no match means unknown",
        "order": "row_id ascending", "page": 20}
TERM_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 '\-]{0,58}[A-Za-z0-9]$")
REFERENCE = {"adenocarcinoma": {"total": 283, "pathvqa": 37}}


def thumb_name(row_id):
    return row_id.replace(":", "_") + ".jpg"


def pattern(term):
    t = " ".join(str(term).split())
    if not TERM_OK.match(t):
        raise ValueError("search term: 2 to 60 letters, digits, spaces, hyphens or apostrophes")
    words = [w for w in re.split(r"[\s\-]+", t) if w]
    return re.compile(r"\b" + r"[\s\-]+".join(re.escape(w) for w in words) + r"\b", re.IGNORECASE), t


class CaptionIndex:
    def __init__(self):
        t = L.library_table()
        self.rows = [{"row_id": r, "source": c, "caption": str(x), "path": os.path.join(P.LIBRARY, p)}
                     for r, c, x, p in zip(t.row_id, t.corpus, t.caption, t.image_path)]
        self.by_id = {r["row_id"]: r for r in self.rows}
        self.thumbs = os.path.isdir(P.THUMBS)

    def thumb_path(self, row_id):
        p = os.path.join(P.THUMBS, thumb_name(row_id))
        return p if os.path.exists(p) else None

    def search(self, term, offset=0, limit=20):
        rx, t = pattern(term)
        t0 = time.perf_counter()
        hits = [(r, m.start(), m.end()) for r in self.rows for m in [rx.search(r["caption"])] if m]
        by_source = {"pathvqa": sum(h[0]["source"] == "pathvqa" for h in hits), "arch": sum(h[0]["source"] == "arch" for h in hits)}
        page = []
        for r, a, b in hits[offset: offset + limit]:
            cap = r["caption"]
            page.append({"row_id": r["row_id"], "source": r["source"], "caption": cap,
                         "match": {"start": a, "end": b, "text": cap[a:b]},
                         "phrase": {"before": cap[max(0, a - 70):a], "match": cap[a:b], "after": cap[b:b + 70],
                                    "cut_before": a > 70, "cut_after": b + 70 < len(cap)},
                         "thumb_url": f"/api/library-thumb/{r['row_id']}", "image_url": f"/api/library-image/{r['row_id']}"})
        return {"term": t, "total": len(hits), "by_source": by_source, "offset": offset, "limit": limit, "results": page,
                "library_rows": len(self.rows), "rule": RULE, "search_ms": round(1000 * (time.perf_counter() - t0), 1)}


def verify():
    idx, out = CaptionIndex(), {}
    for term, want in REFERENCE.items():
        r = idx.search(term, 0, 1)
        out[term] = {"total": r["total"], "pathvqa": r["by_source"]["pathvqa"], "expected": want,
                     "equal": r["total"] == want["total"] and r["by_source"]["pathvqa"] == want["pathvqa"]}
    ok = all(v["equal"] for v in out.values())
    print(json.dumps(out, indent=1))
    print("caption search verify:", "ok" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--q")
    a = ap.parse_args()
    if a.verify:
        sys.exit(0 if verify() else 1)
    if a.q:
        r = CaptionIndex().search(a.q, 0, 5)
        print(json.dumps({k: r[k] for k in ("term", "total", "by_source", "search_ms")}, indent=1))
        for x in r["results"]:
            print(f"- {x['row_id']}: ...{x['phrase']['before'][-40:]}[{x['phrase']['match']}]{x['phrase']['after'][:40]}...")
