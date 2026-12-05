"""Caption search test through the API (no model, no G1, no network). Exits 1 on any failure.

Usage:  python app/tests/test_search.py
Checks reference counts, a second token-based count, paging, whole-word behaviour, refusals, Library B images only,
the search log, and time to the first page.
"""

import json
import os
import re
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "backend")]
import caption_search as CS
import server as SV
from fastapi.testclient import TestClient


def token_count(rows, term):
    """Second implementation: alphanumeric tokens, the term's tokens as a contiguous run."""
    want = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", term.lower())
    n = 0
    for r in rows:
        toks = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", r["caption"].lower())
        n += any(toks[i:i + len(want)] == want for i in range(len(toks) - len(want) + 1))
    return n


def main():
    bad, rows = [], []
    tmp = tempfile.mkdtemp(prefix="app1_search_")
    SV.DATA = tmp
    SV.OBJ.update(cap=CS.CaptionIndex(), lib=None, enc=None)
    SV.STATE["search"] = "ready"
    c = TestClient(SV.app)
    cap = SV.OBJ["cap"]

    r = c.get("/api/search", params={"q": "adenocarcinoma"}).json()
    if (r["total"], r["by_source"]["pathvqa"], len(r["results"])) != (283, 37, 20):
        bad.append(f"adenocarcinoma: {r['total']} {r['by_source']} page {len(r['results'])}")
    seen, off = [], 0
    while off < r["total"]:
        page = c.get("/api/search", params={"q": "adenocarcinoma", "offset": off}).json()["results"]
        seen += [x["row_id"] for x in page]
        off += 20
    if len(seen) != 283 or len(set(seen)) != 283 or seen != sorted(seen):
        bad.append("paging: not 283 distinct rows in row_id order")
    for x in c.get("/api/search", params={"q": "adenocarcinoma", "limit": 100}).json()["results"]:
        if x["match"]["text"].lower() != "adenocarcinoma" or x["caption"][x["match"]["start"]:x["match"]["end"]] != x["match"]["text"]:
            bad.append(f"highlight wrong for {x['row_id']}")
            break
    rows.append(("adenocarcinoma", r["total"], r["by_source"], "pages 15, 283 distinct, row_id order"))

    for term in ("adenocarcinoma", "squamous cell carcinoma", "carcinoma", "metastatic", "Hodgkin's lymphoma", "signet-ring"):
        api = c.get("/api/search", params={"q": term}).json()["total"]
        second = token_count(cap.rows, term)
        rows.append((term, api, "second count", second))
        if api != second:
            bad.append(f"{term}: API {api} != token count {second}")
    up = c.get("/api/search", params={"q": "ADENOCARCINOMA"}).json()["total"]
    sp = c.get("/api/search", params={"q": "  squamous   cell  carcinoma "}).json()["total"]
    if up != 283 or sp != c.get("/api/search", params={"q": "squamous cell carcinoma"}).json()["total"]:
        bad.append("case or spacing changes the result")
    only_adeno = [x for x in cap.rows if re.search(r"\badenocarcinoma\b", x["caption"], re.I) and not re.search(r"\bcarcinoma\b", x["caption"], re.I)]
    carc = {x["row_id"] for x in c.get("/api/search", params={"q": "carcinoma", "limit": 100}).json()["results"]}
    if only_adeno and only_adeno[0]["row_id"] in carc:
        bad.append("'carcinoma' matched inside 'adenocarcinoma'")
    rows.append(("whole word", "'carcinoma' does not match inside 'adenocarcinoma'", len(only_adeno), "captions checked"))
    z = c.get("/api/search", params={"q": "zzqqxx"}).json()
    if z["total"] != 0 or z["results"]:
        bad.append("nonsense term matched")

    refused = {q: c.get("/api/search", params={"q": q}).status_code for q in ("a", "", "<script>", "x" * 61, "adeno*", "-carcinoma")}
    refused["limit 0"] = c.get("/api/search", params={"q": "adenocarcinoma", "limit": 0}).status_code
    refused["limit 101"] = c.get("/api/search", params={"q": "adenocarcinoma", "limit": 101}).status_code
    refused["offset -1"] = c.get("/api/search", params={"q": "adenocarcinoma", "offset": -1}).status_code
    rows.append(("refused inputs", refused, "", ""))
    if any(v != 400 for v in refused.values()):
        bad.append(f"inputs not refused: {refused}")

    first = r["results"][0]
    t1, t2 = c.get(first["thumb_url"]), c.get(first["image_url"])
    nonlib = c.get("/api/library-thumb/pathvqa:00665b1cb6c83de521ed3a7e37232408")  # a validation image, not in Library B
    if t1.status_code != 200 or t2.status_code != 200 or len(t1.content) >= len(t2.content) or nonlib.status_code != 404:
        bad.append(f"images: thumb {t1.status_code}, full {t2.status_code}, non-library {nonlib.status_code}")
    rows.append(("images", f"thumb {len(t1.content)} bytes, full {len(t2.content)} bytes", f"non-library {nonlib.status_code}", ""))

    times = []
    for term in ("adenocarcinoma", "lymphoma", "melanoma", "squamous cell carcinoma", "sarcoma", "granuloma", "necrosis", "fibrosis"):
        t = time.perf_counter()
        res = c.get("/api/search", params={"q": term}).json()
        for it in res["results"]:
            c.get(it["thumb_url"])
        times.append(time.perf_counter() - t)
    rows.append(("first page incl. 20 thumbnails", f"median {statistics.median(times) * 1000:.0f} ms", f"max {max(times) * 1000:.0f} ms", "target 1 to 2 s"))
    if max(times) > 2.0:
        bad.append(f"first page slower than 2 s: {max(times):.2f}")
    log = [json.loads(x) for x in open(os.path.join(tmp, "search_log.jsonl"), encoding="utf-8")]
    if not log or any(not x["search_id"].startswith("app1-search-") or "term" not in x for x in log):
        bad.append("search log missing")
    rows.append(("search log", f"{len(log)} lines, one search ID each", "", ""))
    for row in rows:
        print(" | ".join(str(x) for x in row))
    print("app1 search test:", "FAIL " + "; ".join(bad) if bad else "ok")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
