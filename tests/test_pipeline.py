"""Unit tests for the pipeline logic; no data, models or network. Exits 1 on any failure.

Usage:  python tests/test_pipeline.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np

from pipeline import captions as C
from pipeline import fusion as F
from pipeline import library as L
from pipeline import scoring as S
from pipeline.encoders import qwen as Q


def check(bad, name, cond):
    if not cond:
        bad.append(name)


def main():
    bad = []
    rng = random.Random(0)
    pool = [f"r{i:03d}" for i in range(40)]
    for _ in range(2000):  # two RRF implementations agree on random top 10s
        lists = {e: rng.sample(pool, 10) for e in F.ENCODERS}
        if [d["row_id"] for d in F.rrf_order(lists)[0]] != F.independent_rrf(lists):
            bad.append("rrf implementations differ")
            break
    mirror = {"plip": ["a"] + [f"p{i}" for i in range(9)], "conch": ["b"] + [f"c{i}" for i in range(9)],
              "qwen3vl": [f"q{i}" for i in range(10)]}
    fused, decided = F.rrf_order(mirror)
    check(bad, "mirror tie goes to the better PLIP rank", fused[0]["row_id"] == "a" and decided == "plip rank tie-break")
    all3 = {e: ["x"] + [f"{e}{i}" for i in range(9)] for e in F.ENCODERS}
    check(bad, "item first in all three wins by rrf", F.rrf_order(all3)[0][0]["row_id"] == "x")

    ids = [f"r{i}" for i in range(6)]
    keys = np.array(["a", "a", "b", "c", "b", "d"])
    caps = np.array(["w " * 80, "x", "y", "z", "q", "e"])
    pos = {r: i for i, r in enumerate(ids)}
    n, used = F.take_notes(ids, pos, keys, caps, k=3)
    check(bad, "dedup-v1 skips repeated captions", used == ["r0", "r2", "r3"])
    check(bad, "note cut to 60 words", len(n[0].split()) == 60)
    check(bad, "exclude skips the query row", F.take_notes(ids, pos, keys, caps, k=1, exclude="r0")[1] == ["r1"])
    check(bad, "dedup key", F.dedup_key("  Skin;  Neurofibroma ") == "skin; neurofibroma")

    sims = np.array([0.5, 0.9, 0.9000001, 0.1], dtype=np.float32)
    check(bad, "exact order rounds to 6 places, then row_id", F.exact_order(sims, ["d", "c", "b", "a"], 3) == ["b", "c", "d"])
    check(bad, "random control is seeded", F.random_first(ids, "q1") == F.random_first(ids, "q1"))

    qa = [("what is present?", "the kidney"), ("is this normal?", "yes"), ("what shows x?", "kidney"),
          ("what is seen?", "hemosiderosis"), ("is there y?", "no")]
    check(bad, "open_only caption", C.synthesise_open_only(qa) == "kidney; hemosiderosis")
    check(bad, "nested facts dropped", C.synthesise_open_only([("q", "renal cell carcinoma"), ("q", "carcinoma")]) ==
          "renal cell carcinoma")
    check(bad, "ARCH panel letter stripped", C.clean_arch("A,  Gross   photo of liver") == "Gross photo of liver")
    check(bad, "rows_md5 format", L.rows_md5(["a:1"], ["k"]) == L.text_md5("a:1\tk"))

    check(bad, "qwen spec id unchanged", Q.spec_id() == "8c9601e736")
    check(bad, "qwen expected tokens", Q.expected_tokens(512, 512) == 256)
    check(bad, "scoring selftest", S.selftest())
    print("pipeline unit tests:", "ok" if not bad else f"FAIL {bad}")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
