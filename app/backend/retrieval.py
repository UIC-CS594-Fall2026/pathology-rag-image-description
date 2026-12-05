"""App retrieval: FUSION3-v1 over Library B for one upload, plus the test guard, low-match refusal and match strength.

Search is exact NumPy over the bundle vectors (pipeline.library); it gave the identical pick to the research Chroma
pipeline on all 831 validation images (results/equivalence.json).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline import fusion as F
from pipeline import library as L

ENCS = F.ENCODERS
GUARD_COS = 0.998  # CONCH cosine to any of the 858 held-out test images; validation maximum was 0.9952
SELF_MATCH_COS = 0.99  # retrieved image this close on PLIP and CONCH: probably the same image as the upload
LOW_MATCH = {"thresholds": {"qwen3vl": 0.558}, "min_encoders": 1,
             "basis": "validation 831 images (non-test), 0.5th percentile of Qwen top-1 cosine to Library B; flags 4 of 831; "
                      "PLIP and CONCH did not separate synthetic non-pathology images",
             "action": "refuse before G1, nothing sent"}
CONFIDENCE = {"metric": "mean cosine of PLIP, CONCH and Qwen between the upload and the retrieved Library B image",
              "cuts": [0.811, 0.909], "records": ["app1-confidence-check-20261125T192240 (validation, cuts set)",
                                                  "app1-confidence-check-test-20261125T193213 (test, post-hoc check)"],
              "bands": {"low": {"test_hit": 0.122, "ci95": [0.0885, 0.1557]}, "medium": {"test_hit": 0.2792, "ci95": [0.25, 0.3124]},
                        "high": {"test_hit": 0.4184, "ci95": [0.3732, 0.4681]}},
              "note": "judge hit of the reader's answers from the description; not human-validated (A1); a guide, not a guarantee"}


def match_strength(pick_sims):
    m = sum(pick_sims[e] for e in ENCS) / len(ENCS)
    lo, hi = CONFIDENCE["cuts"]
    band = "low" if m < lo else "medium" if m < hi else "high"
    return {"band": band, "mean_similarity": round(m, 4), **CONFIDENCE["bands"][band]}


class LibraryB(L.LibraryB):
    def identity(self):
        return {**super().identity(), "low_match": LOW_MATCH, "guard_cos": GUARD_COS, "confidence_cuts": CONFIDENCE["cuts"]}

    def retrieve(self, qv, exclude=None):
        r = super().retrieve(qv, exclude)
        low = [e for e, t in LOW_MATCH["thresholds"].items() if r["top1_similarity"][e] < t]
        s = r["similarity"]
        r.update(confidence=match_strength(s), self_match=s["plip"] >= SELF_MATCH_COS and s["conch"] >= SELF_MATCH_COS,
                 low_match=len(low) >= LOW_MATCH["min_encoders"], low_match_encoders=low)
        return r
