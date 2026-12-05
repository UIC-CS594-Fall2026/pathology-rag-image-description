"""Maintainer only: copy the aggregated evaluation metrics from the research records into results/ (no per-question data).

Usage:  python scripts/maintainer/export_results.py --research C:/594_data --project <research project folder>
Each output keeps the source run ID and the md5 of the record it came from. Local file paths are removed.
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline import paths as P

RECORDS = {
    "validation_stage3a.json": ("project", "system2/reports/stage2/stage3a-judge-v1.json", "37212d165236372b0b4f20b55a1e73e8"),
    "validation_stage3b_random.json": ("project", "system2/reports/stage2/stage3b-judge-v1.json", "4b1af8a1"),
    "test_s11b_judge.json": ("project", "system2/reports/test/test-judge-v1.json", "29eeef46572f06648f59b29ec95de596"),
    "test_s11b_score.json": ("project", "system2/reports/test/test-score-v1.json", "283716cf7c5cdb1a44bbaf95f67cf916"),
    "confidence_validation.json": ("research", "system2/app1/analysis/app1-confidence-check-20261125T192240.json", None),
    "confidence_test_posthoc.json": ("research", "system2/app1/analysis/app1-confidence-check-test-20261125T193213.json", None),
}
PILOT = (("system2/reports/pilot/pilot_judge_v1.json", "54e9754a803dc5d91ea7b6e9cf2ab0c9"),
         ("system2/reports/pilot/pilot_score_v1.json", "ea57f8213cd33d1a92a208ea1de4e8b7"))
MODELS = {"G1": "LLaVA-Med v1.5 Mistral 7B", "G2": "Quilt-LLaVA v1.5 7B"}
DROP = {"inputs", "outputs", "files", "paths"}
PATH = re.compile(r"^[A-Za-z]:[\\/]|^/content/|^/workspace/")
EARLIER = re.compile(r"S1\||system[1]", re.I)  # entries for the earlier pipeline are not published


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()
                if k not in DROP and not EARLIER.search(k) and not (isinstance(v, str) and PATH.match(v))}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def pilot_k(project):
    """Notes per image (k = 1, 3, 5) from the pilot; k was picked by the rule recorded with the judge run."""
    recs = []
    for rel, want in PILOT:
        src = os.path.join(project, rel)
        md5 = P.md5_file(src)
        if md5 != want:
            raise SystemExit(f"{src} md5 {md5} differs from {want}")
        recs.append((json.load(open(src, encoding="utf-8")), {"file": os.path.basename(rel), "md5": md5}))
    (judge, j_src), (score, s_src) = recs
    by_set, by_source = judge["metrics"]["by_set"], score["metrics"]["by_source"]
    keep = ("judge_hit", "ci", "judge_correct", "v2_f1", "v2_em")
    return {
        "run_ids": [judge["run_id"], score["run_id"]],
        "cohort": "pilot: 200 validation images, 617 open-ended questions",
        "setup": ("PLIP retrieval; earlier 3-to-5-sentence description prompt; judge Claude Sonnet 5; "
                  "2,000 image-cluster bootstrap draws, seed 0"),
        "rule": f"highest judge hit on the PathVQA-only library; ties by {judge['config']['tie_breaks']}",
        "selected_k": {MODELS[g]: int(v.rsplit("_k", 1)[1]) for g, v in judge["metrics"]["k_star"].items()},
        "judged_pathvqa_only_library": {MODELS[g]: {f"k{k}": {m: by_set[f"{g}|P1|retrieved_A_k{k}"][m] for m in keep}
                                                     for k in (1, 3, 5)} for g in MODELS},
        "v2_f1_pathvqa_arch_library": {MODELS[g]: {f"k{k}": {"v2_f1": by_source[f"{g}|P1|retrieved_B_k{k}"]["open_f1"]["full"],
                                                             "ci": by_source[f"{g}|P1|retrieved_B_k{k}"]["open_f1_ci"]}
                                                   for k in (1, 3, 5)} for g in MODELS},
        "note": "judge hit is not human-validated",
        "source_records": [j_src, s_src],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--only-pilot-k", action="store_true", help="write results/pilot_k_selection.json only")
    a = ap.parse_args()
    out = os.path.join(P.REPO, "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pilot_k_selection.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(pilot_k(a.project), indent=1) + "\n")
    print("wrote results/pilot_k_selection.json")
    if a.only_pilot_k:
        return
    for name, (root, rel, want) in RECORDS.items():
        src = os.path.join(a.project if root == "project" else a.research, rel)
        md5 = P.md5_file(src)
        if want and not md5.startswith(want):
            raise SystemExit(f"{src} md5 {md5} differs from {want}")
        rec = json.load(open(src, encoding="utf-8"))
        body = clean({k: v for k, v in rec.items() if k not in ("config",)})
        body["source_record"] = {"file": os.path.basename(rel), "md5": md5}
        body["note"] = body.get("note") or "judge hit is not human-validated (A1)"
        text = json.dumps(body, indent=1)
        if re.search(r"[A-Za-z]:[\\/]{1,2}(Users|594_data)", text):
            raise SystemExit(f"{name}: a local path survived cleaning")
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"wrote results/{name} ({len(text):,} bytes) from {rec.get('run_id')}")


if __name__ == "__main__":
    main()
