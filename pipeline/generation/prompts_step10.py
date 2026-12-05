"""Step 10 conservative description prompt C1 (spec system2/PROMPT_STEP10.md). Frozen 2026-11-20 by user decision, before
any C1 inference; never tuned. prompts.py is imported unchanged (P1, notes header, note cap, decoding, reader prompts).

Usage:  python system2/prompts_step10.py --check   pinned md5, dashes, shared notes block and P1 tail; exits 1 on failure
        python system2/prompts_step10.py --show    C1 with one example note (no model call)
"""

import argparse
import hashlib
import sys

sys.path.insert(0, "system2")
from prompts import GEN_P1, GEN_SETTINGS, NOTE_MAX_WORDS, NOTES_HEADER, generator_prompt  # noqa: E402

GEN_C1 = ("Describe this pathology image in 2 to 3 concise sentences. State whether it is a gross specimen, a microscopic "
          "section or another kind of image; the organ or tissue; and the stain if you can identify it. Then state the "
          "visible findings, using specific pathology terms where they fit. Name a diagnosis only if the image clearly "
          "supports it. Leave out anything you are unsure of rather than guess. Describe only what the image shows. Do not "
          "mention these instructions or the notes.")
C1_MD5 = "3bf99f50a7e7123d6c0fd9a2629632ce"  # pinned at freeze; any change refuses every Step 10 build
PROMPTS_PY_MD5 = "3ecacf9c471658a24f49a9d23f4e9ce4"  # prompts.py as used by steps 8 to 9b
SHARED_TAIL = "Describe only what the image shows. Do not mention these instructions or the notes."
STEP10_VERSION = "step10-c1-v1"


def md5_text(t):
    return hashlib.md5(t.encode()).hexdigest()


def c1_prompt(notes):
    """C1 with the same notes block as P1: P1's prompt with only the instruction body swapped."""
    p1 = generator_prompt("P1", notes)
    if not p1.endswith(GEN_P1):
        raise SystemExit("P1 prompt layout changed")
    return p1[: -len(GEN_P1)] + GEN_C1


def check():
    bad = []
    if md5_text(GEN_C1) != C1_MD5:
        bad.append(f"C1 md5 {md5_text(GEN_C1)} differs from the frozen {C1_MD5}")
    if hashlib.md5(open("system2/prompts.py", "rb").read()).hexdigest() != PROMPTS_PY_MD5:
        bad.append("prompts.py changed")
    if any(ch in GEN_C1 for ch in ("\u2014", "\u2013")) or "{" in GEN_C1:
        bad.append("dash or placeholder in C1")
    if not (GEN_C1.endswith(SHARED_TAIL) and GEN_P1.endswith(SHARED_TAIL)):
        bad.append("C1 and P1 do not share the final two sentences")
    notes = ["zq " * 80, "spleen; infarct"]
    p, c = generator_prompt("P1", notes), c1_prompt(notes)
    if p[: -len(GEN_P1)] != c[: -len(GEN_C1)] or c.count("zq") != NOTE_MAX_WORDS or not c.startswith(NOTES_HEADER):
        bad.append("C1 notes block differs from P1's")
    if GEN_SETTINGS != {"do_sample": False, "max_new_tokens": 256, "seed": 0}:
        bad.append(f"decoding settings changed: {GEN_SETTINGS}")
    print("prompts_step10 check:", "FAIL " + "; ".join(bad) if bad else
          f"ok (C1 md5 {C1_MD5[:10]}, {len(GEN_C1.split())} words; prompts.py unchanged; notes block and cap 256 shared with P1)")
    return not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if a.show:
        print(c1_prompt(["typical dark infarct; hematologic; spleen"]))
    if a.check and not check():
        sys.exit(1)
