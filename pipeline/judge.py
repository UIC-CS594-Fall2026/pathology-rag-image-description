"""LLM judge for open-ended answers (frozen prompt, used unchanged in every run). Paid API; off by default.

Usage:  python -m pipeline.judge --pairs FILE.csv                       dry run: count distinct (reference, prediction) pairs
        python -m pipeline.judge --pairs FILE.csv --paid --max-calls N  judge them (needs ANTHROPIC_API_KEY); writes FILE.judged.csv
FILE.csv needs columns reference, prediction. Judge hit = exact v2 match, or a "correct" or "partial" verdict; it is
not human-validated. Re-judging is optional: results/ holds the recorded aggregate numbers.
"""

import argparse
import concurrent.futures
import os
import sys

import pandas as pd

JUDGE_MODEL = "claude-sonnet-5"  # the model of every recorded judge run; settings below unchanged
SYSTEM = ("You grade short answers to pathology questions. You will see a reference answer and a "
          "candidate answer. You do not see the question or the image. Decide whether the candidate "
          "means the same thing as the reference.")
PROMPT = """Reference answer: {gold}
Candidate answer: {pred}

Rules:
- correct: same meaning, allowing synonyms, abbreviations, spelling variants, word order, singular/plural, and harmless extra words.
- partial: related but not the same, e.g. a broader or narrower term (organ vs organ system), the reference embedded in a longer statement that mainly says something else, or only part of a multi-part reference.
- incorrect: different meaning, a contradiction, or a different severity, grade, site or entity.

Reply with exactly one word: correct, partial, or incorrect."""
VERDICTS = ("correct", "partial", "incorrect")


def parse(reply):
    w = (reply or "").strip().lower().strip(".")
    return w if w in VERDICTS else None


def judge(pairs, workers=4):
    import anthropic
    client = anthropic.Anthropic()

    def one(p):
        r = client.with_options(max_retries=8).messages.create(
            model=JUDGE_MODEL, max_tokens=16, thinking={"type": "disabled"}, system=SYSTEM,
            messages=[{"role": "user", "content": PROMPT.format(gold=p[0], pred=p[1])}])
        return parse("".join(b.text for b in r.content if b.type == "text"))

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        return dict(zip(pairs, pool.map(one, pairs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--paid", action="store_true")
    ap.add_argument("--max-calls", type=int, default=0)
    a = ap.parse_args()
    df = pd.read_csv(a.pairs, dtype=str, keep_default_na=False)
    pairs = list(dict.fromkeys(zip(df.reference, df.prediction)))
    print(f"{len(df):,} rows, {len(pairs):,} distinct pairs to judge with {JUDGE_MODEL}")
    if not a.paid:
        print("dry run only; add --paid --max-calls N to call the API (each call is billed)")
        return
    if not os.environ.get("ANTHROPIC_API_KEY") or len(pairs) > a.max_calls:
        sys.exit("refused: set ANTHROPIC_API_KEY and a --max-calls cap at least the pair count")
    v = judge(pairs)
    df["verdict"] = [v[p] for p in zip(df.reference, df.prediction)]
    out = os.path.splitext(a.pairs)[0] + ".judged.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}; unparsed verdicts: {int(df.verdict.isna().sum())}")


if __name__ == "__main__":
    main()
