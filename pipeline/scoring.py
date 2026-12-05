"""Scoring: negation-preserving v2 scores beside the legacy scores, reader parsing, bootstrap.

Usage:  python -m pipeline.scoring --selftest    exits 1 on any failed check
v2 keeps "no", "nor", "not" as content words (legacy F1 drops them, so "no necrosis" matched "necrosis").
"""

import argparse
import re
import sys

import collections

import numpy as np
import pandas as pd

# Legacy scoring, copied unchanged: stopword list, multiset token F1 and answer normalisation
SCORE_STOP = frozenset("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself no nor not now of off on once only or other our ours out over own same she should so some
such than that the their theirs them themselves then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you your
""".split())
LEAD = re.compile(r"^(?:(?:in|on|at|from|of|the|a|an)\s+)+")


def prf(pred, gold):
    """Multiset token precision, recall, F1."""
    if not pred or not gold:
        return 0.0, 0.0, 0.0
    overlap = sum((collections.Counter(pred) & collections.Counter(gold)).values())
    if not overlap:
        return 0.0, 0.0, 0.0
    p, r = overlap / len(pred), overlap / len(gold)
    return p, r, 2 * p * r / (p + r)


def norm(text):
    """Lowercase, strip punctuation and leading prepositions/articles, merge 'x system' with 'x'."""
    text = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()
    return re.sub(r"\s+(?:system|tract)$", "", LEAD.sub("", text)).strip()


def legacy_score(pred, gold):
    if pred is None:
        return {"em": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0, "contains": 0.0}
    content = [w for w in re.findall(r"[a-z0-9]+", pred.lower()) if w not in SCORE_STOP]
    gcontent = [w for w in re.findall(r"[a-z0-9]+", gold.lower()) if w not in SCORE_STOP]
    p, r, f = prf(content, gcontent)
    g, q = norm(gold), norm(pred)
    return {"em": float(q == g), "f1": f, "precision": p, "recall": r,
            "contains": float(bool(g) and re.search(rf"\b{re.escape(g)}\b", q) is not None)}


NEGATIONS = frozenset({"no", "nor", "not"})
STOP_V2 = SCORE_STOP - NEGATIONS
WORD = re.compile(r"[a-z0-9]+")
UNKNOWN = {"unknown", "unknown.", "not stated", "cannot tell"}


def content_v2(text):
    return [w for w in WORD.findall(text.lower()) if w not in STOP_V2]


def score_v2(pred, gold):
    """EM on the legacy norm() (which already keeps negation words); F1 on negation-preserving tokens."""
    if pred is None:
        return {"em": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0, "contains": 0.0}
    p, r, f = prf(content_v2(pred), content_v2(gold))
    g, q = norm(gold), norm(pred)
    return {"em": float(q == g), "f1": f, "precision": p, "recall": r,
            "contains": float(bool(g) and re.search(rf"\b{re.escape(g)}\b", q) is not None)}


def score_both(pred, gold):
    """v2 metrics plus legacy_* copies, so every table can show both."""
    out = score_v2(pred, gold)
    out.update({f"legacy_{k}": v for k, v in legacy_score(pred, gold).items()})
    return out


def parse_reply(reply, yes_no):
    """Reader reply to a prediction; 'unknown' and unparseable yes/no replies become None (abstained)."""
    text = re.sub(r"^answer\s*:\s*", "", (reply or "").strip(), flags=re.I).strip(".").strip()  # some replies start with "Answer:"
    if not text or text.lower() in UNKNOWN:
        return None
    if yes_no:
        w = text.lower().split()[0].strip(".,;:")
        return w if w in ("yes", "no") else None
    return text


def answer_report(scores, abstained):
    """Full-set mean (abstentions score 0), coverage, and answered-only mean, reported separately."""
    s, a = np.asarray(scores, float), np.asarray(abstained, bool)
    answered = s[~a]
    return {"n": int(len(s)), "full": float(s.mean()) if len(s) else None, "coverage": float((~a).mean()) if len(s) else None,
            "answered_only": float(answered.mean()) if len(answered) else None}


def judged_hit(em, abstained, verdict):
    """Selection judge hit for one open-ended question: abstention 0, exact match 1, else correct or partial."""
    if abstained:
        return 0.0
    if em == 1:
        return 1.0
    if verdict not in ("correct", "partial", "incorrect"):
        raise ValueError(f"eligible pair without a valid judge verdict: {verdict!r}")
    return float(verdict in ("correct", "partial"))


def p2_format_ok(text):
    """Exactly four non-empty lines, P2 labels in order, each with content (markdown bold and bullets ignored)."""
    from pipeline.generation.prompts import P2_LABELS
    lines = [re.sub(r"^\s*(?:[-*]\s+|\d+[.)]\s+)?", "", ln).replace("**", "").strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    if len(lines) != len(P2_LABELS):
        return False
    for ln, lab in zip(lines, P2_LABELS):
        head, sep, body = ln.partition(":")
        if not sep or head.strip().lower() != lab.lower() or not body.strip():
            return False
    return True


def example_copy(text):
    """Signs that a P2 output copied the format example: shared 4-word runs or its distinctive terms."""
    from pipeline.generation.prompts import P2_EXAMPLE
    words = WORD.findall(" ".join(P2_EXAMPLE.values()).lower())
    grams = {" ".join(words[i:i + 4]) for i in range(len(words) - 3)}
    out = WORD.findall(text.lower())
    hits = sorted({g for g in (" ".join(out[i:i + 4]) for i in range(len(out) - 3)) if g in grams})
    terms = sorted(t for t in ("thyroid", "septa", "cystic change", "example") if t in text.lower())
    return {"shared_4grams": hits, "terms": terms, "copied": bool(hits or terms)}


def repetition(text, n=4):
    """Highest count of any repeated word n-gram (3 or more flags degenerate looping)."""
    w = WORD.findall(text.lower())
    grams = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return max(pd.Series(grams).value_counts().max(), 0) if grams else 0


def cluster_bootstrap(df, metric, by="image_id", n=2000, seed=0):
    """Question-weighted mean with a 95% CI from resampling images (ratio of summed hits to summed questions)."""
    g = df.groupby(by)[metric].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(g)


def paired_cluster_bootstrap(a, b, metric, keys=("image_id", "q_index"), n=2000, seed=0):
    """a - b on the same questions; images resampled, each weighted by its question count."""
    m = a[[*keys, metric]].merge(b[[*keys, metric]], on=list(keys), suffixes=("_a", "_b"), validate="one_to_one")
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError(f"paired frames do not cover the same questions ({len(a)}, {len(b)}, matched {len(m)})")
    m["d"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    return cluster_bootstrap(m, "d", by=keys[0], n=n, seed=seed)


def joint_paired_bootstrap(pairs, metric, keys=("image_id", "q_index"), n=2000, seed=0):
    """Several matched a - b comparisons on shared images: one image resample per draw serves all of them.

    pairs: {name: (frame_a, frame_b)}. Returns pooled and per-comparison question-weighted estimates with CIs.
    """
    diffs = []
    for name, (a, b) in pairs.items():
        m = a[[*keys, metric]].merge(b[[*keys, metric]], on=list(keys), suffixes=("_a", "_b"), validate="one_to_one")
        if len(m) != len(a) or len(m) != len(b):
            raise ValueError(f"{name}: frames do not cover the same questions")
        diffs.append(m.assign(d=m[f"{metric}_a"] - m[f"{metric}_b"], comp=name)[[keys[0], "comp", "d"]])
    d = pd.concat(diffs)
    images = np.array(sorted(d[keys[0]].unique()))
    names = list(pairs)
    s = d.pivot_table(index=keys[0], columns="comp", values="d", aggfunc="sum").reindex(index=images, columns=names).fillna(0)
    c = d.pivot_table(index=keys[0], columns="comp", values="d", aggfunc="count").reindex(index=images, columns=names).fillna(0)
    S, C = s.to_numpy(), c.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(images), (n, len(images)))
    out = {}
    for j, name in enumerate(names + ["pooled"]):
        num = S.sum(1) if name == "pooled" else S[:, j]
        den = C.sum(1) if name == "pooled" else C[:, j]
        boots = num[idx].sum(1) / den[idx].sum(1)
        out[name] = (float(num.sum() / den.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    out["images"] = len(images)
    return out


def selftest():
    bad = []
    if legacy_score("no necrosis", "necrosis")["f1"] != 1.0:
        bad.append("legacy behaviour changed")
    if score_v2("no necrosis", "necrosis")["f1"] >= 1.0 or score_v2("necrosis", "necrosis")["f1"] != 1.0:
        bad.append("v2 negation")
    if score_v2("not malignant", "malignant")["em"] != 0.0:
        bad.append("v2 EM negation")
    if parse_reply("Unknown.", False) is not None or parse_reply("Yes, it is.", True) != "yes" or \
            parse_reply("maybe", True) is not None or parse_reply("lung", False) != "lung" or \
            parse_reply("Answer: no", True) != "no" or parse_reply("Answer: unknown", False) is not None:
        bad.append("reply parsing")
    # Unequal questions per image: weighted mean must equal the question-level mean, not the image mean
    df = pd.DataFrame({"image_id": ["a"] * 9 + ["b"], "q_index": range(10), "hit": [1.0] * 9 + [0.0]})
    est = cluster_bootstrap(df, "hit")[0]
    if abs(est - 0.9) > 1e-12 or abs(df.groupby("image_id").hit.mean().mean() - 0.5) > 1e-12:
        bad.append(f"weighting {est}")
    b = df.assign(hit=0.0)
    if abs(paired_cluster_bootstrap(df, b, "hit")[0] - 0.9) > 1e-12:
        bad.append("paired weighting")
    try:
        paired_cluster_bootstrap(df, b.iloc[:5], "hit")
        bad.append("paired mismatch not rejected")
    except ValueError:
        pass
    j = joint_paired_bootstrap({"c1": (df, b), "c2": (df, df)}, "hit")
    if abs(j["c1"][0] - 0.9) > 1e-12 or j["c2"][0] != 0 or abs(j["pooled"][0] - 0.45) > 1e-12 or j["images"] != 2:
        bad.append(f"joint bootstrap {j}")
    r = answer_report([1, 0, 1, 0], [False, False, False, True])
    if r["full"] != 0.5 or r["coverage"] != 0.75 or abs(r["answered_only"] - 2 / 3) > 1e-12:
        bad.append(f"answer_report {r}")
    if [judged_hit(0, True, None), judged_hit(1, False, None), judged_hit(0, False, "partial"),
            judged_hit(0, False, "incorrect")] != [0, 1, 1, 0]:
        bad.append("judged_hit")
    good = "Image type: microscopic section, H&E\nOrgan or tissue: lung\nFindings: alveoli; edema\nMost likely diagnosis: uncertain"
    if not p2_format_ok(good) or not p2_format_ok(good.replace("Image type", "**Image Type**")) or \
            p2_format_ok(good + "\nNote: extra") or p2_format_ok(good.replace("lung", "")) or p2_format_ok("A lung section."):
        bad.append("p2_format_ok")
    if example_copy(good)["copied"] or not example_copy("Findings: multiple nodules separated by incomplete fibrous septa")["copied"]:
        bad.append("example_copy")
    if repetition("a b c d a b c d a b c d") != 3 or repetition("one two three") != 0:
        bad.append("repetition")
    print("scoring selftest:", "FAIL " + "; ".join(bad) if bad else "ok")
    return not bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    if parser.parse_args().selftest and not selftest():
        sys.exit(1)
