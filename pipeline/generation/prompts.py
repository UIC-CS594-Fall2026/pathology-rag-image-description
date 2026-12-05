"""System 2 prompts (grid-v4: revised P2, 256-token cap, reader examples and forced mode; revised on train only,
before any validation inference). Their md5s go into every run config.

Usage:  python system2/prompts.py --show    print every prompt filled with one train image (no model calls)
        python system2/prompts.py --check   placeholder, dash and length checks; exits 1 on failure
"""

import argparse
import hashlib
import json
import sys

# Generator (VLM). Question-independent: the question is never shown. The model's own chat template wraps it.
# Neutral wording: identical for retrieved and random notes, and does not claim the notes are similar
NOTES_HEADER = ("Notes from other images in a reference library. They may not match this image and can be wrong. "
                "Use a note only where it fits what you see.")
GEN_P1 = ("Describe this pathology image in 3 to 5 sentences. State the organ or tissue; whether it is a gross "
          "specimen, a microscopic section or another kind of image, and the stain if you can tell; the main "
          "findings; and the most likely diagnosis if the image supports one. Describe only what the image shows. "
          "Do not mention these instructions or the notes.")
PROMPTS_VERSION = "grid-v4"
P2_LABELS = ("Image type", "Organ or tissue", "Findings", "Most likely diagnosis")
# grid-v4: format example from train image a77dd1464943a1db9e909e335140d8c9 (not a benchmark image; no thyroid in the
# benchmark). Lines 1 to 3 follow its QA pairs; they name no diagnosis, so the diagnosis line is "uncertain".
P2_EXAMPLE = {"Image type": "gross specimen, cut surface", "Organ or tissue": "thyroid gland",
              "Findings": "enlarged gland; multiple nodules separated by incomplete fibrous septa; areas of haemorrhage "
                          "and cystic change",
              "Most likely diagnosis": "uncertain"}
P2_EXAMPLE_IMAGE = "a77dd1464943a1db9e909e335140d8c9"
GEN_P2 = ("Describe this pathology image using exactly four lines, in this order, and nothing else:\n"
          "Image type: gross specimen, microscopic section or other; the stain if visible\n"
          "Organ or tissue: the organ or tissue shown\n"
          "Findings: short phrases separated by semicolons\n"
          "Most likely diagnosis: a diagnosis, or uncertain\n\n"
          "Format example. It describes a different image and only shows the layout. Do not copy its content.\n"
          "=== example start ===\n"
          + "\n".join(f"{k}: {v}" for k, v in P2_EXAMPLE.items()) +
          "\n=== example end ===\n\n"
          "Now write the four lines for this image. Describe only what this image shows. Do not mention these "
          "instructions, the example or the notes.")
GENERATOR = {"P1": GEN_P1, "P2": GEN_P2}
NOTE_MAX_WORDS = 60  # ARCH captions are long; each note is cut to this many words
GEN_SETTINGS = {"do_sample": False, "max_new_tokens": 256, "seed": 0}  # grid-v4: 192 cut 14 of 96 fluent G2 outputs


def generator_prompt(prompt_id, notes=()):
    """notes: captions (retrieved or random); empty for the image-only condition."""
    body = GENERATOR[prompt_id]
    if not notes:
        return body
    lines = [f"{i}. {' '.join(n.split()[:NOTE_MAX_WORDS])}" for i, n in enumerate(notes, 1)]
    return NOTES_HEADER + "\n" + "\n".join(lines) + "\n\n" + body


# Text-only reader (one local LLM, zero-shot). Sees only the question and one description.
READER_SYSTEM = ("You answer questions about a pathology image that you cannot see. You get only a written "
                 "description of the image.")
# grid-v4 worked examples: train image 731ea09d5f9eee35796298c95419c476 (fatty liver; not a benchmark image)
READER_EXAMPLE_IMAGE = "731ea09d5f9eee35796298c95419c476"
_EXAMPLE_DESC = ("Gross photograph of a frontal section of an enlarged liver. The cut surface is pale yellow with fatty "
                 "change and focal darker nutmeg areas.")
_YN_SUPPORTED = ("Answer yes when the description states it, in the same words or a clear synonym or medical "
                 "equivalent. Answer no when the description states something that cannot also be true, such as a "
                 "different organ, a different kind of image or the opposite finding.")
READER = f"""Answer a question using only the description below.
Yes or no questions: {_YN_SUPPORTED} Answer unknown when the description does not settle it; something that is not mentioned is not evidence that it is absent.
Other questions: answer with a short phrase, usually 1 to 6 words, using the description's wording where it fits. Answer unknown when the description does not give the answer.
Reply with the answer only.

Worked examples for a different image (a liver). They show how to apply the rules; they are not facts about the image you are asked about.
Description: {_EXAMPLE_DESC}
Question: Is steatosis present? Answer: yes
Question: Is this a microscopic section? Answer: no
Question: Are gallstones present? Answer: unknown
Question: What organ is shown? Answer: liver
Question: What stain was used? Answer: unknown

Description:
{{description}}

Question: {{question}}"""
# Secondary mode, yes/no questions only: no abstention, reported separately from the primary mode
READER_FORCED = f"""Answer a yes or no question using only the description below.
{_YN_SUPPORTED} When the description does not settle it, answer with the more likely of yes or no given the description. Never answer unknown.
Reply with only yes or no.

Worked examples for a different image (a liver). They show how to apply the rules; they are not facts about the image you are asked about.
Description: {_EXAMPLE_DESC}
Question: Is steatosis present? Answer: yes
Question: Is this a microscopic section? Answer: no

Description:
{{description}}

Question: {{question}}"""
READER_MODES = {"abstain": READER, "forced": READER_FORCED}  # forced applies to yes/no questions only
NO_DESCRIPTION = "(no description available)"
READER_SETTINGS = {"model": "Qwen/Qwen3-8B", "thinking": False, "temperature": 0, "max_new_tokens": 24, "seed": 0}


# Claim checker (paid LLM). Evidence is every QA pair of the image, open-ended and yes/no.
CHECKER_SYSTEM = """You check a description of a pathology image against facts about that image. You do not see the image. The facts are question and answer pairs written by the dataset authors; treat them as true.

Step 1. Split the description into claims. A claim is one checkable statement about this image: image type, stain, organ or site, one finding, one diagnosis, or one cause. Split lists and "and" into separate claims. Skip text that states nothing about the image. Keep hedged claims ("likely", "may", "consistent with") and set hedged to true.

Step 2. Label each claim with exactly one label.
- supported: a fact states it, or it follows directly: a synonym, an abbreviation, a standard medical equivalent, or a broader term for what a fact states (claim "carcinoma" when a fact says "adenocarcinoma").
- contradicted: the claim cannot be true together with a fact. Examples: a different organ or site than the fact gives; a different diagnosis for the same lesion; an opposite feature (caseating vs non-caseating, acute vs old); a statement whose exact proposition a fact answers "no".
- unverifiable: no fact speaks to it, or the claim is narrower than the facts (claim "lung" when a fact says only "respiratory"; claim "sarcoidosis" when a fact says only "non-caseating granulomas").

How to read the facts:
- An open pair (question, answer) states that the answer fills the question: "where is this? -> skin" means the site is skin.
- A "yes" pair states the proposition in the question.
- A "no" pair states only that the question's proposition, as worded, is false. Many "no" questions swap in an unrelated entity ("is pus in test tube present? -> no"). Such a pair contradicts a claim only when the claim states that same proposition. It does not make the entity's mention elsewhere a contradiction.
- If unsure between contradicted and unverifiable, choose unverifiable. Contradicted means a proven error.

Step 3. Fact coverage. For each fact marked with *, judge the description as a whole:
- stated: the description says it, a direct equivalent, or something narrower that implies it ("spleen" states "hematologic");
- contradicted: the description says something that cannot be true together with the fact;
- absent: the description does not say it.

Reply with JSON only, in this form:
{"claims": [{"text": "...", "label": "supported|contradicted|unverifiable", "evidence": [fact numbers], "hedged": false}], "facts": [{"fact": 1, "status": "stated|contradicted|absent"}]}
evidence lists the fact numbers that support or contradict the claim; it is empty for unverifiable claims. facts has one entry per fact marked with *."""
CHECKER = """Facts (* = check coverage in Step 3):
{facts}

Description:
{description}"""
# Label-only mode for the human-review comparison: claims are fixed, Steps 1 and 3 are skipped
CHECKER_LABEL_ONLY = CHECKER + """

The claims are already split. Skip Steps 1 and 3 and reply with "facts": []. Label each claim below and copy its text unchanged.
{claims}"""
FACT_STATUS = ("stated", "contradicted", "absent")
CHECKER_SETTINGS = {"model": "claude-haiku-4-5 (or claude-sonnet-5; decided by the human-review sample)",
                    "max_tokens": 1024, "thinking": "off"}
LABELS = ("supported", "contradicted", "unverifiable")


def coverage_facts(qa_pairs):
    """1-based numbers of open-ended facts, first occurrence of each distinct answer (lowercased)."""
    seen, out = set(), []
    for i, (_, a) in enumerate(qa_pairs, 1):
        key = a.strip().lower()
        if key not in ("yes", "no") and key not in seen:
            seen.add(key)
            out.append(i)
    return out


def checker_prompt(qa_pairs, description):
    star = set(coverage_facts(qa_pairs))
    facts = "\n".join(f"{i}.{'*' if i in star else ''} {q} -> {a}" for i, (q, a) in enumerate(qa_pairs, 1))
    return CHECKER.format(facts=facts, description=description)


def digests():
    parts = {"generator_P1": GEN_P1, "generator_P2": GEN_P2, "notes_header": NOTES_HEADER,
             "reader": READER_SYSTEM + "\n" + READER, "reader_forced": READER_SYSTEM + "\n" + READER_FORCED,
             "checker": CHECKER_SYSTEM + "\n" + CHECKER,
             "checker_label_only": CHECKER_SYSTEM + "\n" + CHECKER_LABEL_ONLY}
    return {k: hashlib.md5(v.encode()).hexdigest()[:10] for k, v in parts.items()}


def check():
    texts = [NOTES_HEADER, GEN_P1, GEN_P2, READER_SYSTEM, READER, READER_FORCED, CHECKER_SYSTEM, CHECKER,
             CHECKER_LABEL_ONLY, NO_DESCRIPTION]
    bad = []
    if any(ch in t for t in texts for ch in ("\u2014", "\u2013")):
        bad.append("em or en dash in a prompt")
    for name, t in READER_MODES.items():
        filled = t.format(description="D", question="Q")
        if not filled.endswith("Description:\nD\n\nQuestion: Q") or "{" in filled:
            bad.append(f"reader {name} placeholders")
    if GEN_SETTINGS["max_new_tokens"] != 256 or GEN_P2.count("=== example") != 2 or \
            not all(f"\n{lab}: " in GEN_P2 for lab in P2_LABELS):
        bad.append("grid-v4 generator settings or P2 example block")
    bench = open("system2/runtime/bench_train_ids.txt", encoding="utf-8").read().split()
    if P2_EXAMPLE_IMAGE in bench or READER_EXAMPLE_IMAGE in bench:
        bad.append("an example image is a benchmark image")
    if not all(p in CHECKER for p in ("{facts}", "{description}")):
        bad.append("checker placeholders")
    if not all(lab in CHECKER_SYSTEM for lab in LABELS):
        bad.append("checker labels")
    if generator_prompt("P1") != GEN_P1 or generator_prompt("P2", ["zq " * 80]).count("zq") != NOTE_MAX_WORDS:
        bad.append("generator notes block")
    print("prompt check:", "FAIL " + "; ".join(bad) if bad else "ok", json.dumps(digests()))
    return not bad


def show():
    import pandas as pd

    d = pd.read_parquet(r"C:/594_data/corpus/pathvqa_captioned_open_only.parquet")
    row = d[d.image_id == "5cdf10b7c5f093a8ba9b77b732ed836e"].iloc[0]  # train image, rubric example 1
    qa = json.loads(row.qa_pairs)
    for pid in GENERATOR:
        print(f"=== generator {pid}, image only\n{generator_prompt(pid)}\n")
    print(f"=== generator P1, k=2 notes\n{generator_prompt('P1', ['typical dark infarct; hematologic; spleen', 'spleen'])}\n")
    print(f"=== reader system\n{READER_SYSTEM}\n=== reader user\n"
          f"{READER.format(description='Gross photograph of a sectioned spleen with a dark infarct.', question=qa[-1][0])}\n")
    print(f"=== checker system\n{CHECKER_SYSTEM}\n=== checker user\n"
          f"{checker_prompt(qa, 'Gross photograph of a sectioned spleen with a dark infarct.')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.show:
        show()
    if args.check and not check():
        sys.exit(1)
