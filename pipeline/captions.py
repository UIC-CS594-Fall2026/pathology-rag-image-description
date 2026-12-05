"""Library captions, rebuilt exactly as the project built them (copied from the frozen caption code).

PathVQA has no captions: one per image is synthesised from its open-ended answers ("open_only"). ARCH captions are
cleaned. Both are cut to PLIP's 77-token text limit with the PLIP tokenizer.
"""

import re

MAX_TOKENS = 77
YES_PATTERNS = [
    re.compile(r"^(?:is|are|was|were)\s+(?:this|the|there)?\s*(.+?)\s*(?:present|seen|shown|visible)?\??$"),
    re.compile(r"^(?:does|do|did)\s+(?:this|the)?\s*(?:image\s+)?(?:show|reveal|demonstrate|have|exhibit)\s+(.+?)\??$"),
    re.compile(r"^(?:has|have|had)\s+(?:this|the)?\s*(.+?)\??$"),
]
LEADING_FILLER = re.compile(r"^(?:in|on|at|by|with|from|of|to|the|a|an)\s+(?:the\s+)?")


def norm(text):
    return re.sub(r"\s+", " ", str(text).lower().strip())


def extract_yes_subject(question):
    for pattern in YES_PATTERNS:
        m = pattern.match(question)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return None


def tidy_fact(fact):
    return LEADING_FILLER.sub("", fact.strip()).strip(" ,;.")


def drop_nested(facts):
    """Remove any fact wholly contained in another, so one concept counts once."""
    unique = list(dict.fromkeys(facts))
    return [f for f in unique if not any(other != f and f in other for other in unique)]


def synthesise_open_only(qa_pairs):
    """One image's (question, answer) pairs to a caption from its open-ended answers only."""
    facts = [a for _, a in qa_pairs if a not in ("yes", "no")]
    kept = [f for f in (tidy_fact(x) for x in facts) if f and len(f) < 80]
    return "; ".join(drop_nested(kept))


def clean_arch(caption):
    """Collapse whitespace and strip the leading panel letter of books_set captions, e.g. 'A, '."""
    caption = re.sub(r"\s+", " ", caption).strip()
    return re.sub(r"^[A-Z],\s+", "", caption)


def load_tokenizer(plip_dir):
    from transformers import CLIPTokenizerFast
    return CLIPTokenizerFast.from_pretrained(plip_dir)


def truncate(captions, tokenizer):
    """Cut each caption to the 77-token encoder limit (BOS and EOS included)."""
    encoded = tokenizer(list(captions), add_special_tokens=True)["input_ids"]
    out = list(captions)
    for i, ids in enumerate(encoded):
        if len(ids) > MAX_TOKENS:
            out[i] = tokenizer.decode(ids[1:-1][: MAX_TOKENS - 2]).strip()
    return out
