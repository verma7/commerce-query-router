"""Engineered lexical features + the rule-based heuristic baseline."""

import re

import numpy as np

QUESTION_WORDS = {
    "how", "what", "which", "why", "when", "where", "who", "can", "could",
    "should", "would", "will", "does", "do", "is", "are", "did", "am",
}
SUPERLATIVES = {
    "best", "top", "greatest", "recommended", "ideal", "perfect", "ultimate",
    "good", "better", "nicest", "finest", "quietest", "fastest", "lightest",
    "most", "highest", "rated",
}
COMPARISON = {"vs", "versus", "compare", "comparison", "difference", "between"}
OCCASION = {
    "wedding", "party", "interview", "camping", "hiking", "travel", "vacation",
    "beach", "office", "work", "school", "college", "christmas", "birthday",
    "anniversary", "holiday", "graduation", "prom", "funeral", "date",
    "honeymoon", "festival", "concert", "gym", "outdoor", "winter", "summer",
}
GIFT = {"gift", "gifts", "present", "presents"}
PERSONA = {
    "kids", "kid", "toddler", "baby", "senior", "elderly", "beginner",
    "student", "teen", "teenager", "girlfriend", "boyfriend", "wife",
    "husband", "mom", "dad", "mother", "father", "grandma", "grandpa",
    "her", "him", "men", "women", "man", "woman", "boy", "girl", "dog", "cat", "pet",
}
PRONOUNS = {"my", "me", "i", "we", "our", "mine"}
PRICE_RE = re.compile(r"(under|below|less than|cheaper|budget|\$\s?\d)")
SKU_RE = re.compile(r"\b(?=\w*\d)(?=\w*[a-z])[\w-]{5,}\b", re.I)

FEATURE_NAMES = [
    "n_tokens", "n_chars", "avg_tok_len", "starts_question", "has_question",
    "has_superlative", "has_comparison", "has_occasion", "has_gift",
    "has_persona", "has_pronoun", "has_price", "has_for", "for_position",
    "has_sku", "n_digits", "ends_question_mark", "has_to_verb",
]


def tokenize(q):
    return re.findall(r"[a-z0-9$']+", q.lower())


def featurize_one(q):
    toks = tokenize(q)
    n = max(len(toks), 1)
    tset = set(toks)
    has_for = "for" in tset
    for_pos = toks.index("for") / n if has_for else -1.0
    return [
        len(toks),
        len(q),
        sum(len(t) for t in toks) / n,
        1.0 if toks and toks[0] in QUESTION_WORDS else 0.0,
        1.0 if tset & QUESTION_WORDS else 0.0,
        1.0 if tset & SUPERLATIVES else 0.0,
        1.0 if tset & COMPARISON else 0.0,
        1.0 if tset & OCCASION else 0.0,
        1.0 if tset & GIFT else 0.0,
        1.0 if tset & PERSONA else 0.0,
        1.0 if tset & PRONOUNS else 0.0,
        1.0 if PRICE_RE.search(q.lower()) else 0.0,
        1.0 if has_for else 0.0,
        for_pos,
        1.0 if SKU_RE.search(q) else 0.0,
        float(sum(c.isdigit() for c in q)),
        1.0 if q.strip().endswith("?") else 0.0,
        1.0 if "to" in tset and toks and toks[0] in {"how", "what"} else 0.0,
    ]


def featurize(queries):
    return np.array([featurize_one(q) for q in queries], dtype=np.float32)


def heuristic_predict(queries):
    """Hand-written router: COMPLEX iff any strong advice/inference signal fires."""
    out = []
    for q in queries:
        toks = tokenize(q)
        tset = set(toks)
        complex_ = bool(
            (toks and toks[0] in QUESTION_WORDS)
            or (tset & SUPERLATIVES)
            or (tset & COMPARISON)
            or (tset & GIFT)
            or (tset & PRONOUNS)
            or q.strip().endswith("?")
            or ("for" in tset and (tset & (OCCASION | PERSONA)))
        )
        out.append("COMPLEX" if complex_ else "SIMPLE")
    return out
