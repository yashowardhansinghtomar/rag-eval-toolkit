"""Small, dependency-free text utilities shared by the metrics and judges."""

from __future__ import annotations

import re
from collections import Counter

STOPWORDS = frozenset(
    """
    a about after also an and any are as at be been but by can could did do does
    each for from get had has have how i if in into is it its just know make may
    me more most my need of on only or other our over same should so some such
    tell than that the their them then there these they this to up use very want
    was we were what when where which who whom whose why will with would yes you
    your
    """.split()
)

NEGATIONS = frozenset(
    "not no never cannot can't cant won't don't doesn't isn't aren't nor none".split()
)

REFUSAL_PATTERNS = (
    re.compile(r"\bi (?:do not|don't) know\b", re.I),
    re.compile(r"\b(?:cannot|can't|unable to) (?:answer|help with|find)\b", re.I),
    re.compile(r"\bnot (?:enough|sufficient) information\b", re.I),
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_CITATION_RE = re.compile(r"\[[^\]]*\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
# Numbered-list markers ("1.", "2)", "(3)") are layout, not content. One at the
# start of a line, or right after closing punctuation and before a capital
# ("... the tap. 2. Replace ..."), starts a new sentence and is dropped.
_LINE_LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*\(?\d{1,2}[.)][ \t]+")
_INLINE_LIST_MARKER_RE = re.compile(r"(?<=[.!?:;)])\s+\(?\d{1,2}[.)]\s+(?=[A-Z\"'(])")
_BREAK = "\u2029"

# Statements that the context lacks the answer ("The passages do not mention
# ..."). Like refusals, they report on the context instead of asserting a fact
# from it, so they are not claims a judge can check against that context.
NO_INFO_PATTERNS = (
    re.compile(
        r"\b(?:passages?|contexts?|documents?|sources?|text|articles?)\b[^.!?]{0,40}?"
        r"\b(?:do|does|did)(?: not|n't) (?:provide|contain|mention|include|specify|state|say|"
        r"address|give|offer|discuss|cover|have)\b", re.I),
    re.compile(
        r"\bnot (?:mentioned|provided|specified|stated|discussed|addressed|covered|given) in "
        r"(?:any of )?(?:the |these |those )?(?:given |provided |above |retrieved )?"
        r"(?:passages?|contexts?|documents?|sources?|text|articles?)\b", re.I),
)
_NON_CLAIM_LEAD_WORDS = 8
_CONTRAST_RE = re.compile(r"\b(?:but|however|although|though|while|whereas|except|yet)\b", re.I)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, keeping simple contractions like ``can't``."""
    return _TOKEN_RE.findall(text.lower())


def stem(token: str) -> str:
    """A deliberately tiny suffix stripper so ``refunded`` matches ``refund``."""
    if token.isdigit():
        return token
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us")):
        token = token[:-1]
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def content_tokens(text: str) -> list[str]:
    """Stemmed tokens with stopwords and negation words removed."""
    return [
        stem(tok)
        for tok in tokenize(text)
        if tok not in STOPWORDS and tok not in NEGATIONS
    ]


def content_set(text: str) -> set[str]:
    return set(content_tokens(text))


def has_negation(text: str) -> bool:
    return any(tok in NEGATIONS for tok in tokenize(text))


def negated_terms(text: str, before: int = 1, after: int = 3) -> set[str]:
    """Stemmed content words close to a negation word (its rough scope).

    English negation mostly scopes forward, so the window takes one token before
    and three after: ``"passwords cannot be recovered"`` -> {"password", "recover"}.
    Used to tell a real contradiction from an unrelated "no" in the same sentence.
    """
    tokens = tokenize(text)
    terms: set[str] = set()
    for i, tok in enumerate(tokens):
        if tok in NEGATIONS:
            for near in tokens[max(0, i - before) : i + after + 1]:
                if near not in STOPWORDS and near not in NEGATIONS:
                    terms.add(stem(near))
    return terms


def numbers(text: str) -> set[str]:
    """Numbers mentioned in ``text``, normalised so ``14.0`` equals ``14``."""
    found = set()
    for raw in _NUMBER_RE.findall(text):
        value = raw.rstrip("0").rstrip(".") if "." in raw else raw
        found.add(value.lstrip("0") or "0")
    return found


def strip_citations(text: str) -> str:
    return _CITATION_RE.sub("", text)


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences.

    Citation markers like ``[doc#0]`` and numbered-list markers like ``2.`` are
    dropped, and each list item starts a sentence of its own.
    """
    text = strip_citations(text).replace(_BREAK, " ")
    text = _LINE_LIST_MARKER_RE.sub(_BREAK, text)
    text = _INLINE_LIST_MARKER_RE.sub(_BREAK, text)
    sentences = []
    for block in text.split(_BREAK):
        cleaned = " ".join(block.split())
        if cleaned:
            sentences += [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    return sentences


def is_refusal(text: str) -> bool:
    return any(pattern.search(text) for pattern in REFUSAL_PATTERNS)


def is_non_claim(sentence: str) -> bool:
    """True for a sentence that refuses or only says the context lacks the answer.

    Such a sentence reports on the context ("Unable to answer based on the given
    passages", "The passages do not mention the price") instead of asserting a
    fact from it, so a judge that checks claims against that context has
    nothing to check. To avoid hiding real claims the test is narrow: the
    phrase must open the sentence (at most ``_NON_CLAIM_LEAD_WORDS`` words
    before it), must not be about the reader ("if you are unable to find ..."),
    and the sentence must not go on to assert something ("..., but it was
    founded in 1990").
    """
    if _CONTRAST_RE.search(sentence):
        return False
    for pattern in REFUSAL_PATTERNS + NO_INFO_PATTERNS:
        match = pattern.search(sentence)
        if match:
            lead = tokenize(sentence[: match.start()])
            if len(lead) <= _NON_CLAIM_LEAD_WORDS and "you" not in lead[-3:]:
                return True
    return False


def split_claims(answer: str) -> list[str]:
    """Sentences that carry checkable content.

    Skipped: sentences without content words (``Yes.``), and refusals or
    statements that the context lacks the answer (see :func:`is_non_claim`).
    """
    return [s for s in split_sentences(answer) if content_tokens(s) and not is_non_claim(s)]


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1 over content tokens."""
    pred = Counter(content_tokens(prediction))
    ref = Counter(content_tokens(reference))
    if not pred and not ref:
        return 1.0
    overlap = sum((pred & ref).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)
