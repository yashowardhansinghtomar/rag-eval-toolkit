"""Judges decide whether a claim is supported and whether an answer is on topic.

Two implementations ship with the toolkit:

* :class:`HeuristicJudge` - deterministic and offline. It catches the common,
  costly failures (invented numbers, content the context never mentions,
  flipped negations) and is what the test suite and CI use.
* :class:`LLMJudge` - wraps *any* text-completion function, so you can plug in
  a hosted or local model without this package depending on a vendor SDK.

Anything with ``name``, ``judge_claim`` and ``judge_relevance`` works as a judge.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Protocol, Sequence

from .text import (
    SOFT_TERMS,
    claim_terms,
    content_set,
    has_negation,
    is_refusal,
    negated_terms,
    numbers,
    split_sentences,
    strip_source_refs,
    tokenize,
)

# The negation check only compares a claim with a context sentence that makes
# the same statement: most of the claim's content words are in the sentence
# and most of the sentence's are in the claim.
SAME_STATEMENT_CLAIM_SHARE = 0.8
SAME_STATEMENT_SENTENCE_SHARE = 0.6


@dataclass(frozen=True)
class Verdict:
    supported: bool
    score: float
    reason: str
    parse_error: bool = False


class Judge(Protocol):
    name: str

    def judge_claim(self, claim: str, contexts: Sequence[str]) -> Verdict: ...

    def judge_relevance(self, question: str, answer: str) -> float: ...


def _clip(text: str, limit: int = 90) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


# Words that deny or avoid without being a plain "not". Treated as negation in
# the contradiction check, so "avoid touching the screen" agrees with
# "do not touch the screen" instead of contradicting it.
_SOFT_NEGATIONS = frozenset(
    "avoid avoids avoiding avoided without prevent prevents preventing prevented unless neither "
    "refrain stop stops stopping fail fails failed lack lacks lacking instead rather".split()
)


def _negated(text: str) -> bool:
    return has_negation(text) or any(tok in _SOFT_NEGATIONS for tok in tokenize(text))


def _contradicts(claim: str, claim_terms: set[str], sentence: str) -> bool:
    """True when one side negates a word the other side asserts."""
    claim_negated, sentence_negated = _negated(claim), _negated(sentence)
    if sentence_negated and not claim_negated:
        return bool(negated_terms(sentence) & claim_terms)
    if claim_negated and not sentence_negated:
        return bool(negated_terms(claim) & content_set(sentence))
    return False


def _same_statement(claim_terms: set[str], sentence_terms: frozenset) -> bool:
    shared = len(claim_terms & sentence_terms)
    return (
        shared >= SAME_STATEMENT_CLAIM_SHARE * len(claim_terms)
        and shared >= SAME_STATEMENT_SENTENCE_SHARE * len(sentence_terms)
    )


@dataclass(frozen=True)
class _Evidence:
    """A set of context passages, split and indexed once."""

    sentences: tuple[str, ...]
    term_sets: tuple[frozenset, ...]
    passage_of: tuple[int, ...]
    vocabulary: frozenset
    numbers: frozenset


@lru_cache(maxsize=256)
def _index_contexts(contexts: tuple[str, ...]) -> _Evidence:
    sentences, term_sets, passage_of = [], [], []
    for index, context in enumerate(contexts):
        for sentence in split_sentences(context):
            sentences.append(sentence)
            term_sets.append(frozenset(content_set(sentence)))
            passage_of.append(index)
    vocabulary = frozenset().union(*term_sets) if term_sets else frozenset()
    return _Evidence(tuple(sentences), tuple(term_sets), tuple(passage_of), vocabulary,
                     frozenset(numbers(" ".join(contexts))))


class HeuristicJudge:
    """Word-level judge: does the claim say something the context does not?

    Source pointers ("Passage 2") are removed from the claim, and framing or
    filler words that the context does not use ("Based on the given passages",
    "importantly") are ignored. The claim is then supported unless:

    1. a number in it appears nowhere in the context;
    2. it adds new content: ``max_new_terms`` or more of its content words
       appear nowhere in the context, or at least ``min_new_terms`` do and they
       make up ``new_share`` or more of the claim;
    3. its words are scattered: less than ``support_threshold`` of them appear
       in the best run of ``window`` neighbouring context sentences;
    4. it reads as the same statement as one context sentence with the negation
       flipped.

    It cannot follow paraphrase or reasoning and it cannot tell who a sentence
    is about; use it as a fast first pass and calibrate it (``ragtk
    calibrate``) before trusting it on your domain.
    """

    name = "heuristic"

    def __init__(
        self,
        support_threshold: float = 0.3,
        max_new_terms: int = 6,
        min_new_terms: int = 3,
        new_share: float = 0.4,
        window: int = 3,
    ) -> None:
        if not 0 < support_threshold <= 1:
            raise ValueError("support_threshold must be in (0, 1]")
        if not 0 < new_share <= 1:
            raise ValueError("new_share must be in (0, 1]")
        if min(max_new_terms, min_new_terms, window) < 1:
            raise ValueError("max_new_terms, min_new_terms and window must be at least 1")
        self.support_threshold = support_threshold
        self.max_new_terms = max_new_terms
        self.min_new_terms = min_new_terms
        self.new_share = new_share
        self.window = window

    def _best_evidence(self, terms: set[str], evidence: _Evidence) -> tuple[float, int]:
        """Coverage of ``terms`` by the best window of sentences, and the closest sentence in it."""
        sets, passage_of = evidence.term_sets, evidence.passage_of
        best_cov, best_start, best_end = -1.0, 0, 1
        for start in range(len(sets)):
            found: set[str] = set()
            end = start
            while end < len(sets) and end - start < self.window and passage_of[end] == passage_of[start]:
                found |= terms & sets[end]
                end += 1
            cov = len(found) / len(terms)
            if cov > best_cov:
                best_cov, best_start, best_end = cov, start, end
        closest = max(range(best_start, best_end), key=lambda i: len(terms & sets[i]))
        return best_cov, closest

    def judge_claim(self, claim: str, contexts: Sequence[str]) -> Verdict:
        evidence = _index_contexts(tuple(contexts))
        words = claim_terms(claim)
        # Framing and filler words the context does not use are not checked.
        terms = {t for t in words if t in evidence.vocabulary or t not in SOFT_TERMS}
        claim_numbers = numbers(strip_source_refs(claim))
        if not terms and not claim_numbers:
            return Verdict(True, 1.0, "no checkable content")
        if not evidence.sentences:
            return Verdict(False, 0.0, "no context provided")

        missing_numbers = claim_numbers - evidence.numbers
        if missing_numbers:
            listed = ", ".join(sorted(missing_numbers))
            return Verdict(False, 0.0, f"number(s) {listed} not found in context")
        if not terms:
            return Verdict(True, 1.0, "no checkable content")

        coverage, closest = self._best_evidence(terms, evidence)
        sentence = evidence.sentences[closest]
        new_terms = sorted(words[t] for t in terms - evidence.vocabulary)
        if len(new_terms) >= self.max_new_terms or (
            len(new_terms) >= self.min_new_terms
            and len(new_terms) / len(terms) >= self.new_share
        ):
            shown = ", ".join(new_terms[:6]) + (", ..." if len(new_terms) > 6 else "")
            return Verdict(
                False, coverage, f"{len(new_terms)} content words not in context: {shown}"
            )
        if coverage < self.support_threshold:
            return Verdict(
                False,
                coverage,
                f"only {coverage:.0%} of claim terms in context; closest: '{_clip(sentence)}'",
            )
        if _same_statement(terms, evidence.term_sets[closest]) and _contradicts(claim, terms, sentence):
            return Verdict(False, coverage, f"negation mismatch with: '{_clip(sentence)}'")
        return Verdict(True, coverage, f"supported by: '{_clip(sentence)}'")

    def judge_relevance(self, question: str, answer: str) -> float:
        """Share of the question's content words that the answer addresses."""
        if not answer.strip() or is_refusal(answer):
            return 0.0
        question_terms = content_set(question)
        if not question_terms:
            return 1.0
        return len(question_terms & content_set(answer)) / len(question_terms)


CLAIM_PROMPT = """You are a strict fact-checker for a retrieval-augmented system.
Decide whether the CLAIM is fully supported by the CONTEXT passages.
Use only the context. If any part of the claim is missing from or contradicted
by the context, it is not supported.

CONTEXT:
{contexts}

CLAIM:
{claim}

Reply with a single JSON object and nothing else:
{{"supported": true or false, "reason": "one short sentence"}}"""

RELEVANCE_PROMPT = """Rate how directly the ANSWER addresses the QUESTION.
Ignore whether the answer is factually correct; judge only relevance.
1 = unrelated or a refusal, 3 = partly addresses it, 5 = fully and directly answers it.

QUESTION:
{question}

ANSWER:
{answer}

Reply with a single JSON object and nothing else:
{{"score": 1-5, "reason": "one short sentence"}}"""


def parse_json_object(raw: str) -> dict | None:
    """Pull the first JSON object out of a model reply (code fences allowed)."""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None


def _as_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "yes", "supported"}:
        return True
    if isinstance(value, str) and value.strip().lower() in {"false", "no", "unsupported"}:
        return False
    return None


class LLMJudge:
    """Judge backed by a ``complete(prompt) -> str`` function.

    Replies that cannot be parsed count as *unsupported* / relevance 0 and are
    tallied in ``parse_errors``, so a broken judge shows up in the report
    instead of silently inflating scores. Identical prompts are cached.
    """

    def __init__(self, complete: Callable[[str], str], name: str = "llm") -> None:
        self.complete = complete
        self.name = name
        self.parse_errors = 0
        self.calls = 0
        self._cache: dict[str, str] = {}

    def _ask(self, prompt: str) -> str:
        if prompt not in self._cache:
            self.calls += 1
            self._cache[prompt] = self.complete(prompt)
        return self._cache[prompt]

    def judge_claim(self, claim: str, contexts: Sequence[str]) -> Verdict:
        if not contexts:
            return Verdict(False, 0.0, "no context provided")
        numbered = "\n".join(f"[{i}] {ctx}" for i, ctx in enumerate(contexts, start=1))
        data = parse_json_object(self._ask(CLAIM_PROMPT.format(contexts=numbered, claim=claim)))
        supported = _as_bool(data.get("supported")) if data else None
        if supported is None:
            self.parse_errors += 1
            return Verdict(False, 0.0, "could not parse judge reply", parse_error=True)
        reason = str(data.get("reason", "")).strip()[:300]
        return Verdict(supported, 1.0 if supported else 0.0, reason)

    def judge_relevance(self, question: str, answer: str) -> float:
        data = parse_json_object(
            self._ask(RELEVANCE_PROMPT.format(question=question, answer=answer))
        )
        try:
            score = float(data["score"]) if data else None
        except (KeyError, TypeError, ValueError):
            score = None
        if score is None:
            self.parse_errors += 1
            return 0.0
        return min(max((score - 1) / 4, 0.0), 1.0)
