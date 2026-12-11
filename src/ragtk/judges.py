"""Judges decide whether a claim is supported and whether an answer is on topic.

Two implementations ship with the toolkit:

* :class:`HeuristicJudge` - deterministic and offline. It catches the common,
  costly failures (invented numbers, flipped negations, claims with little
  lexical support) and is what the test suite and CI use.
* :class:`LLMJudge` - wraps *any* text-completion function, so you can plug in
  a hosted or local model without this package depending on a vendor SDK.

Anything with ``name``, ``judge_claim`` and ``judge_relevance`` works as a judge.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from .text import (
    content_set,
    has_negation,
    is_refusal,
    negated_terms,
    numbers,
    split_sentences,
)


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


def _contradicts(claim: str, claim_terms: set[str], sentence: str) -> bool:
    """True when one side negates a word the other side asserts."""
    if has_negation(sentence) and not has_negation(claim):
        return bool(negated_terms(sentence) & claim_terms)
    if has_negation(claim) and not has_negation(sentence):
        return bool(negated_terms(claim) & content_set(sentence))
    return False


class HeuristicJudge:
    """Lexical-overlap judge with number and negation checks.

    A claim is supported when (1) every number in it appears in the context,
    (2) at least ``support_threshold`` of its content words appear in a single
    context sentence, and (3) neither side negates a word the other asserts.
    It cannot follow paraphrases or reasoning; use it as a fast first pass and
    calibrate it (``ragtk calibrate``) before trusting it on your domain.
    """

    name = "heuristic"

    def __init__(self, support_threshold: float = 0.6) -> None:
        if not 0 < support_threshold <= 1:
            raise ValueError("support_threshold must be in (0, 1]")
        self.support_threshold = support_threshold

    def judge_claim(self, claim: str, contexts: Sequence[str]) -> Verdict:
        claim_terms = content_set(claim)
        if not claim_terms:
            return Verdict(True, 1.0, "no checkable content")
        sentences = [s for ctx in contexts for s in split_sentences(ctx)]
        if not sentences:
            return Verdict(False, 0.0, "no context provided")

        missing_numbers = numbers(claim) - numbers(" ".join(contexts))
        if missing_numbers:
            listed = ", ".join(sorted(missing_numbers))
            return Verdict(False, 0.0, f"number(s) {listed} not found in context")

        best_sentence, best_cov = "", -1.0
        for sentence in sentences:
            cov = len(claim_terms & content_set(sentence)) / len(claim_terms)
            if cov > best_cov:
                best_sentence, best_cov = sentence, cov

        if best_cov < self.support_threshold:
            return Verdict(
                False,
                best_cov,
                f"only {best_cov:.0%} of claim terms in context; closest: '{_clip(best_sentence)}'",
            )
        if _contradicts(claim, claim_terms, best_sentence):
            return Verdict(
                False, best_cov, f"negation mismatch with: '{_clip(best_sentence)}'"
            )
        return Verdict(True, best_cov, f"supported by: '{_clip(best_sentence)}'")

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
