"""Answer-quality metrics: faithfulness, answer relevance and reference F1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .judges import Judge, Verdict
from .text import split_claims, token_f1


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: Verdict


@dataclass(frozen=True)
class FaithfulnessResult:
    score: float | None
    claims: list[ClaimResult]

    @property
    def unsupported(self) -> list[ClaimResult]:
        return [c for c in self.claims if not c.verdict.supported]


def faithfulness(answer: str, contexts: Sequence[str], judge: Judge) -> FaithfulnessResult:
    """Share of the answer's claims that the judge finds supported by ``contexts``.

    Returns ``score=None`` when the answer has no checkable claims (for example
    a bare "Yes.").
    """
    claims = split_claims(answer)
    if not claims:
        return FaithfulnessResult(None, [])
    results = [ClaimResult(claim, judge.judge_claim(claim, contexts)) for claim in claims]
    supported = sum(1 for r in results if r.verdict.supported)
    return FaithfulnessResult(supported / len(results), results)


def answer_relevance(question: str, answer: str, judge: Judge) -> float:
    return judge.judge_relevance(question, answer)


def answer_f1(answer: str, reference: str) -> float:
    return token_f1(answer, reference)
