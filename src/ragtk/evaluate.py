"""Score one run against a dataset and diagnose where each failure comes from."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from . import retrieval as R
from .data import Example, RunRecord, validate
from .generation import ClaimResult, answer_f1, answer_relevance, faithfulness
from .judges import HeuristicJudge, Judge
from .stats import bootstrap_ci, mean

DEFAULT_KS = (1, 3, 5)

TAG_DESCRIPTIONS = {
    "retrieval_miss": "no relevant passage in the top k",
    "weak_ranking": "a relevant passage was found, but not at rank 1",
    "hallucination": "unsupported claim although relevant context was retrieved (generator fault)",
    "retrieval_gap": "unsupported claim and no relevant context retrieved (retriever fault)",
    "off_topic": "answer does not address the question",
}


@dataclass
class CaseResult:
    id: str
    question: str
    metrics: dict[str, float | None]
    tags: list[str]
    first_relevant_rank: int | None
    retrieved: list[str]
    answer: str | None
    claims: list[ClaimResult] = field(default_factory=list)


@dataclass
class MetricSummary:
    name: str
    mean: float
    ci_low: float
    ci_high: float
    n: int


@dataclass
class EvalReport:
    run_name: str
    judge_name: str
    ks: tuple[int, ...]
    cases: list[CaseResult]
    summary: dict[str, MetricSummary]
    tag_counts: dict[str, int]
    warnings: list[str]
    judge_parse_errors: int = 0

    def case(self, case_id: str) -> CaseResult:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise KeyError(case_id)


def metric_names(ks: Sequence[int]) -> list[str]:
    max_k = max(ks)
    names = ["hit@1"]
    names += [f"recall@{k}" for k in ks]
    names += [f"precision@{max_k}"]
    names += [f"ndcg@{k}" for k in ks]
    names += ["mrr", "map", "faithfulness", "answer_relevance", "answer_f1"]
    # Keep order, drop duplicates (e.g. when ks contains 1).
    return list(dict.fromkeys(names))


def _retrieval_metrics(example: Example, record: RunRecord, ks: Sequence[int]) -> dict:
    ret, rel = record.retrieved, example.relevance
    metrics: dict[str, float | None] = {"hit@1": R.hit_rate_at_k(ret, rel, 1)}
    for k in ks:
        metrics[f"recall@{k}"] = R.recall_at_k(ret, rel, k)
        metrics[f"ndcg@{k}"] = R.ndcg_at_k(ret, rel, k)
    metrics[f"precision@{max(ks)}"] = R.precision_at_k(ret, rel, max(ks))
    metrics["mrr"] = R.reciprocal_rank(ret, rel)
    metrics["map"] = R.average_precision(ret, rel)
    return metrics


def _evidence_seen(example: Example, record: RunRecord, found_in_top_k: bool) -> bool:
    """Did the generator see at least one relevant passage?

    When context ids are real document ids (they appear in ``retrieved``), check
    the contexts the generator was given; otherwise fall back to the top-k list.
    """
    context_ids = [ctx.id for ctx in record.contexts]
    if context_ids and set(context_ids) <= set(record.retrieved):
        return any(example.relevance.get(cid, 0) >= 1 for cid in context_ids)
    return found_in_top_k


def evaluate_case(
    example: Example,
    record: RunRecord,
    judge: Judge,
    ks: Sequence[int] = DEFAULT_KS,
    relevance_threshold: float = 0.35,
) -> CaseResult:
    metrics = _retrieval_metrics(example, record, ks)
    metrics.update(faithfulness=None, answer_relevance=None, answer_f1=None)
    claims: list[ClaimResult] = []
    if record.answer is not None:
        if record.contexts:
            faith = faithfulness(record.answer, record.context_texts, judge)
            metrics["faithfulness"] = faith.score
            claims = faith.claims
        metrics["answer_relevance"] = answer_relevance(example.question, record.answer, judge)
        if example.reference_answer:
            metrics["answer_f1"] = answer_f1(record.answer, example.reference_answer)

    max_k = max(ks)
    first_rank = R.first_relevant_rank(record.retrieved, example.relevance)
    has_relevant = any(g >= 1 for g in example.relevance.values())
    found = first_rank is not None and first_rank <= max_k

    tags = []
    if has_relevant and not found:
        tags.append("retrieval_miss")
    elif found and first_rank > 1:
        tags.append("weak_ranking")
    if any(not c.verdict.supported for c in claims):
        # Attribute the unsupported claim: did the generator have the evidence?
        tags.append(
            "hallucination"
            if not has_relevant or _evidence_seen(example, record, found)
            else "retrieval_gap"
        )
    relevance = metrics["answer_relevance"]
    if relevance is not None and relevance < relevance_threshold:
        tags.append("off_topic")

    return CaseResult(
        id=example.id,
        question=example.question,
        metrics=metrics,
        tags=tags,
        first_relevant_rank=first_rank,
        retrieved=list(record.retrieved),
        answer=record.answer,
        claims=claims,
    )


def summarize(
    cases: Sequence[CaseResult], names: Sequence[str], bootstrap: int, seed: int
) -> dict[str, MetricSummary]:
    summary = {}
    for name in names:
        values = [c.metrics[name] for c in cases if c.metrics.get(name) is not None]
        if not values:
            continue
        low, high = bootstrap_ci(values, n_resamples=bootstrap, seed=seed)
        summary[name] = MetricSummary(name, mean(values), low, high, len(values))
    return summary


def evaluate_run(
    dataset: Sequence[Example],
    run: Sequence[RunRecord],
    judge: Judge | None = None,
    ks: Sequence[int] = DEFAULT_KS,
    run_name: str = "run",
    bootstrap: int = 1000,
    seed: int = 7,
    relevance_threshold: float = 0.35,
) -> EvalReport:
    if not ks or any(k < 1 for k in ks):
        raise ValueError("ks must be a non-empty list of positive integers")
    ks = tuple(sorted(set(ks)))
    judge = judge or HeuristicJudge()
    by_id = {rec.id: rec for rec in run}
    cases = [
        evaluate_case(ex, by_id[ex.id], judge, ks, relevance_threshold)
        for ex in dataset
        if ex.id in by_id
    ]
    if not cases:
        raise ValueError("no question in the dataset has a matching run record")
    tag_counts = {tag: 0 for tag in TAG_DESCRIPTIONS}
    for case in cases:
        for tag in case.tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    return EvalReport(
        run_name=run_name,
        judge_name=getattr(judge, "name", type(judge).__name__),
        ks=ks,
        cases=cases,
        summary=summarize(cases, metric_names(ks), bootstrap, seed),
        tag_counts=tag_counts,
        warnings=validate(list(dataset), list(run)),
        judge_parse_errors=getattr(judge, "parse_errors", 0),
    )
