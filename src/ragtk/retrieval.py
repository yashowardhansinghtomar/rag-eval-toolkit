"""Ranking metrics for retrieval, with support for graded relevance.

``relevance`` maps a document/chunk id to a grade. Any grade >= 1 counts as
relevant for the binary metrics (recall, precision, hit rate, MRR, AP); nDCG
uses the grades directly with the ``2**grade - 1`` gain.
All functions return ``None`` when the question has no relevant documents,
because a score for an unanswerable query would be meaningless.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

Relevance = Mapping[str, int]


def _relevant_ids(relevance: Relevance) -> set[str]:
    return {doc_id for doc_id, grade in relevance.items() if grade >= 1}


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def recall_at_k(retrieved: Sequence[str], relevance: Relevance, k: int) -> float | None:
    _check_k(k)
    relevant = _relevant_ids(relevance)
    if not relevant:
        return None
    hits = len(relevant.intersection(retrieved[:k]))
    return hits / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevance: Relevance, k: int) -> float | None:
    """Relevant results in the top k divided by k (missing slots count as misses)."""
    _check_k(k)
    relevant = _relevant_ids(relevance)
    if not relevant:
        return None
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
    return hits / k


def hit_rate_at_k(retrieved: Sequence[str], relevance: Relevance, k: int) -> float | None:
    _check_k(k)
    relevant = _relevant_ids(relevance)
    if not relevant:
        return None
    return 1.0 if relevant.intersection(retrieved[:k]) else 0.0


def first_relevant_rank(retrieved: Sequence[str], relevance: Relevance) -> int | None:
    relevant = _relevant_ids(relevance)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return rank
    return None


def reciprocal_rank(retrieved: Sequence[str], relevance: Relevance) -> float | None:
    if not _relevant_ids(relevance):
        return None
    rank = first_relevant_rank(retrieved, relevance)
    return 0.0 if rank is None else 1.0 / rank


def average_precision(retrieved: Sequence[str], relevance: Relevance) -> float | None:
    relevant = _relevant_ids(relevance)
    if not relevant:
        return None
    hits = 0
    total = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant and doc_id not in seen:
            seen.add(doc_id)
            hits += 1
            total += hits / rank
    return total / len(relevant)


def dcg(grades: Sequence[int]) -> float:
    return sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))


def ndcg_at_k(retrieved: Sequence[str], relevance: Relevance, k: int) -> float | None:
    _check_k(k)
    if not _relevant_ids(relevance):
        return None
    seen: set[str] = set()
    gains = []
    for doc_id in retrieved[:k]:
        # A duplicated id earns credit only once.
        gains.append(0 if doc_id in seen else max(relevance.get(doc_id, 0), 0))
        seen.add(doc_id)
    ideal = sorted((g for g in relevance.values() if g > 0), reverse=True)[:k]
    return dcg(gains) / dcg(ideal)
