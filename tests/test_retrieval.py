import math

import pytest

from ragtk import retrieval as R

RETRIEVED = ["a", "b", "c", "d"]
REL = {"b": 2, "d": 1}


def test_recall_precision_hit():
    assert R.recall_at_k(RETRIEVED, REL, 1) == 0.0
    assert R.recall_at_k(RETRIEVED, REL, 2) == 0.5
    assert R.recall_at_k(RETRIEVED, REL, 4) == 1.0
    assert R.precision_at_k(RETRIEVED, REL, 2) == 0.5
    assert R.precision_at_k(RETRIEVED, REL, 10) == 0.2  # empty slots count as misses
    assert R.hit_rate_at_k(RETRIEVED, REL, 1) == 0.0
    assert R.hit_rate_at_k(RETRIEVED, REL, 2) == 1.0


def test_mrr_and_average_precision():
    assert R.first_relevant_rank(RETRIEVED, REL) == 2
    assert R.reciprocal_rank(RETRIEVED, REL) == 0.5
    assert R.average_precision(RETRIEVED, REL) == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert R.reciprocal_rank(["x", "y"], REL) == 0.0


def test_ndcg_matches_hand_calculation():
    dcg = 3 / math.log2(3) + 1 / math.log2(5)
    ideal = 3 / math.log2(2) + 1 / math.log2(3)
    assert R.ndcg_at_k(RETRIEVED, REL, 4) == pytest.approx(dcg / ideal)
    assert R.ndcg_at_k(RETRIEVED, REL, 4) == pytest.approx(0.6399, abs=1e-4)


def test_ndcg_perfect_ranking_is_one_and_graded():
    assert R.ndcg_at_k(["b", "d"], REL, 2) == pytest.approx(1.0)
    # Putting the grade-1 doc first is worse than the grade-2 doc first.
    assert R.ndcg_at_k(["d", "b"], REL, 2) < 1.0


def test_duplicates_are_not_double_counted():
    assert R.ndcg_at_k(["b", "b", "d"], REL, 3) == pytest.approx(R.ndcg_at_k(["b", "x", "d"], REL, 3))
    assert R.average_precision(["b", "b"], {"b": 1}) == 1.0


def test_list_relevance_and_no_relevant_docs():
    assert R.recall_at_k(["a"], {"a": 0}, 1) is None
    assert R.ndcg_at_k(["a"], {}, 3) is None
    assert R.reciprocal_rank([], {"a": 1}) == 0.0


def test_invalid_k():
    with pytest.raises(ValueError):
        R.recall_at_k(RETRIEVED, REL, 0)
