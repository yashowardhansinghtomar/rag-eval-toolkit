"""The heuristic judge's rules, one behaviour per test."""

import pytest

from ragtk.judges import HeuristicJudge
from ragtk.text import claim_terms, content_tokens, negated_terms, stem, strip_source_refs, tokenize

CTX = [
    "Annual plans can be refunded within 14 days of purchase. Refunds go back to the original card.",
    "Lost vault passwords cannot be recovered by support.",
    "Do not rinse the pan with cold water. Let it cool for 10 minutes first.",
]


@pytest.fixture
def judge():
    return HeuristicJudge()


def test_framing_words_do_not_count_against_a_claim(judge):
    verdict = judge.judge_claim(
        "Based on the given passages, it is important to note that annual plans can be refunded.", CTX)
    assert verdict.supported


def test_source_pointers_are_not_checked(judge):
    assert strip_source_refs("Refunds take 14 days (Passage 2).").split() == ["Refunds", "take", "14", "days", "."]
    assert "5" not in claim_terms("Follow steps 4 and 5 to cancel.")
    # "Passage 3" is a pointer, not a number the context must contain.
    assert judge.judge_claim("According to passage 3, annual plans can be refunded within 14 days.", CTX).supported
    # A real number is still checked.
    verdict = judge.judge_claim("According to passage 3, annual plans can be refunded within 30 days.", CTX)
    assert not verdict.supported and "30" in verdict.reason


def test_claim_may_merge_neighbouring_sentences(judge):
    verdict = judge.judge_claim("Annual plans can be refunded within 14 days, back to the original card.", CTX)
    assert verdict.supported


def test_claim_with_new_content_is_flagged(judge):
    verdict = judge.judge_claim(
        "Annual plans include a dedicated account manager and priority phone support.", CTX)
    assert not verdict.supported
    assert "content words not in context" in verdict.reason
    assert "manager" in verdict.reason


def test_one_or_two_new_words_are_tolerated(judge):
    # Known limit: a short claim with fewer than min_new_terms new words passes.
    assert judge.judge_claim("Annual plans can be refunded quickly within 14 days.", CTX).supported
    strict = HeuristicJudge(min_new_terms=1, new_share=0.1)
    assert not strict.judge_claim("Annual plans can be refunded quickly within 14 days.", CTX).supported


def test_long_claim_with_many_new_words_is_flagged(judge):
    claim = ("Annual plans can be refunded within 14 days of purchase, and customers in Europe also get "
             "a free upgrade, a loyalty discount, a printed invoice and a welcome gift.")
    verdict = judge.judge_claim(claim, CTX)
    assert not verdict.supported and "content words not in context" in verdict.reason


def test_chat_filler_has_nothing_to_check(judge):
    for text in ("Let me know if you have any other questions.", "Enjoy!", "Here are the steps:"):
        verdict = judge.judge_claim(text, CTX)
        assert verdict.supported
    assert judge.judge_claim("Enjoy!", CTX).reason == "no checkable content"
    # A bare number is still checked even when no other word is.
    assert not judge.judge_claim("It takes 45.", CTX).supported


def test_curly_apostrophes_and_possessives():
    assert tokenize("It doesn’t sync") == ["it", "doesn't", "sync"]
    assert "sync" in negated_terms("It doesn’t sync offline")
    assert stem("notebook") in content_tokens("the notebook's owner")


def test_negation_scope_stops_at_a_clause_break():
    negated = negated_terms("With the engine not running, disconnect the battery cable")
    assert stem("engine") in negated
    assert stem("disconnect") not in negated and stem("battery") not in negated


def test_avoid_agrees_with_do_not(judge):
    assert judge.judge_claim("Avoid rinsing the pan with cold water.", CTX).supported
    verdict = judge.judge_claim("Rinse the pan with cold water.", CTX)
    assert not verdict.supported and "negation" in verdict.reason


def test_negation_needs_the_same_statement(judge):
    # The context sentence about passwords is negated, but this claim is a
    # different statement that only shares a couple of its words.
    ctx = ["Support cannot recover lost vault passwords. Support can help with billing questions and refunds."]
    assert judge.judge_claim("Support can help with billing questions.", ctx).supported


def test_parameter_validation():
    for kwargs in ({"new_share": 0}, {"new_share": 1.5}, {"max_new_terms": 0}, {"min_new_terms": 0}, {"window": 0}):
        with pytest.raises(ValueError):
            HeuristicJudge(**kwargs)
