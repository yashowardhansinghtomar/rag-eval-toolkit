"""Claim splitting on real-model output: numbered lists and refusals.

Both cases were found by running ragtk on real LLM answers, where list markers
such as "2." were scored as claims and honest refusals were scored as
hallucinations.
"""

from ragtk.evaluate import evaluate_case
from ragtk.data import Context, Example, RunRecord
from ragtk.generation import faithfulness
from ragtk.judges import HeuristicJudge
from ragtk.text import is_non_claim, split_claims, split_sentences

CTX = ["To cancel a subscription, open Settings, choose Billing, and select Cancel plan."]


def test_inline_numbered_list_markers_are_not_claims():
    answer = "Follow these steps: 1. Open Settings. 2. Choose Billing. 3. Select Cancel plan."
    assert split_claims(answer) == [
        "Follow these steps:", "Open Settings.", "Choose Billing.", "Select Cancel plan.",
    ]


def test_list_items_on_their_own_lines_split_without_full_stops():
    assert split_claims("Try this:\n1. Stretching\n2) Ice\n(3) Rest") == [
        "Try this:", "Stretching", "Ice", "Rest",
    ]


def test_list_marker_after_a_closing_bracket():
    answer = "Take shorter showers (Passage 1) 2. Replace your showerhead (Passage 1)."
    assert split_claims(answer) == [
        "Take shorter showers (Passage 1)", "Replace your showerhead (Passage 1).",
    ]


def test_numbers_that_end_a_sentence_are_kept():
    text = "It rained on May 5. The storm hit in 2010. It lasted 3 days."
    assert split_sentences(text) == ["It rained on May 5.", "The storm hit in 2010.", "It lasted 3 days."]
    assert split_sentences("It has (1) speed and (2) range.") == ["It has (1) speed and (2) range."]


def test_list_marker_number_is_not_checked_against_the_context():
    judge = HeuristicJudge()
    result = faithfulness("1. Open Settings. 2. Choose Billing.", ["Open Settings. Choose Billing."], judge)
    assert result.score == 1.0
    assert [c.claim for c in result.claims] == ["Open Settings.", "Choose Billing."]


def test_refusals_and_no_information_statements_are_not_claims():
    assert is_non_claim("Unable to answer based on given passages.")
    assert is_non_claim("The passages do not mention the price of the annual plan.")
    assert is_non_claim("This is not specified in the provided context.")
    assert not is_non_claim("Annual plans can be refunded within 14 days.")
    assert not is_non_claim("The plan does not include offline mode.")
    assert split_claims("I don't know. The passages don't say how to cancel.") == []


def test_a_refusal_that_goes_on_to_assert_something_stays_a_claim():
    sentence = "The passages do not give a date, but the company was founded in 1990."
    assert not is_non_claim(sentence)
    assert split_claims(sentence) == [sentence]


def test_a_refusal_phrase_late_in_a_sentence_or_about_the_reader_stays_a_claim():
    late = ("Lycopene may reduce the risk of prostate, cervical and breast cancer according to "
            "the second passage (unable to answer based on given passages).")
    reader = "If you are unable to find the style number, contact customer service."
    assert not is_non_claim(late)
    assert not is_non_claim(reader)
    assert is_non_claim("Based on the given passages, I am unable to answer this question.")
    assert split_claims(late + " " + reader) == [late, reader]


def test_claims_next_to_a_refusal_are_still_judged():
    judge = HeuristicJudge()
    answer = "To cancel, open Settings and choose Billing. Refunds take 30 days. Unable to answer the rest."
    result = faithfulness(answer, CTX, judge)
    assert [c.claim for c in result.claims] == [
        "To cancel, open Settings and choose Billing.", "Refunds take 30 days.",
    ]
    assert [c.verdict.supported for c in result.claims] == [True, False]


def test_a_pure_refusal_has_no_faithfulness_score_and_no_hallucination_tag():
    case = evaluate_case(
        Example(id="q1", question="How do I export my notes?", relevance={}),
        RunRecord(id="q1", retrieved=["billing#0"], contexts=[Context("billing#0", CTX[0])],
                  answer="Unable to answer based on the given passages."),
        HeuristicJudge(),
    )
    assert case.metrics["faithfulness"] is None
    assert "hallucination" not in case.tags and "retrieval_gap" not in case.tags
    assert case.metrics["answer_relevance"] == 0.0
