import pytest

from ragtk.judges import HeuristicJudge, LLMJudge, parse_json_object
from ragtk.text import negated_terms, numbers, split_claims, stem, token_f1

CTX = [
    "Annual plans can be refunded within 14 days of purchase.",
    "Lost vault passwords cannot be recovered by support.",
    "Offline mode lets you edit notes with no connection in the mobile and desktop apps.",
]


def test_split_claims_drops_citations_and_bare_yes_no():
    claims = split_claims("Yes. Plans can be refunded within 14 days. [billing#0] No.")
    assert claims == ["Plans can be refunded within 14 days."]


def test_stem_and_numbers():
    assert stem("refunded") == stem("refund")
    assert stem("passwords") == stem("password")
    assert stem("editing") == stem("edit")
    assert numbers("costs 6 dollars or 60.0 per year, version 2.50") == {"6", "60", "2.5"}


def test_negated_terms_scope():
    assert {"password", "recover"} <= negated_terms(CTX[1])
    assert "mobil" not in negated_terms(CTX[2])


def test_token_f1():
    assert token_f1("refund within 14 days", "refund within 14 days") == 1.0
    assert token_f1("totally different", "refund within 14 days") == 0.0
    assert 0 < token_f1("refund in 14 days", "refund within 14 days") < 1


@pytest.fixture
def judge():
    return HeuristicJudge()


def test_heuristic_supports_grounded_claim(judge):
    verdict = judge.judge_claim("Annual plans can be refunded within 14 days.", CTX)
    assert verdict.supported
    assert "supported by" in verdict.reason


def test_heuristic_catches_invented_number(judge):
    verdict = judge.judge_claim("Annual plans can be refunded within 30 days.", CTX)
    assert not verdict.supported
    assert "30" in verdict.reason


def test_heuristic_catches_flipped_negation(judge):
    verdict = judge.judge_claim("Support can recover lost vault passwords.", CTX)
    assert not verdict.supported
    assert "negation" in verdict.reason


def test_heuristic_ignores_unrelated_negation(judge):
    # The context's "no connection" does not contradict a claim about which apps work offline.
    verdict = judge.judge_claim("Offline editing works in the mobile and desktop apps.", CTX)
    assert verdict.supported


def test_heuristic_low_coverage_and_no_context(judge):
    assert not judge.judge_claim("Exports can be scheduled every night.", CTX).supported
    assert not judge.judge_claim("Plans can be refunded.", []).supported


def test_heuristic_relevance(judge):
    q = "Can I edit notes offline in the web app?"
    assert judge.judge_relevance(q, "The web app needs a connection, so you cannot edit offline there.") > 0.5
    assert judge.judge_relevance(q, "Notes sync automatically across devices.") < 0.35
    assert judge.judge_relevance(q, "I don't know.") == 0.0


def test_threshold_validation():
    with pytest.raises(ValueError):
        HeuristicJudge(support_threshold=0)


def test_parse_json_object_variants():
    assert parse_json_object('{"supported": true}') == {"supported": True}
    assert parse_json_object('```json\n{"score": 4}\n```') == {"score": 4}
    assert parse_json_object('Sure! {"supported": false, "reason": "x"} hope that helps') == {
        "supported": False, "reason": "x"}
    assert parse_json_object("no json here") is None


def test_llm_judge_uses_completion_and_caches():
    prompts = []

    def complete(prompt):
        prompts.append(prompt)
        if "CLAIM:" in prompt:
            return '{"supported": "yes", "reason": "stated in passage 1"}'
        return '{"score": 5, "reason": "direct"}'

    judge = LLMJudge(complete)
    verdict = judge.judge_claim("Refunds within 14 days.", CTX)
    assert verdict.supported and verdict.reason == "stated in passage 1"
    assert "[1] Annual plans" in prompts[0]
    judge.judge_claim("Refunds within 14 days.", CTX)  # cached
    assert judge.calls == 1
    assert judge.judge_relevance("q?", "a") == 1.0
    assert judge.parse_errors == 0


def test_llm_judge_counts_unparseable_replies_as_failures():
    judge = LLMJudge(lambda prompt: "I think it's fine")
    verdict = judge.judge_claim("Refunds within 14 days.", CTX)
    assert not verdict.supported and verdict.parse_error
    assert judge.judge_relevance("q?", "a") == 0.0
    assert judge.parse_errors == 2


def test_llm_judge_clips_relevance_scale():
    judge = LLMJudge(lambda prompt: '{"score": 9}')
    assert judge.judge_relevance("q?", "a") == 1.0
    judge = LLMJudge(lambda prompt: '{"score": 3}')
    assert judge.judge_relevance("q?", "a") == 0.5
