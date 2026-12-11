import pytest

from ragtk import compare_reports, evaluate_run, load_dataset, load_run
from ragtk.calibrate import calibrate, load_labels
from ragtk.data import Context, Example, RunRecord
from ragtk.judges import HeuristicJudge, LLMJudge


@pytest.fixture
def reports(data_dir):
    dataset = load_dataset(data_dir / "dataset.jsonl")
    base = evaluate_run(dataset, load_run(data_dir / "run_baseline.jsonl"), run_name="baseline", bootstrap=300)
    new = evaluate_run(dataset, load_run(data_dir / "run_improved.jsonl"), run_name="improved", bootstrap=300)
    return base, new


def test_baseline_finds_planted_failures(reports):
    base, _ = reports
    assert "hallucination" in base.case("q05").tags      # flipped fact, evidence was retrieved
    assert "hallucination" in base.case("q07").tags      # invented number
    assert "retrieval_gap" in base.case("q06").tags      # generator never saw the right passage
    assert "off_topic" in base.case("q09").tags          # faithful but answers another question
    assert base.case("q09").metrics["faithfulness"] == 1.0
    assert base.case("q02").tags == ["weak_ranking"]
    assert base.tag_counts["hallucination"] == 2
    assert base.summary["faithfulness"].mean == pytest.approx(0.7)
    assert base.summary["recall@5"].mean == pytest.approx(0.95)


def test_summary_has_intervals_and_expected_metrics(reports):
    base, _ = reports
    names = list(base.summary)
    assert names[:3] == ["hit@1", "recall@1", "recall@3"]
    for s in base.summary.values():
        assert s.ci_low <= s.mean <= s.ci_high
        assert s.n == 10


def test_improved_run_and_comparison(reports):
    base, new = reports
    assert new.summary["faithfulness"].mean == 1.0
    comp = compare_reports(base, new, gate=["ndcg@5", "faithfulness"], tolerance=0.02, bootstrap=300)
    assert comp.passed
    assert comp.delta("faithfulness").delta == pytest.approx(0.3)
    assert comp.delta("faithfulness").significant
    # The improved run still made q10's ranking worse, and the comparison says so.
    assert [(r.id, r.metric) for r in comp.regressions] == [("q10", "ndcg@5")]


def test_gate_fails_on_regression(reports):
    base, new = reports
    comp = compare_reports(new, base, gate=["faithfulness"], tolerance=0.05, bootstrap=300)
    assert not comp.passed
    assert comp.failed == ["faithfulness"]
    with pytest.raises(ValueError, match="not available"):
        compare_reports(base, new, gate=["bleu"])


def test_unanswerable_question_and_missing_answer():
    dataset = [Example("q", "Is there a refund?", {})]
    run = [RunRecord("q", ["a"], [Context("a", "Refunds are not offered.")], "Refunds are offered.")]
    report = evaluate_run(dataset, run, bootstrap=0)
    case = report.case("q")
    assert case.metrics["ndcg@5"] is None and "retrieval_miss" not in case.tags
    assert "hallucination" in case.tags  # no labelled evidence, so blame the generator
    report = evaluate_run(dataset, [RunRecord("q", ["a"])], bootstrap=0)
    assert report.case("q").metrics["faithfulness"] is None
    assert "faithfulness" not in report.summary


def test_custom_judge_plugs_in(data_dir):
    judge = LLMJudge(lambda p: '{"supported": true}' if "CLAIM:" in p else '{"score": 5}', name="always-yes")
    report = evaluate_run(load_dataset(data_dir / "dataset.jsonl"), load_run(data_dir / "run_baseline.jsonl"),
                          judge=judge, bootstrap=0)
    assert report.judge_name == "always-yes"
    assert report.summary["faithfulness"].mean == 1.0


def test_evaluate_input_errors(data_dir):
    dataset = load_dataset(data_dir / "dataset.jsonl")
    with pytest.raises(ValueError):
        evaluate_run(dataset, load_run(data_dir / "run_baseline.jsonl"), ks=[0])
    with pytest.raises(ValueError, match="no question"):
        evaluate_run(dataset, [RunRecord("zzz", [])])


def test_calibration_on_sample_labels(data_dir):
    rep = calibrate(load_labels(data_dir / "claim_labels.jsonl"), HeuristicJudge())
    assert rep.n == 18
    assert sum(rep.confusion.values()) == 18
    assert len(rep.disagreements) == rep.confusion["judge_too_lenient"] + rep.confusion["judge_too_strict"]
    assert -1 <= rep.kappa <= 1
    labels = {item.claim: item.human_supported for item in load_labels(data_dir / "claim_labels.jsonl")}

    def oracle(prompt):  # a fake model that always agrees with the human label
        claim = prompt.split("CLAIM:\n", 1)[1].split("\n", 1)[0]
        return '{"supported": %s}' % str(labels[claim]).lower()

    perfect = LLMJudge(oracle)
    rep = calibrate(load_labels(data_dir / "claim_labels.jsonl"), perfect)
    assert rep.accuracy == 1.0 and rep.kappa == 1.0 and not rep.disagreements
