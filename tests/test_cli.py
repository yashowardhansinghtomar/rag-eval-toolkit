import json
import sys

from ragtk.cli import load_judge, main


def test_validate(data_dir, capsys):
    code = main(["validate", "--dataset", str(data_dir / "dataset.jsonl"), "--run", str(data_dir / "run_baseline.jsonl")])
    assert code == 0
    assert "ok" in capsys.readouterr().out


def test_evaluate_writes_all_outputs(data_dir, tmp_path):
    md, js, csv_path = tmp_path / "r.md", tmp_path / "r.json", tmp_path / "r.csv"
    code = main(["evaluate", "--dataset", str(data_dir / "dataset.jsonl"), "--run", str(data_dir / "run_baseline.jsonl"),
                 "--markdown", str(md), "--json", str(js), "--csv", str(csv_path), "--quiet", "--bootstrap", "200"])
    assert code == 0
    assert "## What went wrong" in md.read_text()
    data = json.loads(js.read_text())
    assert data["run"] == "run_baseline" and len(data["cases"]) == 10
    assert any(c["claims"] and not c["claims"][0]["supported"] for c in data["cases"])
    lines = csv_path.read_text().splitlines()
    assert lines[0].startswith("id,hit@1") and len(lines) == 11


def test_compare_exit_codes(data_dir, capsys):
    args = ["compare", "--dataset", str(data_dir / "dataset.jsonl"), "--quiet", "--bootstrap", "200",
            "--gate", "faithfulness", "--tolerance", "0.02"]
    base, new = str(data_dir / "run_baseline.jsonl"), str(data_dir / "run_improved.jsonl")
    assert main(args + ["--base", base, "--new", new]) == 0
    assert main(args + ["--base", new, "--new", base]) == 1


def test_calibrate_and_errors(data_dir, tmp_path, capsys):
    assert main(["calibrate", "--labels", str(data_dir / "claim_labels.jsonl")]) == 0
    assert "Cohen's kappa" in capsys.readouterr().out
    assert main(["evaluate", "--dataset", str(tmp_path / "missing.jsonl"), "--run", "x"]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["calibrate", "--labels", str(data_dir / "claim_labels.jsonl"), "--judge", "nonsense"]) == 2


def test_load_custom_judge_from_module(tmp_path, monkeypatch):
    (tmp_path / "my_judge.py").write_text(
        "from ragtk import LLMJudge\n"
        "def make():\n    return LLMJudge(lambda p: '{\"supported\": true}', name='mine')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    judge = load_judge("my_judge:make")
    assert judge.name == "mine"
    sys.modules.pop("my_judge", None)
