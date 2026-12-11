import json

import pytest

from ragtk.data import DataError, load_dataset, load_run, validate


def write(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
    return path


def test_sample_files_load(data_dir):
    dataset = load_dataset(data_dir / "dataset.jsonl")
    run = load_run(data_dir / "run_baseline.jsonl")
    assert len(dataset) == len(run) == 10
    assert validate(dataset, run) == []
    assert dataset[0].relevance == {"billing#0": 2}


def test_relevance_list_and_retrieved_from_contexts(tmp_path):
    ds = load_dataset(write(tmp_path, "d.jsonl", [{"id": "q", "question": "?", "relevance": ["a", "b"]}]))
    assert ds[0].relevance == {"a": 1, "b": 1}
    run = load_run(write(tmp_path, "r.jsonl", [{"id": "q", "contexts": [{"id": "a", "text": "x"}, "plain text"]}]))
    assert run[0].retrieved == ["a", "ctx1"]
    assert run[0].context_texts == ["x", "plain text"]


@pytest.mark.parametrize(
    "row, message",
    [
        ({"question": "?"}, "'id'"),
        ({"id": "q", "question": ""}, "'question'"),
        ({"id": "q", "question": "?", "relevance": {"a": -1}}, "grade"),
        ({"id": "q", "question": "?", "relevance": {"a": True}}, "grade"),
        ({"id": "q", "question": "?", "relevance": "a"}, "relevance"),
    ],
)
def test_dataset_errors(tmp_path, row, message):
    with pytest.raises(DataError, match=message):
        load_dataset(write(tmp_path, "d.jsonl", [row]))


def test_bad_json_duplicates_and_empty(tmp_path):
    with pytest.raises(DataError, match="invalid JSON"):
        load_dataset(write(tmp_path, "a.jsonl", ["{not json"]))
    with pytest.raises(DataError, match="duplicate id"):
        load_dataset(write(tmp_path, "b.jsonl", [{"id": "q", "question": "?"}] * 2))
    with pytest.raises(DataError, match="empty"):
        load_dataset(write(tmp_path, "c.jsonl", []))
    with pytest.raises(DataError, match="retrieved"):
        load_run(write(tmp_path, "r.jsonl", [{"id": "q", "retrieved": "a"}]))


def test_validate_reports_mismatches(tmp_path):
    dataset = load_dataset(write(tmp_path, "d.jsonl", [
        {"id": "q1", "question": "?", "relevance": {"a": 1}},
        {"id": "q2", "question": "?"},
    ]))
    run = load_run(write(tmp_path, "r.jsonl", [
        {"id": "q2", "retrieved": ["a", "a"]},
        {"id": "q3", "retrieved": []},
    ]))
    issues = " | ".join(validate(dataset, run))
    for fragment in ["'q1' has no run record", "'q3' is not in the dataset",
                     "'q2' has no relevant ids", "no answer", "same id more than once"]:
        assert fragment in issues
