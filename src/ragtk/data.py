"""Dataset and run file formats.

The toolkit keeps *what should happen* (the dataset) separate from *what a
system did* (a run). That lets you score any RAG system, and compare two runs
against the same labelled questions.

Dataset row::

    {"id": "q01", "question": "...", "relevance": {"billing#0": 2, "billing#1": 1},
     "reference_answer": "optional gold answer"}

``relevance`` may also be a plain list of relevant ids (each gets grade 1).

Run row::

    {"id": "q01", "retrieved": ["billing#0", "storage#0"],
     "contexts": [{"id": "billing#0", "text": "..."}],
     "answer": "..."}

``contexts`` are the passages the generator actually saw; they are what
faithfulness is checked against. If ``retrieved`` is missing it is taken from
the context ids.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


class DataError(ValueError):
    """Raised when a dataset or run file cannot be used."""


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    relevance: dict[str, int]
    reference_answer: str | None = None


@dataclass(frozen=True)
class Context:
    id: str
    text: str


@dataclass(frozen=True)
class RunRecord:
    id: str
    retrieved: list[str]
    contexts: list[Context] = field(default_factory=list)
    answer: str | None = None

    @property
    def context_texts(self) -> list[str]:
        return [ctx.text for ctx in self.contexts]


def read_jsonl(path: str | Path) -> list[tuple[int, dict[str, Any]]]:
    """Return ``(line_number, row)`` pairs, skipping blank lines."""
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise DataError(f"{path}:{line_no}: each line must be a JSON object")
            rows.append((line_no, row))
    return rows


def _require_str(row: dict, key: str, where: str, optional: bool = False) -> str | None:
    value = row.get(key)
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise DataError(f"{where}: '{key}' must be a non-empty string")
    return value


def parse_relevance(value: Any, where: str) -> dict[str, int]:
    if value is None:
        return {}
    if isinstance(value, list):
        if not all(isinstance(v, str) and v for v in value):
            raise DataError(f"{where}: 'relevance' list must hold non-empty ids")
        return {doc_id: 1 for doc_id in value}
    if isinstance(value, dict):
        grades = {}
        for doc_id, grade in value.items():
            if isinstance(grade, bool) or not isinstance(grade, int) or grade < 0:
                raise DataError(
                    f"{where}: relevance grade for '{doc_id}' must be an integer >= 0"
                )
            grades[doc_id] = grade
        return grades
    raise DataError(f"{where}: 'relevance' must be a list of ids or an id->grade object")


def _check_unique(ids: Iterable[tuple[str, str]]) -> None:
    seen: dict[str, str] = {}
    for item_id, where in ids:
        if item_id in seen:
            raise DataError(f"{where}: duplicate id '{item_id}' (first seen at {seen[item_id]})")
        seen[item_id] = where


def load_dataset(path: str | Path) -> list[Example]:
    examples = []
    ids = []
    for line_no, row in read_jsonl(path):
        where = f"{path}:{line_no}"
        example_id = _require_str(row, "id", where)
        examples.append(
            Example(
                id=example_id,
                question=_require_str(row, "question", where),
                relevance=parse_relevance(row.get("relevance"), where),
                reference_answer=_require_str(row, "reference_answer", where, optional=True),
            )
        )
        ids.append((example_id, where))
    if not examples:
        raise DataError(f"{path}: dataset is empty")
    _check_unique(ids)
    return examples


def load_run(path: str | Path) -> list[RunRecord]:
    records = []
    ids = []
    for line_no, row in read_jsonl(path):
        where = f"{path}:{line_no}"
        record_id = _require_str(row, "id", where)
        contexts = []
        for i, ctx in enumerate(row.get("contexts") or []):
            if isinstance(ctx, str):
                ctx = {"id": f"ctx{i}", "text": ctx}
            if not isinstance(ctx, dict) or not isinstance(ctx.get("text"), str):
                raise DataError(f"{where}: each context needs a 'text' string")
            contexts.append(Context(id=str(ctx.get("id", f"ctx{i}")), text=ctx["text"]))
        retrieved = row.get("retrieved")
        if retrieved is None:
            retrieved = [ctx.id for ctx in contexts]
        if not isinstance(retrieved, list) or not all(isinstance(r, str) for r in retrieved):
            raise DataError(f"{where}: 'retrieved' must be a list of id strings")
        answer = row.get("answer")
        if answer is not None and not isinstance(answer, str):
            raise DataError(f"{where}: 'answer' must be a string")
        records.append(RunRecord(record_id, list(retrieved), contexts, answer))
        ids.append((record_id, where))
    if not records:
        raise DataError(f"{path}: run is empty")
    _check_unique(ids)
    return records


def validate(dataset: list[Example], run: list[RunRecord]) -> list[str]:
    """Problems that do not stop evaluation but make results harder to trust."""
    issues = []
    dataset_ids = {ex.id for ex in dataset}
    run_ids = {rec.id for rec in run}
    for missing in sorted(dataset_ids - run_ids):
        issues.append(f"question '{missing}' has no run record and will be skipped")
    for extra in sorted(run_ids - dataset_ids):
        issues.append(f"run record '{extra}' is not in the dataset and will be ignored")
    for ex in dataset:
        if not any(g >= 1 for g in ex.relevance.values()):
            issues.append(f"question '{ex.id}' has no relevant ids; retrieval metrics skipped")
    for rec in run:
        if rec.answer is None:
            issues.append(f"run record '{rec.id}' has no answer; answer metrics skipped")
        elif not rec.contexts:
            issues.append(f"run record '{rec.id}' has no contexts; faithfulness skipped")
        if len(set(rec.retrieved)) != len(rec.retrieved):
            issues.append(f"run record '{rec.id}' retrieves the same id more than once")
    return issues
