"""Measure how well a judge agrees with human support labels.

An LLM-as-judge score is only as trustworthy as its agreement with people.
Label a sample of claims by hand, run ``ragtk calibrate``, and look at kappa
and the disagreements before you trust faithfulness numbers on a new domain.

Label row::

    {"id": "c01", "claim": "...", "contexts": ["..."], "human_supported": true}
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .data import DataError, read_jsonl
from .judges import Judge, Verdict
from .stats import cohen_kappa


@dataclass(frozen=True)
class LabeledClaim:
    id: str
    claim: str
    contexts: list[str]
    human_supported: bool


@dataclass
class Disagreement:
    item: LabeledClaim
    verdict: Verdict


@dataclass
class CalibrationReport:
    judge_name: str
    n: int
    accuracy: float
    kappa: float
    # "Positive" = unsupported, because catching unsupported claims is the job.
    unsupported_precision: float | None
    unsupported_recall: float | None
    confusion: dict[str, int]
    disagreements: list[Disagreement]


def load_labels(path: str | Path) -> list[LabeledClaim]:
    items = []
    for line_no, row in read_jsonl(path):
        where = f"{path}:{line_no}"
        claim, contexts, label = row.get("claim"), row.get("contexts"), row.get("human_supported")
        if not isinstance(claim, str) or not claim.strip():
            raise DataError(f"{where}: 'claim' must be a non-empty string")
        if not isinstance(contexts, list) or not all(isinstance(c, str) for c in contexts):
            raise DataError(f"{where}: 'contexts' must be a list of strings")
        if not isinstance(label, bool):
            raise DataError(f"{where}: 'human_supported' must be true or false")
        items.append(LabeledClaim(str(row.get("id", f"line{line_no}")), claim, contexts, label))
    if not items:
        raise DataError(f"{path}: no labels found")
    return items


def calibrate(items: list[LabeledClaim], judge: Judge) -> CalibrationReport:
    verdicts = [judge.judge_claim(item.claim, item.contexts) for item in items]
    human = [item.human_supported for item in items]
    machine = [v.supported for v in verdicts]
    confusion = {"both_supported": 0, "both_unsupported": 0,
                 "judge_too_lenient": 0, "judge_too_strict": 0}
    disagreements = []
    for item, verdict in zip(items, verdicts):
        if item.human_supported and verdict.supported:
            confusion["both_supported"] += 1
        elif not item.human_supported and not verdict.supported:
            confusion["both_unsupported"] += 1
        else:
            key = "judge_too_lenient" if verdict.supported else "judge_too_strict"
            confusion[key] += 1
            disagreements.append(Disagreement(item, verdict))
    tp = confusion["both_unsupported"]
    flagged = tp + confusion["judge_too_strict"]
    actual = tp + confusion["judge_too_lenient"]
    return CalibrationReport(
        judge_name=getattr(judge, "name", type(judge).__name__),
        n=len(items),
        accuracy=(confusion["both_supported"] + tp) / len(items),
        kappa=cohen_kappa(human, machine),
        unsupported_precision=tp / flagged if flagged else None,
        unsupported_recall=tp / actual if actual else None,
        confusion=confusion,
        disagreements=disagreements,
    )
