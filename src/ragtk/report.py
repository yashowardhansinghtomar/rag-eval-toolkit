"""Markdown, JSON and CSV output for evaluations, comparisons and calibrations."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from .calibrate import CalibrationReport
from .compare import Comparison
from .evaluate import TAG_DESCRIPTIONS, EvalReport


def _fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _signed(value: float) -> str:
    return f"{value:+.3f}"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(" --- " for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


# ---------------------------------------------------------------- evaluation

def eval_to_dict(report: EvalReport) -> dict:
    return {
        "run": report.run_name,
        "judge": report.judge_name,
        "ks": list(report.ks),
        "summary": {name: asdict(s) for name, s in report.summary.items()},
        "tag_counts": report.tag_counts,
        "judge_parse_errors": report.judge_parse_errors,
        "warnings": report.warnings,
        "cases": [
            {
                "id": c.id,
                "question": c.question,
                "metrics": c.metrics,
                "tags": c.tags,
                "first_relevant_rank": c.first_relevant_rank,
                "retrieved": c.retrieved,
                "answer": c.answer,
                "claims": [
                    {"claim": cl.claim, **asdict(cl.verdict)} for cl in c.claims
                ],
            }
            for c in report.cases
        ],
    }


def eval_to_markdown(report: EvalReport) -> str:
    lines = [
        f"# RAG evaluation: {report.run_name}",
        "",
        f"- Questions scored: {len(report.cases)}",
        f"- Judge: `{report.judge_name}`",
        f"- Cut-offs (k): {', '.join(str(k) for k in report.ks)}",
        "- Intervals are 95% bootstrap intervals over questions; wide intervals mean "
        "the eval set is too small to separate close systems.",
    ]
    if report.judge_parse_errors:
        lines.append(f"- Judge replies that could not be parsed: {report.judge_parse_errors}")
    lines += ["", "## Summary", ""]
    rows = [
        [s.name, _fmt(s.mean), f"{_fmt(s.ci_low)} - {_fmt(s.ci_high)}", str(s.n)]
        for s in report.summary.values()
    ]
    lines += _table(["Metric", "Mean", "95% interval", "n"], rows)

    lines += ["", "## Failure tags", ""]
    tag_rows = [
        [f"`{tag}`", str(count), TAG_DESCRIPTIONS.get(tag, "")]
        for tag, count in report.tag_counts.items()
    ]
    lines += _table(["Tag", "Cases", "Meaning"], tag_rows)

    max_k = max(report.ks)
    lines += ["", "## Per question", ""]
    case_rows = []
    for c in report.cases:
        case_rows.append([
            c.id,
            "-" if c.first_relevant_rank is None else str(c.first_relevant_rank),
            _fmt(c.metrics.get(f"ndcg@{max_k}")),
            _fmt(c.metrics.get("faithfulness")),
            _fmt(c.metrics.get("answer_relevance")),
            ", ".join(f"`{t}`" for t in c.tags) or "ok",
        ])
    lines += _table(
        ["Question", "First relevant rank", f"nDCG@{max_k}", "Faithfulness", "Relevance", "Tags"],
        case_rows,
    )

    flagged = [c for c in report.cases if c.tags]
    if flagged:
        lines += ["", "## What went wrong", ""]
        for c in flagged:
            lines.append(f"### {c.id}: {_cell(c.question)}")
            lines.append("")
            lines.append(f"- Tags: {', '.join(c.tags)}")
            lines.append(f"- Retrieved: {', '.join(c.retrieved[:max_k]) or '(nothing)'}")
            if c.answer:
                lines.append(f"- Answer: {_cell(c.answer)}")
            for cl in c.claims:
                if not cl.verdict.supported:
                    lines.append(f"- Unsupported claim: \"{_cell(cl.claim)}\" ({_cell(cl.verdict.reason)})")
            lines.append("")
    if report.warnings:
        lines += ["## Data warnings", ""] + [f"- {w}" for w in report.warnings] + [""]
    return "\n".join(lines).rstrip() + "\n"


def write_eval_csv(report: EvalReport, path: str | Path) -> None:
    names = list(report.summary)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", *names, "tags"])
        for c in report.cases:
            writer.writerow(
                [c.id, *("" if c.metrics.get(n) is None else f"{c.metrics[n]:.4f}" for n in names),
                 ";".join(c.tags)]
            )


# ---------------------------------------------------------------- comparison

def compare_to_dict(comp: Comparison) -> dict:
    return {
        "base": comp.base_name,
        "new": comp.new_name,
        "gate": comp.gate,
        "tolerance": comp.tolerance,
        "passed": comp.passed,
        "failed": comp.failed,
        "deltas": [{**asdict(d), "significant": d.significant} for d in comp.deltas],
        "regressions": [asdict(r) for r in comp.regressions],
        "improvements": [asdict(i) for i in comp.improvements],
    }


def compare_to_markdown(comp: Comparison) -> str:
    lines = [f"# Run comparison: {comp.base_name} -> {comp.new_name}", ""]
    if comp.gate:
        status = "PASSED" if comp.passed else "FAILED"
        lines.append(
            f"**Regression gate {status}** (metrics: {', '.join(comp.gate)}; "
            f"allowed drop: {comp.tolerance:.3f})"
        )
        if comp.failed:
            lines.append(f"Failed on: {', '.join(comp.failed)}")
        lines.append("")
    lines.append(
        "Changes are paired by question. \"Clear change\" means the 95% bootstrap "
        "interval for the change excludes zero."
    )
    lines += ["", "## Metrics", ""]
    rows = [
        [d.name, _fmt(d.base), _fmt(d.new), _signed(d.delta),
         f"{_signed(d.ci_low)} to {_signed(d.ci_high)}",
         f"{d.wins}/{d.losses}/{d.ties}", "yes" if d.significant else "no"]
        for d in comp.deltas
    ]
    lines += _table(["Metric", "Base", "New", "Change", "95% interval", "Better/worse/same", "Clear change"], rows)
    for title, items in (("Questions that got worse", comp.regressions),
                         ("Questions that got better", comp.improvements)):
        if items:
            lines += ["", f"## {title}", ""]
            lines += _table(
                ["Question", "Metric", "Base", "New"],
                [[i.id, i.metric, _fmt(i.base), _fmt(i.new)] for i in items],
            )
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------- calibration

def calibration_to_dict(rep: CalibrationReport) -> dict:
    return {
        "judge": rep.judge_name,
        "n": rep.n,
        "accuracy": rep.accuracy,
        "kappa": rep.kappa,
        "unsupported_precision": rep.unsupported_precision,
        "unsupported_recall": rep.unsupported_recall,
        "confusion": rep.confusion,
        "disagreements": [
            {"id": d.item.id, "claim": d.item.claim, "human_supported": d.item.human_supported,
             "judge_supported": d.verdict.supported, "reason": d.verdict.reason}
            for d in rep.disagreements
        ],
    }


def calibration_to_markdown(rep: CalibrationReport) -> str:
    lines = [
        f"# Judge calibration: {rep.judge_name}",
        "",
        f"- Labelled claims: {rep.n}",
        f"- Agreement with humans: {rep.accuracy:.1%}",
        f"- Cohen's kappa: {rep.kappa:.3f}",
        f"- Of claims the judge flagged as unsupported, share humans agree with: {_fmt(rep.unsupported_precision)}",
        f"- Of claims humans marked unsupported, share the judge caught: {_fmt(rep.unsupported_recall)}",
        "",
        "## Confusion",
        "",
    ]
    c = rep.confusion
    lines += _table(
        ["", "Judge: supported", "Judge: unsupported"],
        [["Human: supported", str(c["both_supported"]), str(c["judge_too_strict"])],
         ["Human: unsupported", str(c["judge_too_lenient"]), str(c["both_unsupported"])]],
    )
    if rep.disagreements:
        lines += ["", "## Disagreements", ""]
        lines += _table(
            ["Id", "Claim", "Human", "Judge", "Judge's reason"],
            [[d.item.id, _cell(d.item.claim),
              "supported" if d.item.human_supported else "unsupported",
              "supported" if d.verdict.supported else "unsupported",
              _cell(d.verdict.reason)] for d in rep.disagreements],
        )
    return "\n".join(lines).rstrip() + "\n"


def write_json(data: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
