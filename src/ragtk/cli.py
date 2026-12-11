"""Command line interface: ``ragtk validate | evaluate | compare | calibrate``."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .calibrate import calibrate, load_labels
from .compare import compare_reports
from .data import DataError, load_dataset, load_run, validate
from .evaluate import DEFAULT_KS, evaluate_run
from .judges import HeuristicJudge, Judge
from .report import (
    calibration_to_dict,
    calibration_to_markdown,
    compare_to_dict,
    compare_to_markdown,
    eval_to_dict,
    eval_to_markdown,
    write_eval_csv,
    write_json,
)


def load_judge(spec: str) -> Judge:
    """``heuristic`` or ``package.module:factory`` returning a judge object."""
    if spec == "heuristic":
        return HeuristicJudge()
    if ":" not in spec:
        raise ValueError("--judge must be 'heuristic' or 'module:attribute'")
    module_name, attr = spec.split(":", 1)
    if "" not in sys.path and str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    target = getattr(importlib.import_module(module_name), attr)
    judge = target() if callable(target) and not hasattr(target, "judge_claim") else target
    for method in ("judge_claim", "judge_relevance"):
        if not callable(getattr(judge, method, None)):
            raise ValueError(f"{spec} did not produce a judge with a '{method}' method")
    return judge


def _emit(markdown: str, data: dict, args: argparse.Namespace) -> None:
    if args.markdown:
        Path(args.markdown).write_text(markdown, encoding="utf-8")
    if args.json:
        write_json(data, args.json)
    if not args.quiet:
        print(markdown, end="")


def _add_output_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--markdown", help="write a Markdown report to this path")
    p.add_argument("--json", help="write a JSON report to this path")
    p.add_argument("--quiet", action="store_true", help="do not print the report")


def _add_eval_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", required=True, help="dataset JSONL with questions and relevance labels")
    p.add_argument("--judge", default="heuristic", help="'heuristic' (default) or 'module:factory'")
    p.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS), help="rank cut-offs")
    p.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=7)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragtk", description="Evaluate RAG retrieval and answers.")
    parser.add_argument("--version", action="version", version=f"ragtk {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check a dataset and run file")
    p.add_argument("--dataset", required=True)
    p.add_argument("--run", required=True)

    p = sub.add_parser("evaluate", help="score one run")
    _add_eval_args(p)
    p.add_argument("--run", required=True, help="run JSONL with retrieved ids, contexts and answers")
    p.add_argument("--csv", help="write per-question metrics as CSV")
    _add_output_args(p)

    p = sub.add_parser("compare", help="compare two runs and optionally gate on regressions")
    _add_eval_args(p)
    p.add_argument("--base", required=True, help="baseline run JSONL")
    p.add_argument("--new", required=True, help="candidate run JSONL")
    p.add_argument("--gate", nargs="*", default=[], help="metrics that must not drop")
    p.add_argument("--tolerance", type=float, default=0.0, help="allowed drop before the gate fails")
    _add_output_args(p)

    p = sub.add_parser("calibrate", help="measure judge agreement with human labels")
    p.add_argument("--labels", required=True)
    p.add_argument("--judge", default="heuristic")
    _add_output_args(p)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            dataset, run = load_dataset(args.dataset), load_run(args.run)
            issues = validate(dataset, run)
            print(f"{len(dataset)} questions, {len(run)} run records")
            for issue in issues:
                print(f"warning: {issue}")
            print("ok" if not issues else f"{len(issues)} warning(s)")
            return 0

        if args.command == "evaluate":
            report = evaluate_run(
                load_dataset(args.dataset), load_run(args.run), load_judge(args.judge),
                ks=args.k, run_name=Path(args.run).stem, bootstrap=args.bootstrap, seed=args.seed,
            )
            if args.csv:
                write_eval_csv(report, args.csv)
            _emit(eval_to_markdown(report), eval_to_dict(report), args)
            return 0

        if args.command == "compare":
            dataset = load_dataset(args.dataset)
            judge = load_judge(args.judge)
            common = dict(ks=args.k, bootstrap=args.bootstrap, seed=args.seed)
            base = evaluate_run(dataset, load_run(args.base), judge, run_name=Path(args.base).stem, **common)
            new = evaluate_run(dataset, load_run(args.new), judge, run_name=Path(args.new).stem, **common)
            comp = compare_reports(base, new, gate=args.gate, tolerance=args.tolerance,
                                   bootstrap=args.bootstrap, seed=args.seed)
            _emit(compare_to_markdown(comp), compare_to_dict(comp), args)
            return 0 if comp.passed else 1

        if args.command == "calibrate":
            rep = calibrate(load_labels(args.labels), load_judge(args.judge))
            _emit(calibration_to_markdown(rep), calibration_to_dict(rep), args)
            return 0
    except (DataError, ValueError, OSError, ImportError, AttributeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
