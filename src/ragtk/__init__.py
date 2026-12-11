"""ragtk: a small, dependency-free toolkit for evaluating RAG systems."""

__version__ = "0.1.1"

from .compare import Comparison, compare_reports
from .data import Context, Example, RunRecord, load_dataset, load_run
from .evaluate import EvalReport, evaluate_run
from .judges import HeuristicJudge, LLMJudge, Verdict

__all__ = [
    "__version__",
    "Comparison",
    "Context",
    "EvalReport",
    "Example",
    "HeuristicJudge",
    "LLMJudge",
    "RunRecord",
    "Verdict",
    "compare_reports",
    "evaluate_run",
    "load_dataset",
    "load_run",
]
