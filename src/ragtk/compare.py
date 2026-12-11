"""Paired comparison of two runs, with an optional regression gate for CI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .evaluate import EvalReport
from .stats import mean, paired_bootstrap


@dataclass
class MetricDelta:
    name: str
    base: float
    new: float
    delta: float
    ci_low: float
    ci_high: float
    wins: int
    losses: int
    ties: int
    n: int

    @property
    def significant(self) -> bool:
        """True when the bootstrap interval for the change excludes zero."""
        return self.ci_low > 0 or self.ci_high < 0


@dataclass
class CaseChange:
    id: str
    metric: str
    base: float
    new: float


@dataclass
class Comparison:
    base_name: str
    new_name: str
    deltas: list[MetricDelta]
    regressions: list[CaseChange]
    improvements: list[CaseChange]
    gate: list[str]
    tolerance: float
    failed: list[str]

    @property
    def passed(self) -> bool:
        return not self.failed

    def delta(self, name: str) -> MetricDelta:
        for d in self.deltas:
            if d.name == name:
                return d
        raise KeyError(name)


def compare_reports(
    base: EvalReport,
    new: EvalReport,
    gate: Sequence[str] = (),
    tolerance: float = 0.0,
    bootstrap: int = 1000,
    seed: int = 7,
) -> Comparison:
    """Compare ``new`` against ``base`` on the questions both runs answered.

    A gated metric fails when its mean drops by more than ``tolerance``.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    base_cases = {c.id: c for c in base.cases}
    new_cases = {c.id: c for c in new.cases}
    shared = [cid for cid in base_cases if cid in new_cases]
    names = [n for n in base.summary if n in new.summary]
    unknown = [g for g in gate if g not in names]
    if unknown:
        raise ValueError(f"gate metric(s) not available in both runs: {', '.join(unknown)}")

    deltas, regressions, improvements = [], [], []
    watched = set(gate) if gate else set(names)
    for name in names:
        pairs = [
            (base_cases[cid].metrics[name], new_cases[cid].metrics[name], cid)
            for cid in shared
            if base_cases[cid].metrics.get(name) is not None
            and new_cases[cid].metrics.get(name) is not None
        ]
        if not pairs:
            continue
        b = [p[0] for p in pairs]
        n = [p[1] for p in pairs]
        avg, low, high = paired_bootstrap(b, n, n_resamples=bootstrap, seed=seed)
        wins = sum(1 for x, y, _ in pairs if y > x + 1e-12)
        losses = sum(1 for x, y, _ in pairs if y < x - 1e-12)
        deltas.append(
            MetricDelta(name, mean(b), mean(n), avg, low, high, wins, losses,
                        len(pairs) - wins - losses, len(pairs))
        )
        if name in watched:
            for x, y, cid in pairs:
                if y < x - tolerance - 1e-12:
                    regressions.append(CaseChange(cid, name, x, y))
                elif y > x + tolerance + 1e-12:
                    improvements.append(CaseChange(cid, name, x, y))

    failed = [
        d.name for d in deltas if d.name in gate and d.delta < -tolerance - 1e-12
    ]
    return Comparison(base.run_name, new.run_name, deltas, regressions, improvements,
                      list(gate), tolerance, failed)
