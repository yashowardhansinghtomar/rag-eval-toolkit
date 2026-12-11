"""Statistics that keep small eval sets honest: bootstrap intervals and kappa."""

from __future__ import annotations

import random
from typing import Sequence


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of an empty sequence")
    return sum(values) / len(values)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted sequence, q in [0, 1]."""
    if not sorted_values:
        raise ValueError("percentile of an empty sequence")
    pos = (len(sorted_values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 7,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean. Deterministic for a given seed."""
    if not values:
        raise ValueError("bootstrap of an empty sequence")
    if len(values) == 1 or n_resamples <= 0:
        m = mean(values)
        return (m, m)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    return (percentile(means, alpha / 2), percentile(means, 1 - alpha / 2))


def paired_bootstrap(
    base: Sequence[float],
    new: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 7,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Mean of ``new - base`` with a bootstrap interval over paired questions."""
    if len(base) != len(new):
        raise ValueError("paired samples must have the same length")
    diffs = [n - b for b, n in zip(base, new)]
    low, high = bootstrap_ci(diffs, n_resamples, seed, alpha)
    return (mean(diffs), low, high)


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa for two binary raters. Returns 1.0 when both are constant and equal."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two non-empty label lists of the same length")
    n = len(a)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = sum(1 for x in a if x) / n
    pb = sum(1 for y in b if y) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)
