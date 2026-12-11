import pytest

from ragtk.stats import bootstrap_ci, cohen_kappa, mean, paired_bootstrap, percentile


def test_mean_and_percentile():
    assert mean([1, 2, 3]) == 2
    assert percentile([0, 10], 0.5) == 5
    with pytest.raises(ValueError):
        mean([])


def test_bootstrap_is_deterministic_and_brackets_mean():
    values = [0.0, 0.5, 1.0, 1.0, 0.25, 0.75]
    first = bootstrap_ci(values, n_resamples=500, seed=3)
    assert first == bootstrap_ci(values, n_resamples=500, seed=3)
    assert first[0] <= mean(values) <= first[1]
    assert bootstrap_ci([0.4]) == (0.4, 0.4)
    assert bootstrap_ci([1.0, 1.0, 1.0]) == (1.0, 1.0)


def test_paired_bootstrap():
    avg, low, high = paired_bootstrap([0, 0, 0, 0], [1, 1, 1, 0], n_resamples=300)
    assert avg == 0.75
    assert 0 <= low <= avg <= high <= 1
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 2])


def test_cohen_kappa():
    assert cohen_kappa([True, True, False, False], [True, False, False, False]) == pytest.approx(0.5)
    assert cohen_kappa([True, False], [True, False]) == 1.0
    assert cohen_kappa([True, True], [True, True]) == 1.0
    assert cohen_kappa([True, False], [False, True]) == pytest.approx(-1.0)
