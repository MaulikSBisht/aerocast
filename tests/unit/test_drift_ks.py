"""One-sample KS against the baseline histogram's CDF, and its p-value (PLAN.md 6.2, D4)."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from aerocast.monitor.drift import histogram_cdf, kolmogorov_pvalue, ks_statistic

EDGES = [0.0, 1.0, 2.0]
FREQUENCIES = [0.8, 0.2]


def test_histogram_cdf_is_monotone_zero_to_one() -> None:
    cdf = histogram_cdf(EDGES, FREQUENCIES)
    grid = np.linspace(-1.0, 3.0, 401)

    values = cdf(grid)

    assert values[0] == 0.0 and values[-1] == 1.0
    assert bool(np.all(np.diff(values) >= 0))
    # Linear inside a bin: half of the first bin holds half of its 0.8.
    assert cdf(np.array([0.5, 1.0, 1.5])) == pytest.approx([0.4, 0.8, 0.9])


def test_histogram_cdf_normalises_shares_that_do_not_sum_to_one() -> None:
    cdf = histogram_cdf(EDGES, [4.0, 1.0])

    assert cdf(np.array([1.0, 2.0])) == pytest.approx([0.8, 1.0])


def test_histogram_cdf_rejects_all_zero_frequencies() -> None:
    with pytest.raises(ValueError):
        histogram_cdf(EDGES, [0.0, 0.0])


def test_ks_stat_matches_hand_computed_small_sample() -> None:
    """Uniform on [0, 1], so F(x) = x. Sample 0.1, 0.4, 0.7 (n = 3).

    D+ = max(1/3 - 0.1, 2/3 - 0.4, 1 - 0.7) = max(0.2333, 0.2667, 0.3) = 0.3
    D- = max(0.1 - 0, 0.4 - 1/3, 0.7 - 2/3) = max(0.1, 0.0667, 0.0333) = 0.1
    D  = 0.3
    """
    value = ks_statistic([0.1, 0.4, 0.7], bin_edges=[0.0, 1.0], frequencies=[1.0])

    assert value == pytest.approx(0.3)


def test_ks_stat_uses_the_piecewise_linear_cdf() -> None:
    """One value at 1.5: F = 0.8 + 0.2 * 0.5 = 0.9, so D- = 0.9 - 0 = 0.9."""
    assert ks_statistic([1.5], bin_edges=EDGES, frequencies=FREQUENCIES) == pytest.approx(0.9)


def test_ks_stat_rejects_empty_values() -> None:
    with pytest.raises(ValueError):
        ks_statistic([], bin_edges=EDGES, frequencies=FREQUENCIES)


def test_kolmogorov_pvalue_at_1_36_is_about_0_05() -> None:
    """The classic 5% critical value of sqrt(n) * D is 1.36."""
    assert kolmogorov_pvalue(1.36 / 10.0, 100) == pytest.approx(0.05, abs=0.002)


def test_kolmogorov_pvalue_at_1_63_is_about_0_01() -> None:
    """The classic 1% critical value of sqrt(n) * D is 1.63."""
    assert kolmogorov_pvalue(1.63 / 10.0, 100) == pytest.approx(0.01, abs=0.001)


def test_kolmogorov_pvalue_bounds_zero_and_one() -> None:
    lambdas = np.linspace(0.0, 4.0, 81)
    values = [kolmogorov_pvalue(lam / 10.0, 100) for lam in lambdas]

    assert values[0] == 1.0
    assert values[-1] == pytest.approx(0.0, abs=1e-12)
    assert all(0.0 <= v <= 1.0 for v in values)
    assert all(later <= earlier + 1e-12 for earlier, later in pairwise(values))


def test_kolmogorov_pvalue_is_continuous_across_series_switch() -> None:
    """The two series meet at lambda = 1.18 without a jump.

    Q's slope there is about -0.58, so 2e-7 apart they differ by about 1.2e-7.
    """
    below = kolmogorov_pvalue((1.18 - 1e-7) / 10.0, 100)
    above = kolmogorov_pvalue((1.18 + 1e-7) / 10.0, 100)

    assert above == pytest.approx(below, abs=1e-6)
