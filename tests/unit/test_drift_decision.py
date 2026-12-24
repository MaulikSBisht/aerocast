"""The D3 breach decision with the F7 7-day check (PLAN.md 6.3)."""

from __future__ import annotations

import numpy as np
import pytest

from aerocast.core.baseline import FeatureBaseline
from aerocast.monitor.drift_decision import evaluate_feature, psi_min_observations, z_score

# Two equal bins on [0, 1]: mean 0.5, population std sqrt(1/12) ~ 0.2887.
HALVES = FeatureBaseline(
    feature="pm25", mean=0.5, std=0.2887, bin_edges=(0.0, 0.5, 1.0), frequencies=(0.5, 0.5)
)
# A narrow baseline for z checks: mean 0.2, std 0.1.
NARROW = FeatureBaseline(
    feature="co",
    mean=0.2,
    std=0.1,
    bin_edges=(0.0, 0.25, 0.5, 0.75, 1.0),
    frequencies=(0.7, 0.2, 0.07, 0.03),
)
Z_MAX, PSI_MAX, PSI_MIN = 3.0, 0.25, 810


def _evaluate(
    baseline: FeatureBaseline,
    recent_30d: np.ndarray,
    recent_7d: np.ndarray | None = None,
    psi_window: np.ndarray | None = None,
) -> object:
    return evaluate_feature(
        baseline,
        recent_30d=recent_30d,
        recent_7d=recent_30d[-70:] if recent_7d is None else recent_7d,
        psi_window=recent_30d if psi_window is None else psi_window,
        z_max=Z_MAX,
        psi_max=PSI_MAX,
        psi_min_observations=PSI_MIN,
    )


def test_z_uses_population_std_not_standard_error() -> None:
    """Mean 0.3 against 0.2 with sigma 0.1 is z = 1; the standard error of
    100 values would be 0.01 and give z = 10."""
    assert z_score(np.full(100, 0.3), mean=0.2, std=0.1) == pytest.approx(1.0)


def test_z_score_rejects_empty_window() -> None:
    with pytest.raises(ValueError):
        z_score(np.array([]), mean=0.2, std=0.1)


def test_breach_when_z_above_three() -> None:
    result = _evaluate(NARROW, np.full(300, 0.51))

    assert result.breached is True
    assert result.z_30d == pytest.approx(3.1)
    assert "z_30d 3.10 > 3" in result.reason
    assert result.reason.startswith("breach")


def test_no_breach_when_z_at_or_below_three() -> None:
    result = _evaluate(NARROW, np.full(300, 0.25))

    assert result.breached is False
    assert result.reason.startswith("no breach")


def test_drift_short_window_catches_scale_shift() -> None:
    """23 normal days at 0.2 then 7 at 0.55: z_30d = (0.2817 - 0.2) / 0.1 = 0.82,
    but z_7d = (0.55 - 0.2) / 0.1 = 3.5 (F7: a fresh unit error)."""
    normal, shifted = np.full(230, 0.2), np.full(70, 0.55)
    result = _evaluate(NARROW, np.concatenate([normal, shifted]), recent_7d=shifted)

    assert result.z_30d == pytest.approx(0.8167, abs=1e-3)
    assert result.z_7d == pytest.approx(3.5)
    assert result.breached is True
    assert "z_7d 3.50 > 3" in result.reason


def test_psi_cannot_breach_below_volume_threshold() -> None:
    """Every value on 0.5 lands in the upper bin: PSI is large but mean is 0.5, z = 0."""
    sample = np.full(500, 0.5)

    result = _evaluate(HALVES, sample)

    assert result.psi is not None and result.psi > PSI_MAX
    assert result.psi_counted is False
    assert result.breached is False
    assert "not counted (500 of 810" in result.reason


def test_psi_breach_above_quarter_with_volume() -> None:
    sample = np.full(900, 0.5)

    result = _evaluate(HALVES, sample)

    assert result.psi_counted is True
    assert result.breached is True
    assert f"> {PSI_MAX:g} over 900 observations" in result.reason


def test_ks_never_drives_breach() -> None:
    result = _evaluate(HALVES, np.full(500, 0.5))

    assert result.ks_pvalue is not None and result.ks_pvalue < 0.01
    assert result.breached is False


def test_reason_names_each_check() -> None:
    result = _evaluate(NARROW, np.full(300, 0.2))

    assert result.reason.startswith("no breach: ")
    for part in ("z_30d 0.00 <= 3", "z_7d 0.00 <= 3", "psi "):
        assert part in result.reason


def test_feature_without_observations_has_null_stats() -> None:
    result = _evaluate(NARROW, np.array([]), recent_7d=np.array([]), psi_window=np.array([]))

    assert (result.z_30d, result.z_7d, result.psi, result.ks_stat, result.ks_pvalue) == (
        None,
        None,
        None,
        None,
        None,
    )
    assert result.breached is False
    assert result.n_observations == 0
    assert result.reason == "no observations in the 30-day window"


def test_empty_7_day_window_leaves_z_7d_null() -> None:
    result = _evaluate(NARROW, np.full(300, 0.2), recent_7d=np.array([]))

    assert result.z_7d is None
    assert "z_7d not computed (no observations in the last 7 days)" in result.reason


def test_psi_min_observations_is_ninety_percent_of_a_year() -> None:
    """User decision 2026-12-24: PSI reads a full seasonal cycle."""
    assert psi_min_observations(n_stations=10) == 3285
