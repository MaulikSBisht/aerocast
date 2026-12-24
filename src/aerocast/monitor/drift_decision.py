"""The drift breach decision: D3 plus the F7 short window (PLAN.md 6.3).

A feature breaches when the population-sigma z of its 30-day or 7-day mean
exceeds the artifact's threshold, or when PSI exceeds its threshold over a
window with enough volume. KS is recorded for information only. Every verdict
carries a reason naming each check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from aerocast.core.baseline import FeatureBaseline
from aerocast.monitor.drift import kolmogorov_pvalue, ks_statistic, psi

# D3: the z-check window, as the artifact's single-window threshold was measured.
Z_WINDOW_DAYS = 30
# F7: a short window, so a fresh unit error is not averaged away over 30 days.
Z_SHORT_WINDOW_DAYS = 7
# PSI needs volume. The artifact: "One 30-day window ... scores PSI ~4 ... even
# when nothing is wrong ... Aggregated over the whole held-out test split PSI
# is 0.11-0.15." The baseline spans every season, so PSI reads a full year:
# on 92 days of real data (2026-09-18 to 12-18) a 90-day window breached for
# pm25, o3 and aqi on season alone, with every z under 0.65 (user decision
# 2026-12-24). PSI counts only with at least 90% of the year's station-days.
PSI_WINDOW_DAYS = 365
PSI_MIN_OBSERVED_SHARE = 0.9


@dataclass(frozen=True)
class FeatureDrift:
    """One feature's drift statistics and verdict, with the reason for it."""

    feature: str
    z_30d: float | None
    z_7d: float | None
    psi: float | None
    psi_counted: bool
    n_observations: int
    psi_observations: int
    ks_stat: float | None
    ks_pvalue: float | None
    breached: bool
    reason: str


def psi_min_observations(n_stations: int) -> int:
    """Observed station-days the PSI window needs before PSI counts.

    Args:
        n_stations: Stations feeding the window.

    Returns:
        ``ceil(0.9 * 365 * n_stations)``: 3285 for ten stations.
    """
    return math.ceil(PSI_MIN_OBSERVED_SHARE * PSI_WINDOW_DAYS * n_stations)


def z_score(values: npt.ArrayLike, *, mean: float, std: float) -> float:
    """Population-sigma z of a window mean: ``|mean(values) - mean| / std``.

    Deliberately not the standard error of the mean: the artifact notes that a
    30-day window is autocorrelated and seasonal, so the standard error would
    make every window look drifted.

    Args:
        values: The window, in the baseline's domain.
        mean: The baseline mean.
        std: The baseline's population standard deviation.

    Returns:
        The z-score, ``>= 0``.

    Raises:
        ValueError: the window is empty.
    """
    sample = np.asarray(values, dtype=np.float64).ravel()
    if sample.size == 0:
        raise ValueError("z needs at least one value")
    return abs(float(sample.mean()) - mean) / std


def evaluate_feature(
    baseline: FeatureBaseline,
    *,
    recent_30d: npt.ArrayLike,
    recent_7d: npt.ArrayLike,
    psi_window: npt.ArrayLike,
    z_max: float,
    psi_max: float,
    psi_min_observations: int,
) -> FeatureDrift:
    """Apply decision D3 with the F7 short window to one feature.

    Breached when ``z_30d > z_max``, or ``z_7d > z_max``, or PSI exceeds
    ``psi_max`` over a window with at least ``psi_min_observations`` values.
    KS is computed on the 30-day window and recorded, but never decides.

    Args:
        baseline: The feature's training distribution.
        recent_30d: Observed values of the last 30 days, normalised.
        recent_7d: Observed values of the last 7 days, normalised.
        psi_window: Observed values of the PSI window, normalised.
        z_max: The artifact's single-window z threshold.
        psi_max: The artifact's aggregate PSI threshold.
        psi_min_observations: Values the PSI window needs for PSI to count.

    Returns:
        The statistics, the verdict and a reason naming every check.
    """
    window = np.asarray(recent_30d, dtype=np.float64).ravel()
    short = np.asarray(recent_7d, dtype=np.float64).ravel()
    season = np.asarray(psi_window, dtype=np.float64).ravel()
    if window.size == 0:
        return FeatureDrift(
            feature=baseline.feature,
            z_30d=None,
            z_7d=None,
            psi=None,
            psi_counted=False,
            n_observations=0,
            psi_observations=int(season.size),
            ks_stat=None,
            ks_pvalue=None,
            breached=False,
            reason="no observations in the 30-day window",
        )

    edges, shares = baseline.bin_edges, baseline.frequencies
    z_30d = z_score(window, mean=baseline.mean, std=baseline.std)
    z_7d = z_score(short, mean=baseline.mean, std=baseline.std) if short.size else None
    psi_value = psi(season if season.size else window, bin_edges=edges, frequencies=shares)
    psi_counted = season.size >= psi_min_observations
    ks_stat = ks_statistic(window, bin_edges=edges, frequencies=shares)

    checks = [
        (z_30d > z_max, f"z_30d {z_30d:.2f} {'>' if z_30d > z_max else '<='} {z_max:g}"),
    ]
    if z_7d is None:
        checks.append((False, "z_7d not computed (no observations in the last 7 days)"))
    else:
        checks.append((z_7d > z_max, f"z_7d {z_7d:.2f} {'>' if z_7d > z_max else '<='} {z_max:g}"))
    if psi_counted:
        over = psi_value > psi_max
        checks.append(
            (
                over,
                f"psi {psi_value:.3f} {'>' if over else '<='} {psi_max:g} over {season.size} "
                "observations",
            )
        )
    else:
        checks.append(
            (
                False,
                f"psi {psi_value:.3f} not counted ({season.size} of "
                f"{psi_min_observations} observations needed)",
            )
        )
    breached = any(fired for fired, _ in checks)
    reason = ("breach: " if breached else "no breach: ") + "; ".join(text for _, text in checks)

    return FeatureDrift(
        feature=baseline.feature,
        z_30d=z_30d,
        z_7d=z_7d,
        psi=psi_value,
        psi_counted=psi_counted,
        n_observations=int(window.size),
        psi_observations=int(season.size),
        ks_stat=ks_stat,
        ks_pvalue=kolmogorov_pvalue(ks_stat, int(window.size)),
        breached=breached,
        reason=reason,
    )
