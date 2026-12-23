"""Drift statistics against the training baseline (spec §6, decisions D3 and D4).

Pure statistics over arrays already in the model's min-max normalised space,
the domain ``baseline_stats.json`` describes: PSI, and one-sample KS against
the histogram's CDF with its p-value. The breach decision is in
``monitor.drift_decision``; reading observations and saving results is
``data.drift_job``'s concern.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

# Floor for a bin share, so an empty bin adds a large but finite term.
PSI_EPSILON = 1e-4

# Terms summed in either Kolmogorov series; both converge long before this.
_KOLMOGOROV_TERMS = 100

# Below this lambda the alternating series converges badly; the theta-function
# form is used instead (the two agree to about 1e-9 here).
_KOLMOGOROV_SWITCH = 1.18

Cdf = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]


def _check_histogram(
    bin_edges: Sequence[float], frequencies: Sequence[float]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the histogram as arrays, or raise if it cannot be one."""
    edges = np.asarray(bin_edges, dtype=np.float64)
    shares = np.asarray(frequencies, dtype=np.float64)
    if edges.ndim != 1 or shares.ndim != 1 or edges.size != shares.size + 1:
        raise ValueError(f"{edges.size} bin edges cannot bound {shares.size} frequencies")
    if not bool(np.all(np.diff(edges) > 0)):
        raise ValueError("bin edges must be strictly increasing")
    if not bool(np.all(shares >= 0)):
        raise ValueError("frequencies must not be negative")
    return edges, shares


def psi(
    values: npt.ArrayLike,
    *,
    bin_edges: Sequence[float],
    frequencies: Sequence[float],
    epsilon: float = PSI_EPSILON,
) -> float:
    """Population stability index of a sample against a baseline histogram.

    ``sum((a - e) * ln(a / e))`` over the bins, where ``a`` is the sample's
    share of a bin and ``e`` the baseline's. Values outside the edges are
    clipped into the first or last bin, as the baseline was built on clipped
    inputs; the last bin includes its upper edge. Both shares are floored at
    ``epsilon``, so an empty bin is large but never infinite.

    Args:
        values: The sample, in the baseline's domain.
        bin_edges: The baseline's ``n + 1`` increasing edges.
        frequencies: The baseline's ``n`` bin shares.
        epsilon: Floor for a share.

    Returns:
        The PSI, ``>= 0``.

    Raises:
        ValueError: the sample is empty, or the edges and frequencies do not
            describe a histogram.
    """
    edges, expected = _check_histogram(bin_edges, frequencies)
    sample = np.asarray(values, dtype=np.float64).ravel()
    if sample.size == 0:
        raise ValueError("PSI needs at least one value")
    counts, _ = np.histogram(np.clip(sample, edges[0], edges[-1]), bins=edges)
    actual = np.maximum(counts / sample.size, epsilon)
    expected = np.maximum(expected, epsilon)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def histogram_cdf(bin_edges: Sequence[float], frequencies: Sequence[float]) -> Cdf:
    """Rebuild a continuous CDF from a histogram (decision D4).

    Piecewise linear: mass is spread evenly inside each bin, the CDF is 0 at
    or below the first edge and 1 at or above the last. Shares are normalised,
    so rounding in the artifact cannot leave the CDF short of 1.

    Args:
        bin_edges: ``n + 1`` increasing edges.
        frequencies: ``n`` bin shares.

    Returns:
        A function mapping values to cumulative probability.

    Raises:
        ValueError: the edges and frequencies do not describe a histogram, or
            the shares sum to zero.
    """
    edges, shares = _check_histogram(bin_edges, frequencies)
    total = float(shares.sum())
    if total <= 0:
        raise ValueError("frequencies must not all be zero")
    cumulative = np.concatenate([[0.0], np.cumsum(shares) / total])

    def cdf(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.asarray(np.interp(values, edges, cumulative), dtype=np.float64)

    return cdf


def ks_statistic(
    values: npt.ArrayLike, *, bin_edges: Sequence[float], frequencies: Sequence[float]
) -> float:
    """One-sample Kolmogorov-Smirnov D of a sample against the histogram's CDF.

    ``D = max(D+, D-)`` with ``D+ = max(i/n - F(x_i))`` and
    ``D- = max(F(x_i) - (i-1)/n)`` over the sorted sample.

    Args:
        values: The sample, in the baseline's domain.
        bin_edges: The baseline's edges.
        frequencies: The baseline's bin shares.

    Returns:
        ``D`` in ``[0, 1]``.

    Raises:
        ValueError: the sample is empty, or the histogram is malformed.
    """
    sample = np.sort(np.asarray(values, dtype=np.float64).ravel())
    if sample.size == 0:
        raise ValueError("KS needs at least one value")
    expected = histogram_cdf(bin_edges, frequencies)(sample)
    n = sample.size
    ranks = np.arange(1, n + 1, dtype=np.float64)
    d_plus = float(np.max(ranks / n - expected))
    d_minus = float(np.max(expected - (ranks - 1) / n))
    return max(d_plus, d_minus)


def kolmogorov_pvalue(d: float, n: int) -> float:
    """Asymptotic p-value of a one-sample KS statistic: ``Q(sqrt(n) * d)``.

    ``Q(l) = 2 * sum((-1)**(k-1) * exp(-2 k^2 l^2))`` for ``l >= 1.18``, and
    the equivalent ``1 - sqrt(2 pi) / l * sum(exp(-(2k-1)^2 pi^2 / (8 l^2)))``
    below it, where the first converges badly. Written in numpy, without scipy.

    Args:
        d: The KS statistic.
        n: The sample size.

    Returns:
        The probability of a ``D`` at least this large under the baseline,
        clamped to ``[0, 1]``.
    """
    lam = math.sqrt(n) * d
    if lam <= 0:
        return 1.0
    k = np.arange(1, _KOLMOGOROV_TERMS + 1, dtype=np.float64)
    if lam < _KOLMOGOROV_SWITCH:
        terms = np.exp(-((2 * k - 1) ** 2) * math.pi**2 / (8 * lam**2))
        q = 1.0 - math.sqrt(2 * math.pi) / lam * float(terms.sum())
    else:
        signs = np.where(k % 2 == 1, 1.0, -1.0)
        q = 2.0 * float(np.sum(signs * np.exp(-2 * k**2 * lam**2)))
    return min(1.0, max(0.0, q))
