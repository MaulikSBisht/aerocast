"""Drift statistics against the training baseline (spec §6, decisions D3 and D4).

Pure functions over arrays already in the model's min-max normalised space, the
domain ``baseline_stats.json`` describes. Reading observations and saving
results is ``data.drift_job``'s concern.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

# Floor for a bin share, so an empty bin adds a large but finite term.
PSI_EPSILON = 1e-4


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
