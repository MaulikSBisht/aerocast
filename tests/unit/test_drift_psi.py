"""Population stability index against a baseline histogram (PLAN.md 6.1).

PSI = sum over bins of (a - e) * ln(a / e), where ``a`` is the share of the
sample in a bin and ``e`` the baseline's share.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from aerocast.monitor.drift import PSI_EPSILON, psi

EDGES = [0.0, 1.0, 2.0, 3.0]
FREQUENCIES = [0.5, 0.3, 0.2]


def _sample(counts: list[int]) -> np.ndarray:
    """``counts[i]`` values at the middle of bin ``i``."""
    return np.concatenate([np.full(n, i + 0.5) for i, n in enumerate(counts)])


def test_psi_identical_distribution_is_zero() -> None:
    """5/3/2 of 10 values is exactly 0.5/0.3/0.2, so every term is 0."""
    assert psi(_sample([5, 3, 2]), bin_edges=EDGES, frequencies=FREQUENCIES) == 0.0


def test_psi_matches_hand_computed_three_bin_example() -> None:
    """2/3/5 of 10 values gives a = 0.2, 0.3, 0.5 against e = 0.5, 0.3, 0.2.

    (0.2 - 0.5) ln(0.2/0.5) = -0.3 * -0.916291 = 0.274887
    (0.3 - 0.3) ln(1)       = 0
    (0.5 - 0.2) ln(0.5/0.2) =  0.3 *  0.916291 = 0.274887
    PSI = 0.549775
    """
    value = psi(_sample([2, 3, 5]), bin_edges=EDGES, frequencies=FREQUENCIES)

    assert value == pytest.approx(0.549775, abs=1e-6)


def test_psi_clips_out_of_range_values_into_edge_bins() -> None:
    """-5 joins the first bin and 9 the last, so this is the identical case."""
    values = np.array([-5.0, 0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 2.5, 9.0])

    assert psi(values, bin_edges=EDGES, frequencies=FREQUENCIES) == 0.0


def test_psi_counts_a_value_on_the_last_edge_in_the_last_bin() -> None:
    values = np.array([0.5] * 5 + [1.5] * 3 + [2.5, 3.0])

    assert psi(values, bin_edges=EDGES, frequencies=FREQUENCIES) == 0.0


def test_psi_empty_bin_uses_epsilon_not_inf() -> None:
    """All 10 values in bin 0: a = 1, 0, 0, with the zeros floored at epsilon.

    (1 - 0.5) ln(1/0.5) + (eps - 0.3) ln(eps/0.3) + (eps - 0.2) ln(eps/0.2)
    """
    value = psi(_sample([10, 0, 0]), bin_edges=EDGES, frequencies=FREQUENCIES)

    eps = PSI_EPSILON
    expected = (
        0.5 * math.log(2.0) + (eps - 0.3) * math.log(eps / 0.3) + (eps - 0.2) * math.log(eps / 0.2)
    )
    assert math.isfinite(value)
    assert value == pytest.approx(expected)


@pytest.mark.parametrize(
    ("edges", "frequencies"),
    [
        ([0.0, 1.0, 2.0], [0.5, 0.3, 0.2]),
        ([0.0, 2.0, 1.0, 3.0], [0.5, 0.3, 0.2]),
        ([0.0, 1.0, 2.0, 3.0], [0.5, 0.3, -0.2]),
    ],
    ids=["count_mismatch", "edges_not_increasing", "negative_frequency"],
)
def test_psi_rejects_mismatched_edges_and_frequencies(
    edges: list[float], frequencies: list[float]
) -> None:
    with pytest.raises(ValueError):
        psi(_sample([5, 3, 2]), bin_edges=edges, frequencies=frequencies)


def test_psi_rejects_empty_values() -> None:
    with pytest.raises(ValueError):
        psi(np.array([]), bin_edges=EDGES, frequencies=FREQUENCIES)
