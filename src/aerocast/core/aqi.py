"""CPCB AQI band mapping.

Pure functions over plain numbers. Nothing here reads a file, a database or a
model, so the bands can be reasoned about and tested in isolation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AqiBand:
    """One CPCB band and the inclusive upper bound of its range."""

    label: str
    upper: float


# CPCB's National Air Quality Index, in ascending order. The final band is
# open-ended: the published scale stops at 500, but a forecast can exceed it.
AQI_BANDS: tuple[AqiBand, ...] = (
    AqiBand(label="Good", upper=50.0),
    AqiBand(label="Satisfactory", upper=100.0),
    AqiBand(label="Moderate", upper=200.0),
    AqiBand(label="Poor", upper=300.0),
    AqiBand(label="Very Poor", upper=400.0),
    AqiBand(label="Severe", upper=math.inf),
)


def band_for(value: float) -> AqiBand:
    """Return the CPCB band an AQI value falls into.

    Args:
        value: An AQI value. Boundaries are inclusive of the lower band, so
            50 is Good and 50.5 is Satisfactory.

    Returns:
        The matching band.

    Raises:
        ValueError: if the value is not finite, or is negative.
    """
    if not math.isfinite(value):
        raise ValueError(f"AQI must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"AQI cannot be negative, got {value!r}")

    for band in AQI_BANDS:
        if value <= band.upper:
            return band

    # Unreachable: the final band's upper bound is infinity.
    raise AssertionError(f"no band matched {value!r}")


def bands_for(values: Sequence[float]) -> list[str]:
    """Map a sequence of AQI values to their band labels.

    Args:
        values: AQI values.

    Returns:
        The band label for each value, in the same order.

    Raises:
        ValueError: if any value is not finite, or is negative.
    """
    return [band_for(value).label for value in values]
