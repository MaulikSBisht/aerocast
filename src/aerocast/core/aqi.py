"""CPCB AQI bands, and the AQI exactly as the model's training computed it.

Pure functions over plain numbers. Nothing here reads a file, a database or a
model, so the bands can be reasoned about and tested in isolation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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


# --- Training AQI -------------------------------------------------------------
# Copied from the research repo's preprocess.py (l. 71-147), because the model was
# trained on, and forecasts, this index. It is CPCB-style, not the official CPCB
# AQI: continuous sub-indices from daily means, no CO, and one pollutant is
# enough. See docs/specs/serving-fidelity.md §8.


@dataclass(frozen=True)
class Segment:
    """One breakpoint segment: concentrations [c_low, c_high] map to [i_low, i_high]."""

    c_low: float
    c_high: float
    i_low: float
    i_high: float


def _segments(*rows: tuple[float, float, float, float]) -> tuple[Segment, ...]:
    return tuple(Segment(*row) for row in rows)


# Concentrations in µg/m³. Training's CO segments are omitted: CO never counts.
BREAKPOINTS: Mapping[str, tuple[Segment, ...]] = {
    "pm25": _segments(
        (0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200),
        (90, 120, 201, 300), (120, 250, 301, 400), (250, 500, 401, 500),
    ),
    "pm10": _segments(
        (0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200),
        (250, 350, 201, 300), (350, 430, 301, 400), (430, 600, 401, 500),
    ),
    "no2": _segments(
        (0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200),
        (180, 280, 201, 300), (280, 400, 301, 400), (400, 800, 401, 500),
    ),
    "so2": _segments(
        (0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200),
        (380, 800, 201, 300), (800, 1600, 301, 400), (1600, 2100, 401, 500),
    ),
    "o3": _segments(
        (0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200),
        (168, 208, 201, 300), (208, 748, 301, 400), (748, 1000, 401, 500),
    ),
}  # fmt: skip
AQI_POLLUTANTS: tuple[str, ...] = tuple(BREAKPOINTS)
AQI_CAP = 500.0


def sub_index(pollutant: str, value: float) -> float:
    """Return a pollutant's sub-index as training computed it.

    Linear within the first segment whose range contains the value (both ends
    inclusive, so a shared boundary takes the lower segment); 500 above the top
    segment.

    Args:
        pollutant: One of ``AQI_POLLUTANTS``.
        value: Daily mean concentration in µg/m³.

    Raises:
        KeyError: the pollutant has no breakpoints (CO included).
        ValueError: the value is negative or not finite. Bounds remove such
            values before the AQI, so this is a caller error.
    """
    segments = BREAKPOINTS[pollutant]
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{pollutant} concentration must be finite and >= 0, got {value!r}")
    for seg in segments:
        if seg.c_low <= value <= seg.c_high:
            return seg.i_low + (seg.i_high - seg.i_low) * (value - seg.c_low) / (
                seg.c_high - seg.c_low
            )
    return AQI_CAP


def training_aqi(daily: Mapping[str, float | None]) -> float | None:
    """Return the AQI of one station-day as training computed it.

    Args:
        daily: Daily means by pollutant in model units. Missing or ``None``
            pollutants are skipped; CO and any other key is ignored.

    Returns:
        The largest sub-index over pm25, pm10, no2, so2 and o3, capped at 500,
        or ``None`` when none of them has a value.

    Raises:
        ValueError: a present value is negative or not finite.
    """
    indices = [
        sub_index(pollutant, value)
        for pollutant in AQI_POLLUTANTS
        if (value := daily.get(pollutant)) is not None
    ]
    return min(max(indices), AQI_CAP) if indices else None
