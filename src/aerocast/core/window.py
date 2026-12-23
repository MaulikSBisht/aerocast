"""Build the model's raw input window from observed daily rows, as training did.

Observations hold observed values only (PLAN.md 4.4). Here the window is
completed with training's gap fill (``docs/specs/serving-fidelity.md`` §6), CO
follows §5, AQI is recomputed on the filled values (§8), and every filled
station-day is counted (§7) so the forecast job can refuse a sparse window.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from functools import partial
from typing import Literal

import numpy as np
import numpy.typing as npt

from aerocast.core.aqi import training_aqi
from aerocast.core.gapfill import SHORT_GAP, fill_series
from aerocast.core.training_fill import FEATURES, TrainingFill
from aerocast.db.models import Observation

# A short gap is interpolated toward the next real day, so a gap that starts
# before the window needs the days before it (serving-fidelity §6).
LOOKBACK_DAYS = SHORT_GAP
AQI_INPUTS: tuple[str, ...] = ("pm25", "pm10", "no2", "so2", "o3")
# The one slot whose training CO was real (serving-fidelity §5).
OBSERVED_CO_SLOT = "wazirpur"

CoSource = Literal["observed", "training_fill"]


def co_source_for(slot: str) -> CoSource:
    """Return where a slot's CO input comes from (serving-fidelity §5)."""
    return "observed" if slot == OBSERVED_CO_SLOT else "training_fill"


@dataclass(frozen=True)
class BuiltWindow:
    """A complete raw window and what had to be filled to make it."""

    raw: npt.NDArray[np.float32]
    window_start: date
    window_end: date
    imputed_days: dict[int, int]
    last_observed: dict[int, date | None]
    co_source: dict[int, CoSource]


def choose_window_end(
    dates_by_station: Mapping[int, Iterable[date]], *, n_stations: int
) -> date | None:
    """Return the latest date that a majority of stations have a row for.

    This refines D6's "latest ingested day". One station publishing early
    cannot pull the window ahead of everyone else, and one dark station cannot
    hold it back: its gap grows instead, until the gap check refuses the run
    (D14).

    Args:
        dates_by_station: Dates with an observation row, per station id.
        n_stations: Stations the model expects.

    Returns:
        The window end, or ``None`` when no date has a majority.
    """
    needed = n_stations // 2 + 1
    counts = Counter(day for days in dates_by_station.values() for day in set(days))
    candidates = [day for day, count in counts.items() if count >= needed]
    return max(candidates, default=None)


def build_window(
    rows: Sequence[Observation],
    *,
    window_end: date,
    window: int,
    slots: Sequence[str],
    feature_order: Sequence[str],
    fill: TrainingFill,
) -> BuiltWindow:
    """Complete the window ending on ``window_end`` from observed rows.

    Args:
        rows: Observations covering the window and its lookback; others are ignored.
        window_end: Last day of the window.
        window: Days in the window.
        slots: Station slot names in model order; station id is the index.
        feature_order: Feature channel order, from the scaler.
        fill: Training's fill table.

    Returns:
        The raw ``(1, window, stations, features)`` window, imputed days and
        latest observed day per station, and each station's CO source.

    Raises:
        ValueError: ``feature_order`` is not training's, or ``slots`` differ
            from the fill table's.
    """
    if tuple(feature_order) != FEATURES:
        raise ValueError(f"feature order {tuple(feature_order)} is not training's {FEATURES}")
    if tuple(slots) != fill.slots:
        raise ValueError(f"slots {tuple(slots)} differ from the fill table's {fill.slots}")

    window_start = window_end - timedelta(days=window - 1)
    first = window_start - timedelta(days=LOOKBACK_DAYS)
    days = [first + timedelta(days=offset) for offset in range(window + LOOKBACK_DAYS)]
    by_key = {(row.station_id, row.obs_date): row for row in rows}

    raw = np.zeros((1, window, len(slots), len(FEATURES)), dtype=np.float32)
    imputed: dict[int, int] = {}
    last_observed: dict[int, date | None] = {}
    co_source: dict[int, CoSource] = {}

    for station, slot in enumerate(slots):
        station_rows = [by_key.get((station, day)) for day in days]
        filled_any = [False] * window
        series: dict[str, Sequence[float]] = {}

        co_source[station] = co_source_for(slot)
        for feature in (*AQI_INPUTS, "co"):
            if feature == "co" and co_source[station] == "training_fill":
                series[feature] = [fill.value(slot, "co", day) for day in days[LOOKBACK_DAYS:]]
                continue
            observed = [None if row is None else getattr(row, feature) for row in station_rows]
            result = fill_series(observed, days, partial(fill.value, slot, feature))
            series[feature] = result.values[LOOKBACK_DAYS:]
            filled_any = [
                a or b for a, b in zip(filled_any, result.filled[LOOKBACK_DAYS:], strict=True)
            ]

        for day_index in range(window):
            values = {feature: series[feature][day_index] for feature in (*AQI_INPUTS, "co")}
            aqi = training_aqi(values)
            if aqi is None:  # pragma: no cover - every AQI input is filled above
                raise ValueError(f"station {station} has no AQI input on day {day_index}")
            for feature_index, feature in enumerate(FEATURES):
                raw[0, day_index, station, feature_index] = (
                    aqi if feature == "aqi" else values[feature]
                )

        imputed[station] = sum(filled_any)
        last_observed[station] = max(
            (
                day
                for day, row in zip(days, station_rows, strict=True)
                if row is not None and any(getattr(row, p) is not None for p in AQI_INPUTS)
            ),
            default=None,
        )

    return BuiltWindow(
        raw=raw,
        window_start=window_start,
        window_end=window_end,
        imputed_days=imputed,
        last_observed=last_observed,
        co_source=co_source,
    )
