"""Tier 1 tests for the R6 input guard (serving-fidelity §9)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from aerocast.api.errors import InputOutOfRangeError
from aerocast.core.features import NormalizedWindow
from aerocast.core.guards import MAX_CLIPPED_SHARE, check_clipping, check_scale
from aerocast.core.training_fill import FEATURES, SLOTS, TrainingFill, load_training_fill
from aerocast.db.models import Observation

WINDOW = 30
END = date(2026, 12, 18)
START = END - timedelta(days=WINDOW - 1)
DAYS = [START + timedelta(days=offset) for offset in range(WINDOW)]
WAZIRPUR = SLOTS.index("wazirpur")


@pytest.fixture(scope="module")
def fill() -> TrainingFill:
    return load_training_fill()


def _rows(fill: TrainingFill) -> list[Observation]:
    """Every station observed at exactly training's seasonal values: the baseline window."""
    return [
        Observation(
            station_id=station,
            obs_date=day,
            **{feature: fill.value(slot, feature, day) for feature in FEATURES},
        )
        for station, slot in enumerate(SLOTS)
        for day in DAYS
    ]


def _check(rows: list[Observation], fill: TrainingFill) -> None:
    check_scale(rows, window_start=START, window_end=END, slots=SLOTS, fill=fill)


def test_guard_passes_baseline_like_window(fill: TrainingFill) -> None:
    _check(_rows(fill), fill)


def test_guard_rejects_co_scaled_1000x_down(fill: TrainingFill) -> None:
    # F1: a µg/m³ label read as mg/m³ the wrong way round shrinks CO a thousandfold.
    rows = _rows(fill)
    for row in rows:
        if row.station_id == WAZIRPUR and row.co is not None:
            row.co = row.co / 1000.0

    with pytest.raises(InputOutOfRangeError) as raised:
        _check(rows, fill)

    assert raised.value.detail is not None
    assert raised.value.detail["station_id"] == WAZIRPUR
    assert raised.value.detail["station"] == "wazirpur"
    assert raised.value.detail["feature"] == "co"
    assert raised.value.detail["ratio"] == pytest.approx(0.001)


def test_guard_rejects_pm25_scaled_1000x_up(fill: TrainingFill) -> None:
    rows = _rows(fill)
    for row in rows:
        if row.station_id == 2 and row.pm25 is not None:
            row.pm25 = row.pm25 * 1000.0

    with pytest.raises(InputOutOfRangeError, match="pm25"):
        _check(rows, fill)


def test_guard_ignores_co_at_stations_that_use_training_fill(fill: TrainingFill) -> None:
    # Nine slots never read their observed CO (serving-fidelity §5), so it cannot spoil a run.
    rows = _rows(fill)
    for row in rows:
        if row.station_id == 0 and row.co is not None:
            row.co = row.co / 1000.0

    _check(rows, fill)


def test_guard_allows_ordinary_seasonal_departure(fill: TrainingFill) -> None:
    rows = _rows(fill)
    for row in rows:
        if row.station_id == 1 and row.pm25 is not None:
            row.pm25 = row.pm25 * 3.0

    _check(rows, fill)


def test_guard_skips_station_feature_with_no_observed_days(fill: TrainingFill) -> None:
    rows = _rows(fill)
    for row in rows:
        if row.station_id == 5:
            row.so2 = None

    _check(rows, fill)


def _normalized(clipped_co: int) -> NormalizedWindow:
    by_feature = dict.fromkeys(FEATURES, 0)
    by_feature["co"] = clipped_co
    return NormalizedWindow(
        array=np.zeros((1, WINDOW, 10, 7), dtype=np.float32),
        clipped=clipped_co,
        clipped_by_feature=by_feature,
    )


def test_guard_rejects_feature_with_over_ten_percent_clipped() -> None:
    # 31 of 300 CO values is 10.3%.
    with pytest.raises(InputOutOfRangeError) as raised:
        check_clipping(_normalized(31))

    assert raised.value.detail is not None
    assert raised.value.detail["feature"] == "co"
    assert raised.value.detail["clipped"] == 31
    assert raised.value.detail["share"] == pytest.approx(31 / 300)


def test_guard_allows_ten_percent_clipped_exactly() -> None:
    assert MAX_CLIPPED_SHARE == 0.10
    check_clipping(_normalized(30))
