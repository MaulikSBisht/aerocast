"""Tier 1 tests for building the model window from observed rows (serving-fidelity §5-§8)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from aerocast.core.aqi import training_aqi
from aerocast.core.training_fill import FEATURES, SLOTS, TrainingFill, load_training_fill
from aerocast.core.window import LOOKBACK_DAYS, BuiltWindow, build_window, choose_window_end
from aerocast.data.repositories import MEASUREMENT_FIELDS
from aerocast.db.models import Observation

WINDOW = 30
END = date(2026, 12, 18)
START = END - timedelta(days=WINDOW - 1)
FIRST = START - timedelta(days=LOOKBACK_DAYS)
DAYS = [FIRST + timedelta(days=offset) for offset in range(WINDOW + LOOKBACK_DAYS)]
FEATURE = {name: index for index, name in enumerate(FEATURES)}
WAZIRPUR = SLOTS.index("wazirpur")
DUMMY_SCALER = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model" / "scaler.json"


@pytest.fixture(scope="module")
def fill() -> TrainingFill:
    return load_training_fill()


def _rows(**overrides: float) -> dict[tuple[int, date], Observation]:
    """Full coverage for every station and day: PM2.5 rises 1 per day, the rest constant."""
    values = {"pm10": 200.0, "no2": 40.0, "so2": 10.0, "o3": 30.0, "co": 1.5, **overrides}
    return {
        (station, day): Observation(
            station_id=station,
            obs_date=day,
            pm25=100.0 + offset,
            aqi=999.0,
            **values,
        )
        for station in range(len(SLOTS))
        for offset, day in enumerate(DAYS)
    }


def _build(rows: dict[tuple[int, date], Observation], fill: TrainingFill) -> BuiltWindow:
    return build_window(
        list(rows.values()),
        window_end=END,
        window=WINDOW,
        slots=SLOTS,
        feature_order=FEATURES,
        fill=fill,
    )


def _day(day: date) -> int:
    return (day - START).days


def test_choose_window_end_uses_latest_majority_date() -> None:
    dates = {station: {END - timedelta(days=1)} for station in range(10)}
    for station in range(6):
        dates[station].add(END)

    assert choose_window_end(dates, n_stations=10) == END


def test_choose_window_end_ignores_single_early_station() -> None:
    dates = {station: {END} for station in range(10)}
    dates[0].add(END + timedelta(days=1))

    assert choose_window_end(dates, n_stations=10) == END


def test_choose_window_end_dark_station_does_not_hold_window_back() -> None:
    dates = {station: {END} for station in range(10)}
    dates[3] = {END - timedelta(days=5)}

    assert choose_window_end(dates, n_stations=10) == END


def test_choose_window_end_without_majority_returns_none() -> None:
    dates = {station: ({END} if station < 5 else set()) for station in range(10)}

    assert choose_window_end(dates, n_stations=10) is None


def test_build_window_complete_rows_impute_nothing(fill: TrainingFill) -> None:
    built = _build(_rows(), fill)

    assert built.raw.shape == (1, WINDOW, 10, 7)
    assert built.imputed_days == dict.fromkeys(range(10), 0)
    assert built.window_start == START
    assert built.last_observed == dict.fromkeys(range(10), END)


def test_build_window_fills_short_gap_by_interpolation(fill: TrainingFill) -> None:
    rows = _rows()
    gap = [START + timedelta(days=10), START + timedelta(days=11)]
    for day in gap:
        rows[(0, day)].pm25 = None

    built = _build(rows, fill)

    for day in gap:
        expected = 100.0 + (day - FIRST).days  # the line the neighbours lie on
        assert built.raw[0, _day(day), 0, FEATURE["pm25"]] == pytest.approx(expected)
    assert built.imputed_days[0] == 2


def test_build_window_trailing_gap_holds_last_value_and_counts_imputed(
    fill: TrainingFill,
) -> None:
    rows = _rows()
    for offset in range(3):
        del rows[(3, END - timedelta(days=offset))]

    built = _build(rows, fill)

    last = END - timedelta(days=3)
    held = 100.0 + (last - FIRST).days
    for offset in range(3):
        day = _day(END - timedelta(days=offset))
        assert built.raw[0, day, 3, FEATURE["pm25"]] == pytest.approx(held)
    assert built.imputed_days[3] == 3
    assert built.last_observed[3] == last


def test_build_window_long_gap_uses_training_fill(fill: TrainingFill) -> None:
    rows = _rows()
    gap = [START + timedelta(days=5 + offset) for offset in range(10)]
    for day in gap:
        rows[(1, day)].no2 = None

    built = _build(rows, fill)

    # The first 3 days of the run are interpolated (constant neighbours); the rest is the table.
    for day in gap[:3]:
        assert built.raw[0, _day(day), 1, FEATURE["no2"]] == pytest.approx(40.0)
    for day in gap[3:]:
        expected = fill.value("bawana", "no2", day)
        assert built.raw[0, _day(day), 1, FEATURE["no2"]] == pytest.approx(expected)
    assert built.imputed_days[1] == 10


def test_build_window_lookback_interpolates_gap_starting_before_window(
    fill: TrainingFill,
) -> None:
    rows = _rows()
    # A run covering the last two lookback days and the first window day.
    for day in (START - timedelta(days=2), START - timedelta(days=1), START):
        rows[(2, day)].pm25 = None

    built = _build(rows, fill)

    assert built.raw[0, 0, 2, FEATURE["pm25"]] == pytest.approx(100.0 + LOOKBACK_DAYS)
    assert built.imputed_days[2] == 1


def test_build_window_co_from_table_except_wazirpur(fill: TrainingFill) -> None:
    built = _build(_rows(), fill)

    for day in (START, END):
        expected = fill.value("anand_vihar", "co", day)
        assert built.raw[0, _day(day), 0, FEATURE["co"]] == pytest.approx(expected)
        assert built.raw[0, _day(day), WAZIRPUR, FEATURE["co"]] == pytest.approx(1.5)
    assert built.co_source[0] == "training_fill"
    assert built.co_source[WAZIRPUR] == "observed"


def test_build_window_wazirpur_co_gap_counts_imputed(fill: TrainingFill) -> None:
    rows = _rows()
    rows[(WAZIRPUR, START + timedelta(days=4))].co = None
    rows[(0, START + timedelta(days=4))].co = None

    built = _build(rows, fill)

    assert built.imputed_days[WAZIRPUR] == 1
    assert built.imputed_days[0] == 0


def test_build_window_aqi_recomputed_on_filled_values(fill: TrainingFill) -> None:
    rows = _rows()
    rows[(4, START + timedelta(days=7))].pm25 = None

    built = _build(rows, fill)

    for day_index in (0, 7, WINDOW - 1):
        values = {
            name: float(built.raw[0, day_index, 4, FEATURE[name]])
            for name in ("pm25", "pm10", "no2", "so2", "o3")
        }
        assert built.raw[0, day_index, 4, FEATURE["aqi"]] == pytest.approx(
            training_aqi(values), rel=1e-6
        )
    assert built.raw[0, 0, 4, FEATURE["aqi"]] != pytest.approx(999.0)


def test_build_window_rejects_feature_order_mismatch(fill: TrainingFill) -> None:
    with pytest.raises(ValueError, match="feature order"):
        build_window(
            [],
            window_end=END,
            window=WINDOW,
            slots=SLOTS,
            feature_order=("pm10", "pm25", "no2", "so2", "o3", "co", "aqi"),
            fill=fill,
        )


def test_build_window_rejects_slots_unlike_the_fill_table(fill: TrainingFill) -> None:
    with pytest.raises(ValueError, match="slots"):
        build_window(
            [],
            window_end=END,
            window=WINDOW,
            slots=tuple(reversed(SLOTS)),
            feature_order=FEATURES,
            fill=fill,
        )


def test_feature_order_matches_measurement_fields() -> None:
    scaler_features = tuple(json.loads(DUMMY_SCALER.read_text(encoding="utf-8"))["features"])

    assert scaler_features == MEASUREMENT_FIELDS == FEATURES
