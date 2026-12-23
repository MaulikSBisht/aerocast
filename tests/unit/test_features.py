"""Tier 1 unit tests for feature-window assembly and normalisation.

Pure functions over ORM row objects, built in memory. No database.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from aerocast.api.errors import InsufficientDataError, ValidationFailedError
from aerocast.core.features import (
    MAX_IMPUTED_DAYS,
    PLAUSIBLE_RANGES,
    assemble_window,
    check_gaps,
    normalize_window,
    validate_raw_window,
    window_bounds,
)
from aerocast.core.registry import load_registry
from aerocast.core.scaler import Scaler
from aerocast.db.models import Observation

FIXTURE_BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"

WINDOW_END = date(2026, 9, 30)
WINDOW = 30
N_STATIONS = 10
FEATURE_ORDER = ("pm25", "pm10", "no2", "so2", "o3", "co", "aqi")


@pytest.fixture(scope="module")
def scaler() -> Scaler:
    return load_registry(FIXTURE_BUNDLE, version="dummy").scaler


def _row(station_id: int, obs_date: date, *, value: float = 10.0) -> Observation:
    return Observation(
        station_id=station_id,
        obs_date=obs_date,
        pm25=value,
        pm10=value,
        no2=value,
        so2=value,
        o3=value,
        co=value,
        aqi=value,
    )


def _full_window(**overrides: object) -> list[Observation]:
    start, end = window_bounds(WINDOW_END, window=WINDOW)
    days = [date.fromordinal(o) for o in range(start.toordinal(), end.toordinal() + 1)]
    return [_row(station, day, **overrides) for station in range(N_STATIONS) for day in days]  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# window bounds
# --------------------------------------------------------------------------


def test_window_bounds_spans_the_window_inclusive_of_both_ends() -> None:
    start, end = window_bounds(WINDOW_END, window=30)

    assert end == WINDOW_END
    assert (end - start).days == 29


def test_window_bounds_rejects_a_non_positive_window() -> None:
    with pytest.raises(ValueError, match="window"):
        window_bounds(WINDOW_END, window=0)


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


def test_assemble_window_produces_the_model_input_shape() -> None:
    array = assemble_window(
        _full_window(),
        window_end=WINDOW_END,
        window=WINDOW,
        n_stations=N_STATIONS,
        feature_order=FEATURE_ORDER,
    )

    assert array.shape == (1, 30, 10, 7)
    assert array.dtype == np.float32


def test_assemble_window_places_each_row_at_its_day_and_station() -> None:
    rows = _full_window()
    start, _ = window_bounds(WINDOW_END, window=WINDOW)
    marked = _row(3, start, value=42.0)
    rows = [r for r in rows if not (r.station_id == 3 and r.obs_date == start)] + [marked]

    array = assemble_window(
        rows,
        window_end=WINDOW_END,
        window=WINDOW,
        n_stations=N_STATIONS,
        feature_order=FEATURE_ORDER,
    )

    assert array[0, 0, 3, 0] == pytest.approx(42.0)


def test_assemble_window_orders_features_as_the_scaler_declares() -> None:
    start, _ = window_bounds(WINDOW_END, window=WINDOW)
    rows = _full_window()
    distinct = Observation(
        station_id=0,
        obs_date=start,
        pm25=1.0,
        pm10=2.0,
        no2=3.0,
        so2=4.0,
        o3=5.0,
        co=6.0,
        aqi=7.0,
    )
    rows = [r for r in rows if not (r.station_id == 0 and r.obs_date == start)] + [distinct]

    array = assemble_window(
        rows,
        window_end=WINDOW_END,
        window=WINDOW,
        n_stations=N_STATIONS,
        feature_order=FEATURE_ORDER,
    )

    assert array[0, 0, 0, :].tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])


def test_assemble_window_raises_when_a_station_day_is_absent() -> None:
    rows = _full_window()[:-1]

    with pytest.raises(InsufficientDataError, match="missing"):
        assemble_window(
            rows,
            window_end=WINDOW_END,
            window=WINDOW,
            n_stations=N_STATIONS,
            feature_order=FEATURE_ORDER,
        )


def test_assemble_window_raises_when_a_measurement_is_null() -> None:
    rows = _full_window()
    rows[0].pm25 = None

    with pytest.raises(InsufficientDataError, match="pm25"):
        assemble_window(
            rows,
            window_end=WINDOW_END,
            window=WINDOW,
            n_stations=N_STATIONS,
            feature_order=FEATURE_ORDER,
        )


def test_assemble_window_ignores_rows_outside_the_window() -> None:
    start, _ = window_bounds(WINDOW_END, window=WINDOW)
    rows = [*_full_window(), _row(0, start.replace(year=2020), value=999.0)]

    array = assemble_window(
        rows,
        window_end=WINDOW_END,
        window=WINDOW,
        n_stations=N_STATIONS,
        feature_order=FEATURE_ORDER,
    )

    assert float(array.max()) == pytest.approx(10.0)


def test_assemble_window_raises_for_a_station_outside_the_model_range() -> None:
    rows = [*_full_window(), _row(99, WINDOW_END)]

    with pytest.raises(InsufficientDataError, match="station"):
        assemble_window(
            rows,
            window_end=WINDOW_END,
            window=WINDOW,
            n_stations=N_STATIONS,
            feature_order=FEATURE_ORDER,
        )


# --------------------------------------------------------------------------
# gap counting
# --------------------------------------------------------------------------


def test_max_imputed_days_matches_the_specified_threshold() -> None:
    # Spec: refuse when more than 3 of the 30 days are imputed.
    assert MAX_IMPUTED_DAYS == 3


# --------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------


def test_normalize_window_maps_the_feature_minimum_to_zero(scaler: Scaler) -> None:
    raw = np.tile(scaler.feat_min, (1, 30, 10, 1)).astype(np.float32)

    result = normalize_window(raw, scaler)

    assert float(np.abs(result.array).max()) == pytest.approx(0.0, abs=1e-6)


def test_normalize_window_maps_the_feature_maximum_to_one(scaler: Scaler) -> None:
    raw = np.tile(scaler.feat_max, (1, 30, 10, 1)).astype(np.float32)

    result = normalize_window(raw, scaler)

    assert float(result.array.min()) == pytest.approx(1.0, abs=1e-6)


def test_normalize_window_clips_values_above_the_training_maximum(scaler: Scaler) -> None:
    raw = np.tile(scaler.feat_max * 2.0, (1, 30, 10, 1)).astype(np.float32)

    result = normalize_window(raw, scaler)

    assert float(result.array.max()) == pytest.approx(1.0)
    assert result.clipped == 30 * 10 * 7


def test_normalize_window_clips_values_below_the_training_minimum(scaler: Scaler) -> None:
    raw = np.full((1, 30, 10, 7), -5.0, dtype=np.float32)

    result = normalize_window(raw, scaler)

    assert float(result.array.min()) == pytest.approx(0.0)
    assert result.clipped > 0


def test_normalize_window_reports_no_clipping_for_in_range_values(scaler: Scaler) -> None:
    midpoint = (scaler.feat_min + scaler.feat_max) / 2.0
    raw = np.tile(midpoint, (1, 30, 10, 1)).astype(np.float32)

    result = normalize_window(raw, scaler)

    assert result.clipped == 0
    assert float(result.array.mean()) == pytest.approx(0.5, abs=1e-5)


def test_normalize_window_reports_clipped_by_feature(scaler: Scaler) -> None:
    midpoint = (scaler.feat_min + scaler.feat_max) / 2.0
    raw = np.tile(midpoint, (1, 30, 10, 1)).astype(np.float32)
    raw[0, :4, 0, 5] = scaler.feat_max[5] * 2.0  # 4 CO values above the training range
    raw[0, 0, 1, 0] = -1.0  # 1 PM2.5 value below it

    result = normalize_window(raw, scaler)

    assert result.clipped == 5
    assert result.clipped_by_feature == {
        "pm25": 1,
        "pm10": 0,
        "no2": 0,
        "so2": 0,
        "o3": 0,
        "co": 4,
        "aqi": 0,
    }


def test_normalize_window_rejects_a_wrongly_shaped_array(scaler: Scaler) -> None:
    with pytest.raises(ValueError, match="shape"):
        normalize_window(np.zeros((1, 30, 10, 3), dtype=np.float32), scaler)


def test_normalize_window_returns_float32(scaler: Scaler) -> None:
    raw = np.zeros((1, 30, 10, 7), dtype=np.float64)

    assert normalize_window(raw, scaler).array.dtype == np.float32


# --------------------------------------------------------------------------
# gap enforcement
# --------------------------------------------------------------------------


def test_check_gaps_accepts_a_window_at_the_threshold() -> None:
    check_gaps({0: MAX_IMPUTED_DAYS, 1: 0}, window=WINDOW)


def test_check_gaps_accepts_a_window_with_no_imputed_days() -> None:
    check_gaps(dict.fromkeys(range(N_STATIONS), 0), window=WINDOW)


def test_check_gaps_rejects_a_station_over_the_threshold() -> None:
    with pytest.raises(InsufficientDataError, match="imputed"):
        check_gaps({0: 0, 4: MAX_IMPUTED_DAYS + 1}, window=WINDOW)


def test_check_gaps_rejects_when_a_single_station_is_sparse() -> None:
    # One badly covered station is enough: each station is its own channel.
    counts = dict.fromkeys(range(N_STATIONS), 0)
    counts[7] = 12

    with pytest.raises(InsufficientDataError) as excinfo:
        check_gaps(counts, window=WINDOW)

    assert excinfo.value.detail is not None
    assert excinfo.value.detail["imputed_by_station"] == {"7": 12}


def test_check_gaps_names_every_offending_station() -> None:
    with pytest.raises(InsufficientDataError) as excinfo:
        check_gaps({1: 9, 2: 0, 3: 4}, window=WINDOW)

    assert excinfo.value.detail is not None
    assert set(excinfo.value.detail["imputed_by_station"]) == {"1", "3"}


def test_check_gaps_accepts_an_empty_count_map() -> None:
    check_gaps({}, window=WINDOW)


def test_check_gaps_names_station_and_last_observed_day() -> None:
    labels = {3: "dwarka_sector8 (Indirapuram, Ghaziabad - UPPCB, location 6924)"}

    with pytest.raises(InsufficientDataError) as excinfo:
        check_gaps(
            {0: 0, 3: 4},
            window=WINDOW,
            station_labels=labels,
            last_observed={0: date(2026, 12, 19), 3: date(2026, 12, 15)},
        )

    assert "dwarka_sector8" in excinfo.value.message
    assert "2026-12-15" in excinfo.value.message
    assert excinfo.value.detail is not None
    assert excinfo.value.detail["stations"] == [
        {
            "station_id": 3,
            "station": labels[3],
            "imputed_days": 4,
            "last_observed": "2026-12-15",
        }
    ]


def test_check_gaps_station_never_observed_reports_null_last_observed() -> None:
    with pytest.raises(InsufficientDataError) as excinfo:
        check_gaps(
            {5: 30}, window=WINDOW, station_labels={5: "lodhi_road"}, last_observed={5: None}
        )

    assert excinfo.value.detail is not None
    assert excinfo.value.detail["stations"][0]["last_observed"] is None


# --------------------------------------------------------------------------
# plausible-range validation for caller-supplied windows
# --------------------------------------------------------------------------


def _plausible_window() -> np.ndarray:
    return np.full((1, 30, 10, 7), 20.0, dtype=np.float32)


def test_validate_raw_window_accepts_plausible_values() -> None:
    validate_raw_window(_plausible_window(), feature_order=FEATURE_ORDER)


def test_validate_raw_window_accepts_a_value_at_the_range_boundary() -> None:
    window = _plausible_window()
    window[0, 0, 0, 6] = PLAUSIBLE_RANGES["aqi"][1]

    validate_raw_window(window, feature_order=FEATURE_ORDER)


def test_validate_raw_window_rejects_a_value_above_the_plausible_range() -> None:
    window = _plausible_window()
    window[0, 5, 2, 0] = PLAUSIBLE_RANGES["pm25"][1] + 1.0

    with pytest.raises(ValidationFailedError, match="pm25"):
        validate_raw_window(window, feature_order=FEATURE_ORDER)


def test_validate_raw_window_rejects_a_negative_concentration() -> None:
    window = _plausible_window()
    window[0, 0, 0, 1] = -0.5

    with pytest.raises(ValidationFailedError, match="pm10"):
        validate_raw_window(window, feature_order=FEATURE_ORDER)


def test_validate_raw_window_names_the_offending_index() -> None:
    window = _plausible_window()
    window[0, 11, 4, 3] = 9999.0

    with pytest.raises(ValidationFailedError) as excinfo:
        validate_raw_window(window, feature_order=FEATURE_ORDER)

    detail = excinfo.value.detail
    assert detail is not None
    assert detail["day"] == 11
    assert detail["station"] == 4
    assert detail["feature"] == "so2"
    assert detail["value"] == pytest.approx(9999.0)


def test_validate_raw_window_rejects_a_non_finite_value() -> None:
    window = _plausible_window()
    window[0, 2, 2, 2] = np.inf

    with pytest.raises(ValidationFailedError, match="finite"):
        validate_raw_window(window, feature_order=FEATURE_ORDER)


def test_validate_raw_window_reports_the_first_offender_in_window_order() -> None:
    window = _plausible_window()
    window[0, 20, 0, 0] = 9999.0
    window[0, 3, 0, 0] = 9999.0

    with pytest.raises(ValidationFailedError) as excinfo:
        validate_raw_window(window, feature_order=FEATURE_ORDER)

    assert excinfo.value.detail is not None
    assert excinfo.value.detail["day"] == 3


def test_plausible_ranges_cover_every_model_feature() -> None:
    assert set(PLAUSIBLE_RANGES) == set(FEATURE_ORDER)


@pytest.mark.parametrize("n_features", [1, 6, 8])
def test_validate_raw_window_wrong_feature_count_raises_naming_shape(n_features: int) -> None:
    window = np.full((1, 30, 10, n_features), 20.0, dtype=np.float32)

    with pytest.raises(ValidationFailedError) as caught:
        validate_raw_window(window, feature_order=FEATURE_ORDER)

    assert caught.value.detail == {
        "expected_features": len(FEATURE_ORDER),
        "shape": [1, 30, 10, n_features],
    }


def test_validate_raw_window_wrong_rank_raises() -> None:
    window = np.full((30, 10, 7), 20.0, dtype=np.float32)

    with pytest.raises(ValidationFailedError):
        validate_raw_window(window, feature_order=FEATURE_ORDER)
