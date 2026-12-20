"""Tier 1 unit tests for CPCB AQI band mapping. Pure functions, no I/O."""

from __future__ import annotations

import itertools
from datetime import date, timedelta

import pytest

from aerocast.core.aqi import (
    AQI_BANDS,
    AQI_POLLUTANTS,
    AqiBand,
    band_for,
    bands_for,
    sub_index,
    training_aqi,
)
from aerocast.core.training_fill import load_training_fill


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "Good"),
        (25.0, "Good"),
        (50.0, "Good"),
        (50.5, "Satisfactory"),
        (51.0, "Satisfactory"),
        (100.0, "Satisfactory"),
        (101.0, "Moderate"),
        (200.0, "Moderate"),
        (201.0, "Poor"),
        (300.0, "Poor"),
        (301.0, "Very Poor"),
        (400.0, "Very Poor"),
        (401.0, "Severe"),
        (500.0, "Severe"),
    ],
)
def test_band_for_maps_a_value_to_its_cpcb_band(value: float, expected: str) -> None:
    assert band_for(value).label == expected


def test_band_for_treats_values_above_the_scale_as_severe() -> None:
    # CPCB's published scale stops at 500; the model can exceed it.
    assert band_for(750.0).label == "Severe"


def test_band_for_rejects_a_negative_value() -> None:
    with pytest.raises(ValueError, match="negative"):
        band_for(-1.0)


def test_band_for_rejects_a_non_finite_value() -> None:
    with pytest.raises(ValueError, match="finite"):
        band_for(float("nan"))


def test_bands_are_contiguous_and_ordered() -> None:
    # A gap between bands would leave a value unmapped.
    for lower, upper in itertools.pairwise(AQI_BANDS):
        assert lower.upper < upper.upper
        assert lower.label != upper.label


def test_every_band_is_reachable() -> None:
    reached = {band_for(value).label for value in (25, 75, 150, 250, 350, 450)}

    assert reached == {band.label for band in AQI_BANDS}


def test_bands_for_maps_a_sequence_preserving_order() -> None:
    assert bands_for([25.0, 250.0, 450.0]) == ["Good", "Poor", "Severe"]


def test_bands_for_an_empty_sequence_is_empty() -> None:
    assert bands_for([]) == []


def test_aqi_band_exposes_its_inclusive_upper_bound() -> None:
    good = band_for(10.0)

    assert isinstance(good, AqiBand)
    assert good.upper == pytest.approx(50.0)


# --- Training AQI (serving-fidelity.md §8, copied from preprocess.py compute_aqi) ---


@pytest.mark.parametrize(
    ("pollutant", "value", "expected"),
    [
        # Hand-computed from the CPCB segments in preprocess.py l. 71-111.
        ("pm25", 0.0, 0.0),
        ("pm25", 30.0, 50.0),  # a shared boundary takes the lower segment
        ("pm25", 45.0, 75.5),  # 51 + 49 * 15/30
        ("pm25", 100.0, 234.0),  # 201 + 99 * 10/30
        ("pm25", 500.0, 500.0),
        ("pm10", 180.0, 101.0 + 99.0 * 80.0 / 150.0),
        ("pm10", 430.0, 400.0),
        ("no2", 50.0, 63.25),  # 51 + 49 * 10/40
        ("no2", 800.0, 500.0),
        ("so2", 10.0, 12.5),
        ("so2", 380.0, 200.0),
        ("o3", 30.0, 30.0),
        ("o3", 168.0, 200.0),
        ("o3", 1000.0, 500.0),
    ],
)
def test_breakpoints_match_cpcb_table(pollutant: str, value: float, expected: float) -> None:
    assert sub_index(pollutant, value) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("pollutant", "value"), [("pm25", 500.1), ("pm10", 999.0), ("so2", 2100.5)]
)
def test_training_aqi_above_top_breakpoint_is_500(pollutant: str, value: float) -> None:
    assert sub_index(pollutant, value) == 500.0
    assert training_aqi({pollutant: value}) == 500.0


def test_training_aqi_is_max_sub_index_of_a_worked_day() -> None:
    # pm25 100 -> 234.0, pm10 180 -> 153.8, no2 50 -> 63.25, so2 10 -> 12.5, o3 30 -> 30.
    day = {"pm25": 100.0, "pm10": 180.0, "no2": 50.0, "so2": 10.0, "o3": 30.0}

    assert training_aqi(day) == pytest.approx(234.0)


def test_training_aqi_excludes_co() -> None:
    assert training_aqi({"pm25": 20.0, "co": 40.0}) == pytest.approx(20.0 * 50.0 / 30.0)
    assert training_aqi({"co": 40.0}) is None


def test_training_aqi_one_pollutant_is_enough() -> None:
    assert training_aqi({"o3": 30.0, "pm25": None}) == pytest.approx(30.0)


def test_training_aqi_none_without_any_aqi_pollutant() -> None:
    assert training_aqi({}) is None
    assert training_aqi(dict.fromkeys(AQI_POLLUTANTS)) is None


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_sub_index_rejects_negative_or_non_finite(value: float) -> None:
    with pytest.raises(ValueError, match="pm25"):
        sub_index("pm25", value)


def test_sub_index_rejects_unknown_pollutant() -> None:
    with pytest.raises(KeyError):
        sub_index("co", 1.0)


def test_training_aqi_reproduces_training_fill_table() -> None:
    # Training computed its AQI from the filled pollutants (preprocess.py l. 266),
    # so the table's aqi column must follow from its own pollutant columns.
    fill = load_training_fill()
    for slot in fill.slots:
        for n in range(366):
            day = date(2024, 1, 1) + timedelta(days=n)
            pollutants = {p: fill.value(slot, p, day) for p in AQI_POLLUTANTS}
            assert training_aqi(pollutants) == pytest.approx(
                fill.value(slot, "aqi", day), abs=1e-5
            ), (slot, day)
