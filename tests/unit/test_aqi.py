"""Tier 1 unit tests for CPCB AQI band mapping. Pure functions, no I/O."""

from __future__ import annotations

import itertools

import pytest

from aerocast.core.aqi import AQI_BANDS, AqiBand, band_for, bands_for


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
