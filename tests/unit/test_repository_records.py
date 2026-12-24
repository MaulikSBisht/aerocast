"""Tier 1 unit tests for the typed records repositories accept.

These keep bare dicts out of the data layer and reject impossible values before
a statement is ever built.
"""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from aerocast.data.repositories import (
    DriftRecord,
    ForecastRecord,
    ObservationRecord,
    StationRecord,
)


def test_station_record_accepts_a_well_formed_station() -> None:
    record = StationRecord(
        id=0,
        openaq_location_id=8118,
        name="Anand Vihar",
        archive_name="Anand Vihar, New Delhi - DPCC",
        latitude=28.6469,
        longitude=77.3161,
    )

    assert record.id == 0
    assert record.name == "Anand Vihar"


def test_station_record_requires_archive_name() -> None:
    with pytest.raises(ValidationError, match="archive_name"):
        StationRecord.model_validate(
            {"id": 0, "openaq_location_id": 1, "name": "x", "latitude": 0.0, "longitude": 0.0}
        )


def test_station_record_rejects_a_negative_index() -> None:
    with pytest.raises(ValidationError):
        StationRecord(
            id=-1,
            openaq_location_id=1,
            name="x",
            archive_name="x",
            latitude=0.0,
            longitude=0.0,
        )


@pytest.mark.parametrize(("latitude", "longitude"), [(91.0, 0.0), (0.0, 181.0)])
def test_station_record_rejects_coordinates_off_the_globe(
    latitude: float, longitude: float
) -> None:
    with pytest.raises(ValidationError):
        StationRecord(
            id=0,
            openaq_location_id=1,
            name="x",
            archive_name="x",
            latitude=latitude,
            longitude=longitude,
        )


def test_observation_record_rejects_an_imputed_flag() -> None:
    # Observations are observed values only; filling happens at window build.
    with pytest.raises(ValidationError):
        ObservationRecord(station_id=0, obs_date=date(2026, 9, 1), imputed=True)  # type: ignore[call-arg]  # the field is gone on purpose


def test_observation_record_leaves_absent_measurements_as_none() -> None:
    record = ObservationRecord(station_id=0, obs_date=date(2026, 9, 1), pm25=42.0)

    assert record.pm25 == pytest.approx(42.0)
    assert record.pm10 is None
    assert record.aqi is None


def test_observation_record_rejects_a_negative_measurement() -> None:
    # A concentration below zero is a parsing error, not a reading.
    with pytest.raises(ValidationError):
        ObservationRecord(station_id=0, obs_date=date(2026, 9, 1), pm25=-1.0)


def test_observation_record_rejects_a_negative_station_id() -> None:
    with pytest.raises(ValidationError):
        ObservationRecord(station_id=-1, obs_date=date(2026, 9, 1))


def test_forecast_record_requires_a_band_and_value() -> None:
    record = ForecastRecord(
        station_id=3, target_date=date(2026, 9, 2), predicted_aqi=180.5, aqi_band="Poor"
    )

    assert record.aqi_band == "Poor"


def test_forecast_record_rejects_a_negative_prediction() -> None:
    with pytest.raises(ValidationError):
        ForecastRecord(
            station_id=0, target_date=date(2026, 9, 2), predicted_aqi=-5.0, aqi_band="Good"
        )


def test_drift_record_accepts_a_well_formed_result() -> None:
    record = DriftRecord(
        feature="pm25", psi=0.31, ks_stat=0.18, ks_pvalue=0.004, breached=True, reason="fixture"
    )

    assert record.breached is True


def test_drift_record_rejects_a_negative_psi() -> None:
    # PSI is a sum of non-negative terms.
    with pytest.raises(ValidationError):
        DriftRecord(
            feature="pm25", psi=-0.1, ks_stat=0.1, ks_pvalue=0.5, breached=False, reason="fixture"
        )


@pytest.mark.parametrize("pvalue", [-0.01, 1.01])
def test_drift_record_rejects_a_pvalue_outside_zero_to_one(pvalue: float) -> None:
    with pytest.raises(ValidationError):
        DriftRecord(
            feature="pm25", psi=0.1, ks_stat=0.1, ks_pvalue=pvalue, breached=False, reason="fixture"
        )


def test_drift_record_accepts_null_statistics_with_a_reason() -> None:
    record = DriftRecord(
        feature="so2", breached=False, reason="no observations in the 30-day window"
    )

    assert (record.psi, record.ks_stat, record.ks_pvalue, record.z_30d) == (None, None, None, None)


def test_drift_record_requires_a_reason() -> None:
    with pytest.raises(ValidationError):
        DriftRecord(feature="pm25", psi=0.1, ks_stat=0.1, ks_pvalue=0.5, breached=False)


def test_drift_record_rejects_a_negative_observation_count() -> None:
    with pytest.raises(ValidationError):
        DriftRecord(feature="pm25", breached=False, n_observations=-1, reason="fixture")


def test_drift_record_flushes_values_too_small_for_real_to_zero() -> None:
    """drift_runs columns are REAL (float32); Postgres rejects a value that would
    round to zero there. A KS p-value of 1e-248 is zero for every purpose."""
    record = DriftRecord(
        feature="no2", ks_stat=0.97, ks_pvalue=1e-248, z_30d=1e-60, breached=True, reason="r"
    )

    assert (record.ks_pvalue, record.z_30d, record.ks_stat) == (0.0, 0.0, 0.97)


def test_records_are_immutable() -> None:
    record = ObservationRecord(station_id=0, obs_date=date(2026, 9, 1))

    with pytest.raises(ValidationError):
        record.station_id = 4
