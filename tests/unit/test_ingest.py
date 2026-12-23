"""Tier 1 tests for turning one archive file into one observed daily row."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from aerocast.core.daily import IST
from aerocast.data.ingest import build_record
from aerocast.data.openaq import LocationDay, Reading

DAY = date(2026, 12, 13)
MIDNIGHT = datetime(DAY.year, DAY.month, DAY.day, tzinfo=IST)


def _hourly(
    parameter: str, value: float, *, units: str = "µg/m³", hours: int = 24
) -> list[Reading]:
    """One end-labelled reading per hour, starting with the hour after midnight."""
    return [
        Reading(parameter, units, value, MIDNIGHT + timedelta(hours=hour + 1), 1)
        for hour in range(hours)
    ]


def _day(*readings: list[Reading]) -> LocationDay:
    return LocationDay(
        location_id=8472,
        name="Test station",
        lat=28.6,
        lon=77.2,
        readings=tuple(reading for group in readings for reading in group),
    )


def test_build_record_converts_units_before_daily_mean() -> None:
    ugm3 = build_record(0, DAY, _day(_hourly("co", 1500.0, units="µg/m³")))
    ppb = build_record(1, DAY, _day(_hourly("co", 1.5, units="ppb")))

    assert ugm3.record.co == pytest.approx(1.5)
    assert ppb.record.co == pytest.approx(1.5)


def test_build_record_drops_negative_readings_before_daily_mean() -> None:
    result = build_record(0, DAY, _day(_hourly("pm25", 100.0), _hourly("pm25", -5.0)))

    # Kept, the negatives would pull every hourly mean down to 47.5.
    assert result.record.pm25 == pytest.approx(100.0)


def test_build_record_counts_unresolved_readings_per_pollutant() -> None:
    result = build_record(
        0,
        DAY,
        _day(
            _hourly("pm25", 80.0),
            _hourly("pm25", -1.0, hours=3),
            _hourly("co", -99.99, units="ppb", hours=2),
        ),
    )

    assert dict(result.unresolved) == {"pm25": 3, "co": 2}


def test_build_record_without_unresolved_readings_reports_none() -> None:
    result = build_record(0, DAY, _day(_hourly("pm25", 80.0)))

    assert dict(result.unresolved) == {}


def test_build_record_aqi_excludes_co() -> None:
    # PM2.5 30 sits on the 0-30 → 0-50 segment's top; CO 40 mg/m³ would be far higher.
    result = build_record(0, DAY, _day(_hourly("pm25", 30.0), _hourly("co", 40.0, units="ppb")))

    assert result.record.aqi == pytest.approx(50.0)
    assert result.record.co == pytest.approx(40.0)


def test_build_record_only_co_leaves_aqi_null() -> None:
    result = build_record(0, DAY, _day(_hourly("co", 2.0, units="ppb")))

    assert result.record.aqi is None


def test_build_record_under_four_hours_stores_null() -> None:
    result = build_record(0, DAY, _day(_hourly("pm25", 80.0, hours=3), _hourly("no2", 40.0)))

    assert result.record.pm25 is None
    assert result.record.no2 == pytest.approx(40.0)


def test_build_record_keeps_observed_co_for_every_station() -> None:
    for station_id in range(10):
        result = build_record(station_id, DAY, _day(_hourly("co", 1.2, units="ppb")))

        assert result.record.co == pytest.approx(1.2)


def test_build_record_names_station_and_day() -> None:
    result = build_record(7, DAY, _day(_hourly("pm25", 80.0)))

    assert result.record.station_id == 7
    assert result.record.obs_date == DAY
