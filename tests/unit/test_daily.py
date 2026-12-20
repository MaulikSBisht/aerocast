"""Tier 1 tests for daily means as training built them (serving-fidelity.md §2-§4)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from aerocast.core.daily import (
    HOURLY_BOUNDS,
    MIN_VALID_HOURS,
    ResolvedReading,
    daily_means,
    hour_start,
)
from aerocast.data.openaq import IST

DAY = date(2026, 12, 13)


def _at(hour: int, minute: int = 0, day: date = DAY) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=IST) + timedelta(
        hours=hour, minutes=minute
    )


def _hourly(pollutant: str, values: list[float], first_hour: int = 0) -> list[ResolvedReading]:
    """One reading per hour, labelled at the end of each hour as the archive does."""
    return [
        ResolvedReading(pollutant, _at(first_hour + i + 1), value) for i, value in enumerate(values)
    ]


def test_hourly_grouping_uses_hour_start_ist() -> None:
    assert hour_start(_at(1, 0)) == _at(0)  # end label 01:00 covers 00:00-01:00
    assert hour_start(_at(0, 45)) == _at(0)
    assert hour_start(_at(0, 15)) == _at(0)
    assert hour_start(_at(1, 15)) == _at(1)
    assert hour_start(datetime(2026, 12, 12, 19, 30, tzinfo=UTC)) == _at(0)  # 01:00 IST


def test_daily_mean_is_mean_of_hourly_means() -> None:
    # Hour 0 has four 15-minute readings averaging 20; hours 1-3 one reading each.
    readings = [ResolvedReading("pm25", _at(0, m), v) for m, v in [(15, 10), (30, 20), (45, 30)]]
    readings += [ResolvedReading("pm25", _at(1), 20.0)]
    readings += _hourly("pm25", [40.0, 60.0, 80.0], first_hour=1)

    means = daily_means(readings, DAY)

    assert means["pm25"] == pytest.approx((20.0 + 40.0 + 60.0 + 80.0) / 4)


def test_daily_mean_requires_four_valid_hours() -> None:
    assert MIN_VALID_HOURS == 4
    assert daily_means(_hourly("no2", [10.0, 20.0, 30.0]), DAY)["no2"] is None
    assert daily_means(_hourly("no2", [10.0, 20.0, 30.0, 40.0]), DAY)["no2"] == pytest.approx(25.0)


def test_bounds_drop_hours_before_mean() -> None:
    # The 1200 hour is out of the pm10 bound, leaving 3 valid hours: not enough.
    assert daily_means(_hourly("pm10", [100.0, 110.0, 120.0, 1200.0]), DAY)["pm10"] is None
    readings = _hourly("pm10", [100.0, 110.0, 120.0, 1200.0, 130.0])
    assert daily_means(readings, DAY)["pm10"] == pytest.approx(115.0)


def test_bounds_apply_to_the_hourly_mean_not_each_reading() -> None:
    # Training bounded v3's hourly values: 900 and 1200 average to 1050, out of bounds.
    readings = [ResolvedReading("pm25", _at(0, 30), 900.0), ResolvedReading("pm25", _at(1), 1200.0)]
    readings += _hourly("pm25", [100.0, 100.0, 100.0, 100.0], first_hour=1)

    assert daily_means(readings, DAY)["pm25"] == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("pollutant", "low", "high"),
    [
        ("pm25", 0, 1000),
        ("pm10", 0, 1000),
        ("no2", 0, 500),
        ("so2", 0, 500),
        ("o3", 0, 500),
        ("co", 0, 50),
    ],
)
def test_bounds_match_preprocess_and_are_inclusive(pollutant: str, low: float, high: float) -> None:
    assert HOURLY_BOUNDS[pollutant] == (low, high)
    means = daily_means(_hourly(pollutant, [low, high, low, high]), DAY)
    assert means[pollutant] == pytest.approx((low + high) / 2)


def test_readings_outside_the_ist_day_are_ignored() -> None:
    # 00:00 on DAY is the end of the previous day's last hour.
    readings = [ResolvedReading("o3", _at(0), 400.0)]
    readings += _hourly("o3", [10.0, 20.0, 30.0, 40.0])

    assert daily_means(readings, DAY)["o3"] == pytest.approx(25.0)


def test_daily_means_reports_every_model_pollutant() -> None:
    means = daily_means(_hourly("so2", [5.0] * 4), DAY)

    assert means == {"pm25": None, "pm10": None, "no2": None, "so2": 5.0, "o3": None, "co": None}


def test_daily_means_rejects_naive_timestamps() -> None:
    with pytest.raises(ValueError, match="timezone"):
        daily_means([ResolvedReading("co", datetime(2026, 12, 13, 5), 1.0)], DAY)
