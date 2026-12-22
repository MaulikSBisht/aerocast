"""Tier 1 tests for the IST calendar date."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from aerocast.core.clock import today_ist


def test_today_ist_crosses_midnight_before_utc() -> None:
    # 19:00 UTC is 00:30 the next day in IST.
    assert today_ist(datetime(2026, 12, 22, 19, 0, tzinfo=UTC)) == date(2026, 12, 23)


def test_today_ist_same_day_before_ist_midnight() -> None:
    assert today_ist(datetime(2026, 12, 22, 18, 29, tzinfo=UTC)) == date(2026, 12, 22)


def test_today_ist_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError, match="timezone"):
        today_ist(datetime(2026, 12, 22, 19, 0))


def test_today_ist_without_argument_returns_a_date() -> None:
    assert isinstance(today_ist(), date)
