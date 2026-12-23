"""Tier 1 tests for how /internal/ingest turns a request into a date range."""

from __future__ import annotations

from datetime import date

import pytest

from aerocast.api.errors import ValidationFailedError
from aerocast.api.internal import resolve_range

TODAY = date(2026, 12, 22)


def test_resolve_range_default_is_seven_days_ending_lag_before_today() -> None:
    assert resolve_range(None, None, today=TODAY, lag_days=4) == (
        date(2026, 12, 12),
        date(2026, 12, 18),
    )


def test_resolve_range_end_only_takes_six_days_before() -> None:
    assert resolve_range(None, date(2026, 12, 10), today=TODAY, lag_days=4) == (
        date(2026, 12, 4),
        date(2026, 12, 10),
    )


def test_resolve_range_start_only_ends_lag_before_today() -> None:
    assert resolve_range(date(2026, 11, 1), None, today=TODAY, lag_days=4) == (
        date(2026, 11, 1),
        date(2026, 12, 18),
    )


def test_resolve_range_both_given_are_kept() -> None:
    assert resolve_range(date(2026, 11, 1), date(2026, 11, 5), today=TODAY, lag_days=4) == (
        date(2026, 11, 1),
        date(2026, 11, 5),
    )


def test_resolve_range_end_inside_lag_window_is_allowed() -> None:
    _start, end = resolve_range(None, date(2026, 12, 21), today=TODAY, lag_days=4)

    assert end == date(2026, 12, 21)


@pytest.mark.parametrize("end", [TODAY, date(2026, 12, 23)])
def test_resolve_range_end_today_or_later_raises(end: date) -> None:
    with pytest.raises(ValidationFailedError) as raised:
        resolve_range(None, end, today=TODAY, lag_days=4)

    assert raised.value.detail == {"end_date": end.isoformat(), "today_ist": TODAY.isoformat()}
