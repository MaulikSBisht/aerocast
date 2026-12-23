"""Tier 1 tests for training's gap fill (serving-fidelity.md §6).

Expected short-gap values come from pandas 3.1.2 running training's exact call,
``s.fillna(s.interpolate(method="time", limit=3))``, on the same series (2026-12-20).
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from aerocast.core.gapfill import SHORT_GAP, fill_series

START = date(2026, 1, 1)
DAYS = [START + timedelta(days=n) for n in range(12)]
N = None


def _table(day: date) -> float:
    """A stand-in training fill: 1000 + day of month, so filled days are recognisable."""
    return 1000.0 + day.day


def test_short_gap_fills_first_three_days_of_any_run() -> None:
    values = [10.0, N, N, N, N, N, 70.0, 70.0, 70.0, 70.0, 70.0, 70.0]

    filled = fill_series(values, DAYS, _table)

    # pandas: [10, 20, 30, 40, NaN, NaN, 70, ...]; the two left go to the table.
    assert filled.values[:7] == pytest.approx([10.0, 20.0, 30.0, 40.0, 1005.0, 1006.0, 70.0])
    assert filled.filled[:7] == (False, True, True, True, True, True, False)
    assert SHORT_GAP == 3


def test_short_gap_shorter_than_limit_interpolates_whole_run() -> None:
    values = [10.0, N, N, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0]

    filled = fill_series(values, DAYS, _table)

    assert filled.values[:4] == pytest.approx([10.0, 20.0, 30.0, 40.0])
    assert filled.filled[:4] == (False, True, True, False)


def test_trailing_run_holds_last_value_three_days() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, N, N, N, N, N]

    filled = fill_series(values, DAYS, _table)

    # pandas: [..., 70, 70, 70, 70, NaN, NaN]
    assert filled.values[6:] == pytest.approx([70.0, 70.0, 70.0, 70.0, 1011.0, 1012.0])
    assert filled.filled[6:] == (False, True, True, True, True, True)


def test_leading_run_goes_straight_to_table() -> None:
    values = [N, N, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0]

    filled = fill_series(values, DAYS, _table)

    assert filled.values[:3] == pytest.approx([1001.0, 1002.0, 30.0])
    assert filled.filled[:3] == (True, True, False)


def test_all_missing_series_is_all_table() -> None:
    filled = fill_series([N] * 12, DAYS, _table)

    assert filled.values == pytest.approx([_table(d) for d in DAYS])
    assert all(filled.filled)


def test_observed_values_are_never_changed_or_flagged() -> None:
    values = [float(n) for n in range(12)]

    filled = fill_series(values, DAYS, _table)

    assert filled.values == tuple(values)
    assert not any(filled.filled)


@pytest.mark.parametrize(
    "days",
    [
        pytest.param(DAYS[:11], id="length-mismatch"),
        pytest.param([*DAYS[:5], DAYS[6], *DAYS[6:]], id="not-consecutive"),
    ],
)
def test_fill_series_rejects_misaligned_days(days: list[date]) -> None:
    with pytest.raises(ValueError, match="days"):
        fill_series([1.0] * 12, days, _table)
