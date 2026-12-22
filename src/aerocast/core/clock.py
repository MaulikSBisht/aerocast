"""The calendar date in India, where every observation and forecast day is local."""

from __future__ import annotations

from datetime import UTC, date, datetime

from aerocast.core.daily import IST


def today_ist(now: datetime | None = None) -> date:
    """Return the IST calendar date at ``now``.

    Args:
        now: An aware instant; defaults to the current time.

    Returns:
        The date in IST, which runs 5 h 30 min ahead of UTC.

    Raises:
        ValueError: ``now`` is naive.
    """
    instant = datetime.now(UTC) if now is None else now
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError(f"today_ist needs a timezone-aware datetime, got {instant!r}")
    return instant.astimezone(IST).date()
