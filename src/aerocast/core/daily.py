"""Daily pollutant means, built the way training built them.

Training downloaded hourly values labelled by hour start, converted them to IST,
dropped hourly values outside physical bounds, and kept a daily mean only when
at least 4 hours were valid (``preprocess.py`` l. 45-56, 199-218). The archive
sends readings labelled at the end of each interval (15 minutes or an hour), so
each reading is first assigned to the hour it closes. See
``docs/specs/serving-fidelity.md`` §2-§4.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta, timezone
from statistics import fmean
from typing import NamedTuple

IST = timezone(timedelta(hours=5, minutes=30), "IST")
MODEL_POLLUTANTS: tuple[str, ...] = ("pm25", "pm10", "no2", "so2", "o3", "co")

# Model units: µg/m³, except CO in mg/m³. Inclusive at both ends.
HOURLY_BOUNDS: Mapping[str, tuple[float, float]] = {
    "pm25": (0, 1000),
    "pm10": (0, 1000),
    "no2": (0, 500),
    "so2": (0, 500),
    "o3": (0, 500),
    "co": (0, 50),
}
MIN_VALID_HOURS = 4

_JUST_BEFORE = timedelta(microseconds=1)


class ResolvedReading(NamedTuple):
    """One archive reading already in model units (see ``core.units.resolve``)."""

    pollutant: str
    observed_at: datetime
    value: float


def hour_start(observed_at: datetime) -> datetime:
    """Return the IST start of the hour an end-labelled reading belongs to.

    A reading labelled 01:00 covers the interval ending then, so it belongs to
    00:00-01:00; one labelled 00:45 does too.

    Raises:
        ValueError: the timestamp is naive.
    """
    if observed_at.tzinfo is None or observed_at.utcoffset() is None:
        raise ValueError(f"reading timestamp needs a timezone, got {observed_at!r}")
    local = (observed_at - _JUST_BEFORE).astimezone(IST)
    return local.replace(minute=0, second=0, microsecond=0)


def daily_means(readings: Iterable[ResolvedReading], day: date) -> dict[str, float | None]:
    """Compute each model pollutant's daily mean for one IST day.

    Readings are grouped into hours by :func:`hour_start`; hours that start on
    another day are ignored. Each hour's value is the mean of its readings;
    hours outside ``HOURLY_BOUNDS`` are dropped; the daily value is the mean of
    the remaining hours when there are at least ``MIN_VALID_HOURS`` of them.

    Args:
        readings: Readings in model units, any order.
        day: The IST calendar day to aggregate.

    Returns:
        Every model pollutant mapped to its daily mean, or ``None``.

    Raises:
        ValueError: a reading has a naive timestamp.
        KeyError: a reading's pollutant is not a model pollutant.
    """
    by_hour: dict[str, dict[datetime, list[float]]] = defaultdict(lambda: defaultdict(list))
    for reading in readings:
        start = hour_start(reading.observed_at)
        if start.date() == day:
            by_hour[reading.pollutant][start].append(reading.value)

    means: dict[str, float | None] = dict.fromkeys(MODEL_POLLUTANTS)
    for pollutant, hours in by_hour.items():
        low, high = HOURLY_BOUNDS[pollutant]
        valid = [m for values in hours.values() if low <= (m := fmean(values)) <= high]
        means[pollutant] = fmean(valid) if len(valid) >= MIN_VALID_HOURS else None
    return means
