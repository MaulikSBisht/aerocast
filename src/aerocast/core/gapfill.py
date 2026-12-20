"""Fill a daily series the way training did.

Training first ran ``s.fillna(s.interpolate(method="time", limit=3))``, which
fills the first 3 days of every missing run: linearly between the valid days
either side, or by holding the last value when no later day is valid, and not
at all before the first valid day. Whatever is still missing then took its
seasonal fill (``preprocess.py`` l. 250-257). Serving uses training's own fill
table for that second step. See ``docs/specs/serving-fidelity.md`` §6.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise

SHORT_GAP = 3


@dataclass(frozen=True)
class FilledSeries:
    """A complete series and, per day, whether the value was filled."""

    values: tuple[float, ...]
    filled: tuple[bool, ...]


def fill_series(
    values: Sequence[float | None],
    days: Sequence[date],
    table: Callable[[date], float],
) -> FilledSeries:
    """Fill the missing days of one station-pollutant series.

    Args:
        values: Observed daily values, ``None`` where missing, oldest first.
        days: The consecutive calendar days the values belong to.
        table: Training's fill value for a day (``TrainingFill.value`` bound to
            a station and pollutant).

    Returns:
        The series with no gaps, and which days were filled.

    Raises:
        ValueError: ``days`` is not consecutive or not as long as ``values``.
    """
    if len(days) != len(values) or any(
        later - earlier != timedelta(days=1) for earlier, later in pairwise(days)
    ):
        raise ValueError("days must be consecutive and match values one to one")

    out: list[float | None] = list(values)
    n = len(values)
    i = 0
    while i < n:
        if values[i] is not None:
            i += 1
            continue
        run_end = i
        while run_end < n and values[run_end] is None:
            run_end += 1
        before = values[i - 1] if i > 0 else None
        after = values[run_end] if run_end < n else None
        if before is not None:
            span = run_end - i + 1
            for k in range(i, min(i + SHORT_GAP, run_end)):
                step = k - i + 1
                out[k] = before if after is None else before + (after - before) * step / span
        i = run_end

    filled = tuple(v is None for v in values)
    complete = tuple(table(day) if v is None else v for v, day in zip(out, days, strict=True))
    return FilledSeries(values=complete, filled=filled)
