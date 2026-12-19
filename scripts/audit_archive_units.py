"""Record how the archive labels pollutant units over time, per sensor.

For each training location ID in ``station_candidates.json``, two days per
month (the 5th and 20th) are fetched from 2019-01 to the newest month the lag
allows. Per month, sensor and unit label it records the count, median and p99,
then lists every month where a pollutant's set of unit labels changes, with
the medians either side. The output is the evidence for the unit rules in
``aerocast.core.units``.

Usage: ``python scripts/audit_archive_units.py --output docs/data/archive_units.md``
(add ``--daily START END`` to audit every day of a range instead).
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict

# The package is not installed into the environment, so a direct run needs src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from discover_stations import ARCHIVE_URL, CANDIDATES_FILE, LAG_DAYS, clean_name, load_slots

from aerocast.api.errors import UpstreamError
from aerocast.data.openaq import IST, ArchiveClient, LocationDay

FIRST_MONTH = (2019, 1)
SAMPLE_DAYS = (5, 20)


class UnitStat(BaseModel):
    """One pollutant's values from one sensor under one unit label in one month."""

    model_config = ConfigDict(frozen=True)

    location_id: int
    month: str
    pollutant: str
    sensor_id: int
    unit: str
    n: int
    median: float
    p99: float


class MonthAudit(BaseModel):
    """What the sampled days of one month showed for one location."""

    model_config = ConfigDict(frozen=True)

    location_id: int
    month: str
    missing: bool = False
    name: str | None = None
    errors: tuple[str, ...] = ()
    stats: tuple[UnitStat, ...] = ()


class Switch(BaseModel):
    """A change in a pollutant's unit labels between two consecutive sampled months."""

    model_config = ConfigDict(frozen=True)

    location_id: int
    pollutant: str
    before_month: str
    after_month: str
    before: dict[str, float]
    after: dict[str, float]


def sample_days(year: int, month: int) -> tuple[date, date]:
    """Return the two sampled days of a month."""
    return date(year, month, SAMPLE_DAYS[0]), date(year, month, SAMPLE_DAYS[1])


def months_between(start: date, end: date) -> list[tuple[int, int]]:
    """List every (year, month) from ``start``'s month to ``end``'s, inclusive."""
    months: list[tuple[int, int]] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def _p99(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(0.99 * len(ordered)) - 1))]


def summarize(location_id: int, month: str, days: Sequence[LocationDay]) -> tuple[UnitStat, ...]:
    """Group a month's readings by pollutant, sensor and unit label."""
    groups: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for day in days:
        for reading in day.readings:
            groups[(reading.parameter, reading.sensor_id, reading.units)].append(reading.value)
    return tuple(
        UnitStat(
            location_id=location_id,
            month=month,
            pollutant=pollutant,
            sensor_id=sensor_id,
            unit=unit,
            n=len(values),
            median=statistics.median(values),
            p99=_p99(values),
        )
        for (pollutant, sensor_id, unit), values in sorted(groups.items())
    )


def _audit_period(
    client: ArchiveClient, location_id: int, label: str, days: Sequence[date]
) -> MonthAudit:
    """Fetch the given days and summarise them under one label."""
    fetched_days: list[LocationDay] = []
    errors: list[str] = []
    for day in days:
        try:
            fetched = client.fetch_day(location_id, day)
        except UpstreamError:
            errors.append(day.isoformat())
            continue
        if fetched is not None:
            fetched_days.append(fetched)
    return MonthAudit(
        location_id=location_id,
        month=label,
        missing=not fetched_days,
        name=clean_name(fetched_days[-1].name) if fetched_days else None,
        errors=tuple(errors),
        stats=summarize(location_id, label, fetched_days),
    )


def audit_location(
    client: ArchiveClient, location_id: int, months: Sequence[tuple[int, int]]
) -> list[MonthAudit]:
    """Fetch the sampled days of every month for one location.

    Args:
        client: Archive client.
        location_id: OpenAQ location ID.
        months: (year, month) pairs to sample.

    Returns:
        One audit per month. A month whose sampled days all lack a usable file
        is marked missing; a day that fails to download or parse is listed in
        ``errors`` instead of stopping the audit.
    """
    return [
        _audit_period(client, location_id, f"{year}-{month:02d}", sample_days(year, month))
        for year, month in months
    ]


def audit_days(client: ArchiveClient, location_id: int, days: Sequence[date]) -> list[MonthAudit]:
    """Audit every given day on its own, labelled by its ISO date.

    Used where monthly sampling is too coarse to see when a label switched.

    Args:
        client: Archive client.
        location_id: OpenAQ location ID.
        days: Days to fetch.

    Returns:
        One audit per day, with the same rules as :func:`audit_location`.
    """
    return [_audit_period(client, location_id, day.isoformat(), [day]) for day in days]


def _medians_by_unit(stats: Sequence[UnitStat], pollutant: str) -> dict[str, float]:
    by_unit: dict[str, list[float]] = defaultdict(list)
    for stat in stats:
        if stat.pollutant == pollutant:
            by_unit[stat.unit].append(stat.median)
    return {unit: statistics.median(values) for unit, values in sorted(by_unit.items())}


def find_switches(months: Sequence[MonthAudit]) -> list[Switch]:
    """List each change in a pollutant's unit labels between consecutive sampled months.

    Missing months are skipped, so a gap is not mistaken for a switch.
    """
    present = [month for month in months if not month.missing]
    pollutants = sorted({stat.pollutant for month in present for stat in month.stats})
    switches: list[Switch] = []
    for pollutant in pollutants:
        previous: MonthAudit | None = None
        for month in present:
            current = _medians_by_unit(month.stats, pollutant)
            if not current:
                continue
            if previous is not None:
                before = _medians_by_unit(previous.stats, pollutant)
                if set(before) != set(current):
                    switches.append(
                        Switch(
                            location_id=month.location_id,
                            pollutant=pollutant,
                            before_month=previous.month,
                            after_month=month.month,
                            before=before,
                            after=current,
                        )
                    )
            previous = month
    return switches


def _runs(months: Sequence[MonthAudit]) -> list[tuple[str, int, str, list[UnitStat]]]:
    """Group consecutive sampled months with the same pollutant, sensor and unit."""
    runs: list[tuple[str, int, str, list[UnitStat]]] = []
    open_runs: dict[tuple[str, int, str], list[UnitStat]] = {}
    for month in months:
        if month.missing:
            continue
        seen = set()
        for stat in month.stats:
            key = (stat.pollutant, stat.sensor_id, stat.unit)
            seen.add(key)
            if key not in open_runs:
                open_runs[key] = []
                runs.append((stat.pollutant, stat.sensor_id, stat.unit, open_runs[key]))
            open_runs[key].append(stat)
        for key in [key for key in open_runs if key not in seen]:
            del open_runs[key]
    return sorted(runs, key=lambda run: (run[0], run[3][0].month, run[1], run[2]))


def _fmt(value: float) -> str:
    return f"{value:.3g}"


def render(names: dict[int, str], audits: dict[int, list[MonthAudit]]) -> str:
    """Render the unit history of every location as markdown."""
    lines = [
        "# Archive unit history",
        "",
        "Generated by `scripts/audit_archive_units.py`. Two days per month (the 5th and 20th)",
        "per training location ID. A run is consecutive sampled months with the same",
        "pollutant, sensor and unit label; its median is the median of the monthly medians.",
        "",
    ]
    for location_id, months in audits.items():
        lines += [f"## {location_id} {names.get(location_id, '')}".rstrip(), ""]
        lines += [
            "| Pollutant | Sensor | Unit | First month | Last month | Months | Median | Max p99 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for pollutant, sensor_id, unit, stats in _runs(months):
            median = statistics.median(stat.median for stat in stats)
            lines.append(
                f"| {pollutant} | {sensor_id} | {unit} | {stats[0].month} | {stats[-1].month} "
                f"| {len(stats)} | {_fmt(median)} | {_fmt(max(stat.p99 for stat in stats))} |"
            )
        switches = find_switches(months)
        lines += ["", "Label switches:", ""]
        if switches:
            lines += ["| Pollutant | Months | Before | After |", "|---|---|---|---|"]
            for switch in switches:
                before = ", ".join(f"{u} {_fmt(m)}" for u, m in switch.before.items())
                after = ", ".join(f"{u} {_fmt(m)}" for u, m in switch.after.items())
                lines.append(
                    f"| {switch.pollutant} | {switch.before_month} → {switch.after_month} "
                    f"| {before} | {after} |"
                )
        else:
            lines.append("None.")
        missing = [month.month for month in months if month.missing]
        errors = [day for month in months for day in month.errors]
        lines += ["", f"Missing months: {', '.join(missing) or 'none'}"]
        if errors:
            lines.append(f"Days that failed to download or parse: {', '.join(errors)}")
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Audit every training location ID and write the markdown report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=ARCHIVE_URL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--daily",
        nargs=2,
        type=date.fromisoformat,
        metavar=("START", "END"),
        help="audit every day from START to END instead of sampling months",
    )
    args = parser.parse_args(argv)

    newest = datetime.now(IST).date() - timedelta(days=LAG_DAYS)
    audits: dict[int, list[MonthAudit]] = {}
    with httpx.Client() as http:
        client = ArchiveClient(http, base_url=args.base_url)
        for slot in load_slots(CANDIDATES_FILE):
            if args.daily:
                start, end = args.daily
                days = [start + timedelta(days=n) for n in range((end - start).days + 1)]
                audits[slot.training_id] = audit_days(client, slot.training_id, days)
            else:
                months = months_between(date(*FIRST_MONTH, 1), newest)
                audits[slot.training_id] = audit_location(client, slot.training_id, months)
    names = {
        location_id: name
        for location_id, audit in audits.items()
        if (name := next((m.name for m in reversed(audit) if m.name), None))
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(names, audits), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
