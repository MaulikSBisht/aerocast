"""Turn archive files into observed daily rows (PLAN.md 4.4c).

For each station and day the location's archive file is downloaded, every
reading is expressed in model units (``core.units.resolve``), daily means are
built as training built them (``core.daily``), and training's AQI is computed
from the observed means (``core.aqi.training_aqi``). Only observed values are
stored: CO is kept as measured at every station, and gap filling happens when
the forecast window is built (``docs/specs/serving-fidelity.md`` §5-§6).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta

import httpx
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from aerocast.api.errors import ValidationFailedError
from aerocast.config import Settings
from aerocast.core.aqi import training_aqi
from aerocast.core.daily import ResolvedReading, daily_means
from aerocast.core.units import resolve
from aerocast.data.openaq import ArchiveClient, LocationDay
from aerocast.data.repositories import ObservationRecord, list_stations, upsert_observations
from aerocast.db.session import session_scope
from aerocast.monitor.logging import get_logger
from aerocast.monitor.metrics import record_ingest_success

_logger = get_logger(__name__)


@dataclass(frozen=True)
class DayResult:
    """One station-day's observed row and the readings no unit rule accepted."""

    record: ObservationRecord
    unresolved: Mapping[str, int] = field(default_factory=dict)


class StationDay(BaseModel):
    """A station and a day, used to report archive files that do not exist."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    station_id: int = Field(ge=0)
    day: date


class IngestReport(BaseModel):
    """What one ingest run wrote and what it could not find."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: date
    end: date
    rows_upserted: int = Field(ge=0)
    days_without_file: list[StationDay]
    unresolved_readings: dict[str, int]


def build_record(station_id: int, day: date, location_day: LocationDay) -> DayResult:
    """Reduce one archive file to one station's observed daily values.

    Args:
        station_id: Model slot the file belongs to.
        day: IST day the file covers.
        location_day: The parsed archive file.

    Returns:
        The observed row (``None`` for every value without four valid hours)
        and, per pollutant, how many readings no unit rule accepted.
    """
    resolved: list[ResolvedReading] = []
    unresolved: Counter[str] = Counter()
    for reading in location_day.readings:
        result = resolve(reading.parameter, reading.value, reading.units)
        if result.value is None:
            unresolved[reading.parameter] += 1
        else:
            resolved.append(ResolvedReading(reading.parameter, reading.observed_at, result.value))

    means = daily_means(resolved, day)
    record = ObservationRecord(
        station_id=station_id, obs_date=day, aqi=training_aqi(means), **means
    )
    if unresolved:
        _logger.debug(
            "unresolved_readings",
            station_id=station_id,
            day=day.isoformat(),
            rule_id="unresolved",
            counts=dict(unresolved),
        )
    return DayResult(record=record, unresolved=dict(unresolved))


def ingest_range(
    session: Session,
    client: ArchiveClient,
    start: date,
    end: date,
    *,
    max_days: int,
) -> IngestReport:
    """Download, aggregate and upsert every station's days in an inclusive range.

    Every file is fetched before anything is written, so a download failure
    leaves the database untouched; the caller owns the transaction. A day with
    no archive file writes no row, so it can never replace a real one. Running
    the same range again rewrites the same rows.

    Args:
        session: An open session; the caller commits.
        client: Archive client.
        start: First IST day to ingest.
        end: Last IST day to ingest.
        max_days: Widest range accepted, in days.

    Returns:
        Rows written, days without a file, and unresolved reading counts.

    Raises:
        ValidationFailedError: ``start`` is after ``end`` or the range is wider
            than ``max_days``; checked before any download.
        UpstreamError: a file keeps failing to download or cannot be parsed.
    """
    span = (end - start).days + 1
    if span < 1:
        raise ValidationFailedError(
            "start_date must not be after end_date",
            detail={"start_date": start.isoformat(), "end_date": end.isoformat()},
        )
    if span > max_days:
        raise ValidationFailedError(
            "date range is too wide", detail={"days": span, "max_days": max_days}
        )

    days = [start + timedelta(days=offset) for offset in range(span)]
    records: list[ObservationRecord] = []
    missing: list[StationDay] = []
    unresolved: Counter[str] = Counter()
    for station in list_stations(session):
        for day in days:
            location_day = client.fetch_day(station.openaq_location_id, day)
            if location_day is None:
                missing.append(StationDay(station_id=station.id, day=day))
                continue
            result = build_record(station.id, day, location_day)
            records.append(result.record)
            unresolved.update(result.unresolved)

    written = upsert_observations(session, records)
    _logger.info(
        "ingest_complete",
        start=start.isoformat(),
        end=end.isoformat(),
        rows_upserted=written,
        days_without_file=len(missing),
        unresolved_readings=dict(unresolved),
    )
    return IngestReport(
        start=start,
        end=end,
        rows_upserted=written,
        days_without_file=missing,
        unresolved_readings=dict(sorted(unresolved.items())),
    )


def ingest_days(start: date, end: date, *, settings: Settings) -> IngestReport:
    """Ingest a date range in its own transaction, for callers without a session.

    Opens an HTTP client for the archive and a session scope that commits on
    success and rolls back on any error, then runs :func:`ingest_range`.

    Args:
        start: First IST day to ingest.
        end: Last IST day to ingest.
        settings: Supplies the archive URL and the widest range accepted.

    Returns:
        The report of :func:`ingest_range`.

    Raises:
        ValidationFailedError: the range is reversed or too wide.
        UpstreamError: the archive keeps failing or sends an unreadable file.
    """
    with httpx.Client() as http, session_scope() as session:
        client = ArchiveClient(http, base_url=str(settings.openaq_archive_url))
        report = ingest_range(session, client, start, end, max_days=settings.ingest_max_days)
    # Recorded only after the transaction commits.
    record_ingest_success(report.unresolved_readings)
    return report
