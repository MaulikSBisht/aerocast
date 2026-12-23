"""Observation reads and writes."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from aerocast.db.models import Observation

# Measurement columns, in the feature order the model was trained with.
MEASUREMENT_FIELDS: tuple[str, ...] = ("pm25", "pm10", "no2", "so2", "o3", "co", "aqi")


class ObservationRecord(BaseModel):
    """One station's measurements for one day.

    Every measurement is optional and observed: a missing value stays ``None``.
    Gap filling happens when the forecast window is built (PLAN.md 4.4), never here.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    station_id: int = Field(ge=0)
    obs_date: date

    pm25: float | None = Field(default=None, ge=0.0)
    pm10: float | None = Field(default=None, ge=0.0)
    no2: float | None = Field(default=None, ge=0.0)
    so2: float | None = Field(default=None, ge=0.0)
    o3: float | None = Field(default=None, ge=0.0)
    co: float | None = Field(default=None, ge=0.0)
    aqi: float | None = Field(default=None, ge=0.0)


def upsert_observations(session: Session, records: Sequence[ObservationRecord]) -> int:
    """Insert observations, replacing any already stored for the same day.

    Idempotent: replaying a range rewrites the same rows. The update is a whole
    row replacement, so a backfill that corrects a day wins over the original
    ingest rather than merging with it.

    Args:
        session: An open session.
        records: Observations to write. An empty sequence is a no-op.

    Returns:
        The number of rows written.

    Raises:
        sqlalchemy.exc.IntegrityError: if a record names an unknown station.
    """
    if not records:
        return 0

    statement = insert(Observation).values([record.model_dump() for record in records])
    statement = statement.on_conflict_do_update(
        index_elements=[Observation.station_id, Observation.obs_date],
        set_={
            **{field: getattr(statement.excluded, field) for field in MEASUREMENT_FIELDS},
            "ingested_at": func.now(),
        },
    )
    session.execute(statement)
    return len(records)


def list_observations_between(
    session: Session,
    start: date,
    end: date,
    *,
    station_id: int | None = None,
) -> list[Observation]:
    """Return observations in an inclusive date range.

    Args:
        session: An open session.
        start: First date to include.
        end: Last date to include.
        station_id: Restrict to one station when given.

    Returns:
        The observations, ordered by station then date, which is the order the
        feature builder assembles its window in.
    """
    statement = select(Observation).where(Observation.obs_date.between(start, end))
    if station_id is not None:
        statement = statement.where(Observation.station_id == station_id)
    statement = statement.order_by(Observation.station_id, Observation.obs_date)
    return list(session.scalars(statement).all())


def latest_observation_date(session: Session) -> date | None:
    """Return the most recent observed date, for deciding what to ingest next.

    Args:
        session: An open session.

    Returns:
        The maximum ``obs_date``, or ``None`` when nothing is stored.
    """
    return session.execute(select(func.max(Observation.obs_date))).scalar_one_or_none()


def latest_ingested_at(session: Session) -> datetime | None:
    """Return when an observation row was last written, for the freshness gauge.

    Every upsert refreshes ``ingested_at``, so this is the last ingest that
    wrote anything.

    Args:
        session: An open session.

    Returns:
        The maximum ``ingested_at``, or ``None`` when nothing is stored.
    """
    return session.execute(select(func.max(Observation.ingested_at))).scalar_one_or_none()


def observed_aqi_between(
    session: Session,
    start: date,
    end: date,
    *,
    station_id: int | None = None,
) -> dict[tuple[int, date], float | None]:
    """Return the observed AQI of every stored station-day in a range.

    The stored AQI is computed from observed daily means only (PLAN.md 4.4c),
    so it is the value forecasts are scored against (D13).

    Args:
        session: An open session.
        start: First date to include.
        end: Last date to include.
        station_id: Restrict to one station when given.

    Returns:
        ``(station_id, date)`` mapped to the AQI, ``None`` when the day has a
        row but no AQI. Days without a row are absent.
    """
    statement = select(Observation.station_id, Observation.obs_date, Observation.aqi).where(
        Observation.obs_date.between(start, end)
    )
    if station_id is not None:
        statement = statement.where(Observation.station_id == station_id)
    return {(row.station_id, row.obs_date): row.aqi for row in session.execute(statement)}
