"""Every SQL statement in the service.

No other module builds queries. Callers pass a ``Session``; transaction
boundaries belong to the caller, which is normally
``aerocast.db.session.session_scope``.

Inputs are typed records rather than dicts, so a malformed value is rejected
before a statement is built.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import CursorResult, delete, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from aerocast.db.models import DriftRun, Forecast, ForecastRun, Observation, Station
from aerocast.db.session import session_scope
from aerocast.monitor.logging import get_logger

_logger = get_logger(__name__)

# Measurement columns, in the feature order the model was trained with.
MEASUREMENT_FIELDS: tuple[str, ...] = ("pm25", "pm10", "no2", "so2", "o3", "co", "aqi")


class StationRecord(BaseModel):
    """A monitoring station to insert or update."""

    model_config = ConfigDict(frozen=True)

    id: int = Field(ge=0, description="Station index in the model's station axis.")
    openaq_location_id: int = Field(ge=0)
    name: str = Field(min_length=1)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)


class ObservationRecord(BaseModel):
    """One station's measurements for one day.

    Every measurement is optional: OpenAQ returns partial days, and deciding
    what gap is acceptable is the feature builder's job, not the repository's.
    """

    model_config = ConfigDict(frozen=True)

    station_id: int = Field(ge=0)
    obs_date: date

    pm25: float | None = Field(default=None, ge=0.0)
    pm10: float | None = Field(default=None, ge=0.0)
    no2: float | None = Field(default=None, ge=0.0)
    so2: float | None = Field(default=None, ge=0.0)
    o3: float | None = Field(default=None, ge=0.0)
    co: float | None = Field(default=None, ge=0.0)
    aqi: float | None = Field(default=None, ge=0.0)

    imputed: bool = False


class ForecastRecord(BaseModel):
    """One predicted value for one station on one target date."""

    model_config = ConfigDict(frozen=True)

    station_id: int = Field(ge=0)
    target_date: date
    predicted_aqi: float = Field(ge=0.0)
    aqi_band: str = Field(min_length=1)


class DriftRecord(BaseModel):
    """One feature's drift statistics from a single comparison."""

    model_config = ConfigDict(frozen=True)

    feature: str = Field(min_length=1)
    psi: float = Field(
        ge=0.0, description="Population stability index, a sum of non-negative terms."
    )
    ks_stat: float = Field(ge=0.0, le=1.0)
    ks_pvalue: float = Field(ge=0.0, le=1.0)
    breached: bool


def check_connection(session: Session) -> bool:
    """Confirm the database answers, for the readiness probe.

    Args:
        session: An open session.

    Returns:
        ``True`` if the round trip succeeded.
    """
    return bool(session.execute(text("SELECT 1")).scalar_one() == 1)


def database_is_reachable(factory: sessionmaker[Session] | None = None) -> bool:
    """Open a session and ping, for the readiness probe.

    Args:
        factory: Session factory to use. Defaults to the process-wide one.

    Returns:
        ``True`` if the round trip succeeded. A driver-level failure is
        reported rather than raised, so readiness can answer 503 instead of
        the request erroring.
    """
    try:
        with session_scope(factory) as session:
            return check_connection(session)
    except SQLAlchemyError as exc:
        _logger.warning("database_unreachable", error=str(exc))
        return False


# --------------------------------------------------------------------------
# stations
# --------------------------------------------------------------------------


def upsert_stations(session: Session, records: Sequence[StationRecord]) -> int:
    """Insert stations, updating any that already exist.

    Args:
        session: An open session.
        records: Stations to write. An empty sequence is a no-op.

    Returns:
        The number of rows written.
    """
    if not records:
        return 0

    statement = insert(Station).values([record.model_dump() for record in records])
    statement = statement.on_conflict_do_update(
        index_elements=[Station.id],
        set_={
            "openaq_location_id": statement.excluded.openaq_location_id,
            "name": statement.excluded.name,
            "latitude": statement.excluded.latitude,
            "longitude": statement.excluded.longitude,
        },
    )
    session.execute(statement)
    return len(records)


def list_stations(session: Session) -> list[Station]:
    """Return every station, ordered by station index.

    Args:
        session: An open session.

    Returns:
        The stations, ordered by ``id``.
    """
    return list(session.scalars(select(Station).order_by(Station.id)).all())


def get_station(session: Session, station_id: int) -> Station | None:
    """Return one station.

    Args:
        session: An open session.
        station_id: The station index.

    Returns:
        The station, or ``None`` if no such index exists.
    """
    return session.get(Station, station_id)


# --------------------------------------------------------------------------
# observations
# --------------------------------------------------------------------------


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
            "imputed": statement.excluded.imputed,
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


def count_imputed_between(
    session: Session,
    start: date,
    end: date,
    *,
    station_id: int | None = None,
) -> int:
    """Count imputed observations in an inclusive date range.

    The feature builder refuses to predict when more than 3 of 30 days are
    imputed, so this is the gap check's input.

    Args:
        session: An open session.
        start: First date to include.
        end: Last date to include.
        station_id: Restrict to one station when given.

    Returns:
        The number of imputed rows.
    """
    statement = (
        select(func.count())
        .select_from(Observation)
        .where(Observation.obs_date.between(start, end), Observation.imputed.is_(True))
    )
    if station_id is not None:
        statement = statement.where(Observation.station_id == station_id)
    return session.execute(statement).scalar_one()


def latest_observation_date(session: Session) -> date | None:
    """Return the most recent observed date, for deciding what to ingest next.

    Args:
        session: An open session.

    Returns:
        The maximum ``obs_date``, or ``None`` when nothing is stored.
    """
    return session.execute(select(func.max(Observation.obs_date))).scalar_one_or_none()


# --------------------------------------------------------------------------
# forecast runs and forecasts
# --------------------------------------------------------------------------


def create_forecast_run(
    session: Session,
    *,
    model_version: str,
    window_start: date,
    window_end: date,
    status: str,
    inference_ms: float | None = None,
    generated_at: datetime | None = None,
) -> ForecastRun:
    """Record one execution of the forecast job.

    Args:
        session: An open session.
        model_version: Version of the served model.
        window_start: First date of the input window.
        window_end: Last date of the input window.
        status: ``ok`` or ``failed``; anything else violates a check constraint.
        inference_ms: Measured inference time, absent on a failed run.
        generated_at: Override the server timestamp. Used when backfilling a
            run for a past date; left unset, the database supplies ``now()``.

    Returns:
        The persisted run, flushed so its generated id is available.

    Raises:
        sqlalchemy.exc.IntegrityError: if ``status`` is not ``ok`` or ``failed``.
    """
    run = ForecastRun(
        id=uuid.uuid4(),
        model_version=model_version,
        window_start=window_start,
        window_end=window_end,
        status=status,
        inference_ms=inference_ms,
    )
    if generated_at is not None:
        run.generated_at = generated_at

    session.add(run)
    session.flush()
    return run


def insert_forecasts(session: Session, run_id: uuid.UUID, records: Sequence[ForecastRecord]) -> int:
    """Write the predictions belonging to one run.

    Args:
        session: An open session.
        run_id: The run these predictions belong to.
        records: Predictions to write. An empty sequence is a no-op.

    Returns:
        The number of rows written.

    Raises:
        sqlalchemy.exc.IntegrityError: if the run or a station does not exist.
    """
    if not records:
        return 0

    session.execute(
        insert(Forecast).values([{"run_id": run_id, **record.model_dump()} for record in records])
    )
    return len(records)


def latest_successful_run(session: Session) -> ForecastRun | None:
    """Return the most recent run that completed.

    Its id is the cache key component for ``GET /forecast``, so a new run
    invalidates cached reads structurally rather than by TTL.

    Args:
        session: An open session.

    Returns:
        The newest run with status ``ok``, or ``None`` if there is none.
    """
    statement = (
        select(ForecastRun)
        .where(ForecastRun.status == ForecastRun.STATUS_OK)
        .order_by(ForecastRun.generated_at.desc())
        .limit(1)
    )
    return session.scalars(statement).first()


def list_forecasts_for_run(
    session: Session, run_id: uuid.UUID, *, station_id: int | None = None
) -> list[Forecast]:
    """Return the predictions belonging to one run.

    Args:
        session: An open session.
        run_id: The run to read.
        station_id: Restrict to one station when given.

    Returns:
        The predictions, ordered by station then target date.
    """
    statement = select(Forecast).where(Forecast.run_id == run_id)
    if station_id is not None:
        statement = statement.where(Forecast.station_id == station_id)
    statement = statement.order_by(Forecast.station_id, Forecast.target_date)
    return list(session.scalars(statement).all())


def list_forecast_history(
    session: Session,
    start: date,
    end: date,
    *,
    station_id: int | None = None,
) -> list[Forecast]:
    """Return predictions for an inclusive range of target dates.

    Spans runs, so a caller can compare what was predicted for a date against
    what was later observed.

    Args:
        session: An open session.
        start: First target date to include.
        end: Last target date to include.
        station_id: Restrict to one station when given.

    Returns:
        The predictions, ordered by target date then station.
    """
    statement = select(Forecast).where(Forecast.target_date.between(start, end))
    if station_id is not None:
        statement = statement.where(Forecast.station_id == station_id)
    statement = statement.order_by(Forecast.target_date, Forecast.station_id)
    return list(session.scalars(statement).all())


def delete_forecast_run(session: Session, run_id: uuid.UUID) -> int:
    """Delete a run and, by cascade, its predictions.

    Args:
        session: An open session.
        run_id: The run to delete.

    Returns:
        The number of runs deleted: 1, or 0 if it did not exist.
    """
    # execute() is typed as Result; a DML statement always yields a
    # CursorResult, which is where rowcount lives.
    result = cast(
        "CursorResult[Any]", session.execute(delete(ForecastRun).where(ForecastRun.id == run_id))
    )
    return result.rowcount


# --------------------------------------------------------------------------
# drift
# --------------------------------------------------------------------------


def insert_drift_results(
    session: Session,
    *,
    model_version: str,
    records: Sequence[DriftRecord],
    run_at: datetime | None = None,
) -> int:
    """Persist one nightly drift check, one row per feature.

    Args:
        session: An open session.
        model_version: Version of the model the baseline belongs to.
        records: Per-feature results. An empty sequence is a no-op.
        run_at: Timestamp shared by every row of this check. Left unset, the
            database supplies ``now()``.

    Returns:
        The number of rows written.
    """
    if not records:
        return 0

    # Every row of one check shares a timestamp, which is how a check is
    # grouped back together on read. func.now() is the transaction clock, so
    # all rows of this insert agree.
    stamp = run_at if run_at is not None else func.now()
    session.execute(
        insert(DriftRun).values(
            [
                {
                    "id": uuid.uuid4(),
                    "run_at": stamp,
                    "model_version": model_version,
                    **record.model_dump(),
                }
                for record in records
            ]
        )
    )
    return len(records)


def latest_drift_results(session: Session) -> list[DriftRun]:
    """Return every feature's result from the most recent drift check.

    Args:
        session: An open session.

    Returns:
        The rows sharing the newest ``run_at``, ordered by feature. Empty when
        drift has never run.
    """
    newest = session.execute(select(func.max(DriftRun.run_at))).scalar_one_or_none()
    if newest is None:
        return []

    statement = select(DriftRun).where(DriftRun.run_at == newest).order_by(DriftRun.feature)
    return list(session.scalars(statement).all())
