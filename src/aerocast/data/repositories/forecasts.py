"""Forecast run and forecast reads and writes."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import CursorResult, delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from aerocast.db.models import Forecast, ForecastRun


class ForecastRecord(BaseModel):
    """One predicted value for one station on one target date."""

    model_config = ConfigDict(frozen=True)

    station_id: int = Field(ge=0)
    target_date: date
    predicted_aqi: float = Field(ge=0.0)
    aqi_band: str = Field(min_length=1)


def create_forecast_run(
    session: Session,
    *,
    model_version: str,
    window_start: date,
    window_end: date,
    status: str,
    inference_ms: float | None = None,
    generated_at: datetime | None = None,
    failure_code: str | None = None,
    failure_detail: Mapping[str, Any] | None = None,
    imputed_days: Mapping[int, int] | None = None,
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
        failure_code: Error code of a failed run; required exactly when
            ``status`` is ``failed``.
        failure_detail: The failed run's error detail, JSON-serialisable.
        imputed_days: Imputed days per station id in the window.

    Returns:
        The persisted run, flushed so its generated id is available.

    Raises:
        sqlalchemy.exc.IntegrityError: if ``status`` is not ``ok`` or ``failed``,
            or ``failure_code`` is absent on a failed run or set on an ok one.
    """
    run = ForecastRun(
        id=uuid.uuid4(),
        model_version=model_version,
        window_start=window_start,
        window_end=window_end,
        status=status,
        inference_ms=inference_ms,
        failure_code=failure_code,
        failure_detail=None if failure_detail is None else dict(failure_detail),
        imputed_days=None
        if imputed_days is None
        else {str(station): count for station, count in sorted(imputed_days.items())},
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


def list_forecast_history_with_runs(
    session: Session,
    start: date,
    end: date,
    *,
    station_id: int | None = None,
) -> list[tuple[Forecast, ForecastRun]]:
    """Return predictions for a range of target dates, each with its run.

    No dedupe: a target date predicted by several runs appears once per run, so
    a caller can score every lead time.

    Args:
        session: An open session.
        start: First target date to include.
        end: Last target date to include.
        station_id: Restrict to one station when given.

    Returns:
        ``(forecast, run)`` pairs, ordered by target date, station, then the
        run's generation time.
    """
    statement = (
        select(Forecast, ForecastRun)
        .join(ForecastRun, Forecast.run_id == ForecastRun.id)
        .where(Forecast.target_date.between(start, end))
    )
    if station_id is not None:
        statement = statement.where(Forecast.station_id == station_id)
    statement = statement.order_by(
        Forecast.target_date, Forecast.station_id, ForecastRun.generated_at
    )
    return [(forecast, run) for forecast, run in session.execute(statement).all()]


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
