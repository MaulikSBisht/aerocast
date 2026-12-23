"""The daily forecast job (PLAN.md 4.6): window, guards, inference, persistence.

The window is built from observed rows with training's gap fill
(``core.window``), refused when a station is too sparse (D14) or the data looks
wrongly scaled (R6, ``core.guards``), and otherwise run through the model. Every
attempt that reaches a window is recorded as a ``forecast_runs`` row, a refused
one with its error code and detail (D11).
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta

from sqlalchemy.orm import Session

from aerocast.api.errors import (
    AerocastError,
    InputOutOfRangeError,
    InsufficientDataError,
    ServiceUnavailableError,
)
from aerocast.core.features import check_gaps, normalize_window
from aerocast.core.guards import check_clipping, check_scale
from aerocast.core.inference import run_inference
from aerocast.core.registry import ModelRegistry
from aerocast.core.training_fill import TrainingFill
from aerocast.core.window import LOOKBACK_DAYS, BuiltWindow, build_window, choose_window_end
from aerocast.data.repositories import (
    ForecastRecord,
    create_forecast_run,
    insert_forecasts,
    latest_observation_date,
    list_observations_between,
    list_stations,
)
from aerocast.db.models import ForecastRun, Station
from aerocast.db.session import session_scope
from aerocast.monitor.logging import get_logger
from aerocast.monitor.metrics import record_forecast_refused, record_forecast_success

_logger = get_logger(__name__)

# How far back from the newest row to look for a date most stations share.
END_SEARCH_DAYS = 14


@dataclass(frozen=True)
class ForecastOutcome:
    """One run of the job: saved and forecast, or saved as failed with its error."""

    run_id: uuid.UUID
    status: str
    model_version: str
    window_start: date
    window_end: date
    target_dates: tuple[date, ...] = ()
    inference_ms: float | None = None
    imputed_days: dict[int, int] = field(default_factory=dict)
    clipped_values: int = 0
    error: AerocastError | None = None


def check_stations(
    stations: Sequence[Station], registry: ModelRegistry, fill: TrainingFill
) -> None:
    """Require the station table, the model and the fill table to agree on the slots.

    Raises:
        ServiceUnavailableError: ids are not 0..n-1 in order, or the names
            differ from the model's ``station_order`` or the fill table's slots.
    """
    order = registry.metadata.station_order
    stored = [(station.id, station.name) for station in stations]
    if stored != list(enumerate(order)) or tuple(fill.slots) != tuple(order):
        raise ServiceUnavailableError(
            "the station table, the model's station order and the fill table disagree",
            detail={
                "stations": [name for _, name in stored],
                "model_station_order": list(order),
                "fill_slots": list(fill.slots),
            },
        )


def run_forecast_job(
    session: Session, registry: ModelRegistry, fill: TrainingFill
) -> ForecastOutcome:
    """Forecast from the latest window, recording the run either way.

    The window ends on the latest date most stations have a row for
    (``core.window.choose_window_end``), refining D6's "latest ingested day".

    Args:
        session: An open session; the caller commits, including a failed run.
        registry: The loaded model.
        fill: Training's fill table.

    Returns:
        The outcome. A refused window returns its error rather than raising,
        so the caller can commit the failed run first.

    Raises:
        ServiceUnavailableError: the stations, model and fill table disagree.
        InsufficientDataError: no date has rows for a majority of stations;
            no run is recorded, as there is no window to record.
    """
    metadata = registry.metadata
    stations = list_stations(session)
    check_stations(stations, registry, fill)

    window_end = _window_end(session, n_stations=metadata.n_stations)
    window_start = window_end - timedelta(days=metadata.window - 1)
    rows = list_observations_between(
        session, window_start - timedelta(days=LOOKBACK_DAYS), window_end
    )
    labels = {station.id: _label(station) for station in stations}

    built: BuiltWindow | None = None
    try:
        built = build_window(
            rows,
            window_end=window_end,
            window=metadata.window,
            slots=metadata.station_order,
            feature_order=registry.scaler.features,
            fill=fill,
        )
        check_gaps(
            built.imputed_days,
            window=metadata.window,
            station_labels=labels,
            last_observed=built.last_observed,
        )
        check_scale(
            rows,
            window_start=window_start,
            window_end=window_end,
            slots=metadata.station_order,
            fill=fill,
        )
        normalized = normalize_window(built.raw, registry.scaler)
        check_clipping(normalized)
    except (InsufficientDataError, InputOutOfRangeError) as error:
        return _record_failure(session, registry, error, window_start, window_end, built)

    result = run_inference(registry, normalized.array)
    run = create_forecast_run(
        session,
        model_version=metadata.version,
        window_start=window_start,
        window_end=window_end,
        status=ForecastRun.STATUS_OK,
        inference_ms=result.inference_ms,
        imputed_days=built.imputed_days,
    )
    records = [
        ForecastRecord(
            station_id=forecast.station_id,
            target_date=window_end + timedelta(days=point.horizon_day),
            predicted_aqi=point.predicted_aqi,
            aqi_band=point.aqi_band,
        )
        for forecast in result.stations
        for point in forecast.points
    ]
    insert_forecasts(session, run.id, records)
    _logger.info(
        "forecast_run_saved",
        run_id=str(run.id),
        window_end=window_end.isoformat(),
        rows=len(records),
        clipped_values=normalized.clipped,
    )
    return ForecastOutcome(
        run_id=run.id,
        status=ForecastRun.STATUS_OK,
        model_version=metadata.version,
        window_start=window_start,
        window_end=window_end,
        target_dates=tuple(sorted({record.target_date for record in records})),
        inference_ms=result.inference_ms,
        imputed_days=built.imputed_days,
        clipped_values=normalized.clipped,
    )


def forecast_now(registry: ModelRegistry, fill: TrainingFill) -> ForecastOutcome:
    """Run the job in its own transaction, committing a failed run before raising.

    Args:
        registry: The loaded model.
        fill: Training's fill table.

    Returns:
        The successful outcome.

    Raises:
        InsufficientDataError: the window is too sparse; its detail carries the
            failed run's id and the offending stations.
        InputOutOfRangeError: the guard refused the window; the detail carries
            the failed run's id.
        ServiceUnavailableError: the stations, model and fill table disagree.
    """
    with session_scope() as session:
        outcome = run_forecast_job(session, registry, fill)
    # Recorded only after the transaction commits.
    if outcome.error is not None:
        record_forecast_refused(outcome.error.code)
        raise outcome.error
    record_forecast_success(outcome.window_end)
    return outcome


def _label(station: Station) -> str:
    """Name a slot and the archive station that really feeds it (D8)."""
    return f"{station.name} ({station.archive_name}, location {station.openaq_location_id})"


def _window_end(session: Session, *, n_stations: int) -> date:
    """Return the latest date a majority of stations share, or refuse."""
    latest = latest_observation_date(session)
    if latest is None:
        raise InsufficientDataError("no observations are stored; ingest before forecasting")
    dates: dict[int, set[date]] = defaultdict(set)
    for row in list_observations_between(session, latest - timedelta(days=END_SEARCH_DAYS), latest):
        dates[row.station_id].add(row.obs_date)
    window_end = choose_window_end(dates, n_stations=n_stations)
    if window_end is None:
        raise InsufficientDataError(
            f"no day in the {END_SEARCH_DAYS} days to {latest.isoformat()} has rows for "
            "a majority of stations",
            detail={"latest_observation": latest.isoformat(), "searched_days": END_SEARCH_DAYS},
        )
    return window_end


def _record_failure(
    session: Session,
    registry: ModelRegistry,
    error: AerocastError,
    window_start: date,
    window_end: date,
    built: BuiltWindow | None,
) -> ForecastOutcome:
    """Save a refused run with its reason and attach the run id to the error."""
    imputed = {} if built is None else built.imputed_days
    run = create_forecast_run(
        session,
        model_version=registry.metadata.version,
        window_start=window_start,
        window_end=window_end,
        status=ForecastRun.STATUS_FAILED,
        failure_code=error.code,
        failure_detail=error.detail or {},
        imputed_days=imputed or None,
    )
    error.detail = {**(error.detail or {}), "run_id": str(run.id)}
    _logger.warning(
        "forecast_run_refused",
        run_id=str(run.id),
        code=error.code,
        reason=error.message,
        window_end=window_end.isoformat(),
    )
    return ForecastOutcome(
        run_id=run.id,
        status=ForecastRun.STATUS_FAILED,
        model_version=registry.metadata.version,
        window_start=window_start,
        window_end=window_end,
        imputed_days=imputed,
        error=error,
    )
