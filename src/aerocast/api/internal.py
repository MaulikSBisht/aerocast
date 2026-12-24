"""Internal routes, called by the daily job with a shared bearer token (spec §5).

Like ``routes``, this module calls ``core`` and ``data`` only and never imports
SQLAlchemy. Routes are plain ``def``: their work is blocking network and
database I/O, which FastAPI runs in its threadpool.
"""

from __future__ import annotations

import hmac
from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Header, status

from aerocast.api.dependencies import today_ist_dependency
from aerocast.api.errors import UnauthorizedError, ValidationFailedError
from aerocast.api.schemas import (
    DriftRunResponse,
    FeatureDriftResponse,
    ForecastRunResponse,
    IngestRequest,
    IngestResponse,
    StationDayResponse,
)
from aerocast.config import Settings, get_settings
from aerocast.core.registry import ModelRegistry, get_registry
from aerocast.core.training_fill import TrainingFill, get_training_fill
from aerocast.data.drift_job import drift_now
from aerocast.data.forecast_job import forecast_now
from aerocast.data.ingest import ingest_days

# A default ingest re-reads this many days, so a file published late is picked up.
DEFAULT_SPAN_DAYS = 7
_SCHEME = "bearer"


def require_internal_token(authorization: Annotated[str | None, Header()] = None) -> None:
    """Admit a request only with ``Authorization: Bearer <INTERNAL_TOKEN>``.

    The comparison runs in constant time, and the token is never logged.

    Raises:
        UnauthorizedError: the header is missing, not a bearer token, or wrong.
    """
    scheme, _, token = (authorization or "").partition(" ")
    expected = get_settings().internal_token.get_secret_value()
    if scheme.lower() != _SCHEME or not token.strip():
        raise UnauthorizedError("a bearer token is required")
    if not hmac.compare_digest(token.strip().encode("utf-8"), expected.encode("utf-8")):
        raise UnauthorizedError("the bearer token is not valid")


def resolve_range(
    start: date | None, end: date | None, *, today: date, lag_days: int
) -> tuple[date, date]:
    """Fill in an ingest request's missing dates.

    With no end, the range ends ``lag_days`` before ``today``; with no start, it
    starts 6 days before the end (a 7-day lookback). A reversed or too-wide
    range is rejected later, by ``data.ingest.ingest_range``.

    Args:
        start: Requested first day, if any.
        end: Requested last day, if any.
        today: Today's IST date.
        lag_days: The archive's publication lag in days.

    Returns:
        The first and last day to ingest.

    Raises:
        ValidationFailedError: ``end`` is today or later; the archive cannot
            have it yet.
    """
    if end is not None and end >= today:
        raise ValidationFailedError(
            "end_date must be before today (IST)",
            detail={"end_date": end.isoformat(), "today_ist": today.isoformat()},
        )
    last = end if end is not None else today - timedelta(days=lag_days)
    first = start if start is not None else last - timedelta(days=DEFAULT_SPAN_DAYS - 1)
    return first, last


router = APIRouter(
    prefix="/internal", tags=["internal"], dependencies=[Depends(require_internal_token)]
)


@router.post("/ingest", response_model=IngestResponse, summary="Ingest archive days")
def ingest(
    today: Annotated[date, Depends(today_ist_dependency)],
    settings: Annotated[Settings, Depends(get_settings)],
    request: IngestRequest | None = None,
) -> IngestResponse:
    """Download, aggregate and upsert observations for a date range.

    Idempotent: replaying a range rewrites the same rows. With no body, the 7
    days ending ``INGEST_LAG_DAYS`` before today (IST) are ingested.

    Raises:
        ValidationFailedError: the range ends today or later, is reversed, or
            is wider than ``INGEST_MAX_DAYS`` (422).
        UpstreamError: the archive keeps failing (502).
    """
    body = request or IngestRequest()
    start, end = resolve_range(
        body.start_date, body.end_date, today=today, lag_days=settings.ingest_lag_days
    )
    report = ingest_days(start, end, settings=settings)
    return IngestResponse(
        start_date=report.start,
        end_date=report.end,
        rows_upserted=report.rows_upserted,
        days_without_file=[
            StationDayResponse(station_id=item.station_id, day=item.day)
            for item in report.days_without_file
        ],
        unresolved_readings=report.unresolved_readings,
    )


@router.post(
    "/forecast",
    response_model=ForecastRunResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Run the daily forecast",
)
def forecast(
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    fill: Annotated[TrainingFill, Depends(get_training_fill)],
) -> ForecastRunResponse:
    """Forecast from the latest 30-day window and save the run.

    A refused window is still saved, as a failed run, before the error returns.

    Raises:
        InsufficientDataError: no usable window, or a station has more than 3
            imputed days (422; the detail names it and the failed run's id).
        InputOutOfRangeError: the input guard refused the window (422).
        ServiceUnavailableError: the stations, model and fill table disagree (503).
    """
    outcome = forecast_now(registry, fill)
    return ForecastRunResponse(
        run_id=str(outcome.run_id),
        status=outcome.status,
        model_version=outcome.model_version,
        window_start=outcome.window_start,
        window_end=outcome.window_end,
        target_dates=list(outcome.target_dates),
        inference_ms=outcome.inference_ms,
        imputed_days={str(station): count for station, count in outcome.imputed_days.items()},
        clipped_values=outcome.clipped_values,
    )


@router.post("/drift", response_model=DriftRunResponse, summary="Run the drift check")
def drift(registry: Annotated[ModelRegistry, Depends(get_registry)]) -> DriftRunResponse:
    """Compare recent observations with the training baseline and save the verdicts.

    One row per feature is stored, and the drift gauges are set.

    Raises:
        InsufficientDataError: no observations are stored (422).
    """
    outcome = drift_now(registry)
    return DriftRunResponse(
        run_at=outcome.run_at,
        model_version=outcome.model_version,
        window_end=outcome.window_end,
        results=[
            FeatureDriftResponse(
                feature=result.feature,
                z_30d=result.z_30d,
                z_7d=result.z_7d,
                psi=result.psi,
                psi_counted=result.psi_counted,
                n_observations=result.n_observations,
                psi_observations=result.psi_observations,
                ks_stat=result.ks_stat,
                ks_pvalue=result.ks_pvalue,
                breached=result.breached,
                reason=result.reason,
            )
            for result in outcome.results
        ],
    )
