"""Public HTTP routes.

This module calls ``core`` and ``data`` only. It never imports SQLAlchemy,
redis or onnxruntime, so the transport layer stays free of storage and runtime
concerns.
"""

from __future__ import annotations

from http import HTTPStatus

import numpy as np
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, Response

from aerocast import __version__
from aerocast.api.dependencies import enforce_predict_rate_limit
from aerocast.api.schemas import (
    ForecastPointResponse,
    HealthResponse,
    InputSchemaResponse,
    KnownLimitationResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
    StationForecastResponse,
)
from aerocast.config import Settings, get_settings
from aerocast.core.features import normalize_window, validate_raw_window
from aerocast.core.inference import run_inference
from aerocast.core.known_limitations import get_known_limitations
from aerocast.core.registry import get_registry, model_is_loaded
from aerocast.data.cache import cache_is_reachable
from aerocast.data.repositories import database_is_reachable
from aerocast.monitor.metrics import render

router = APIRouter(tags=["public"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health() -> HealthResponse:
    """Report that the process is up.

    Performs no dependency checks by design: a liveness probe that fails when
    a dependency is down gets a working process restarted for no reason.

    Returns:
        The liveness payload.
    """
    settings: Settings = get_settings()
    return HealthResponse(
        status="ok",
        service=settings.service_name,
        version=__version__,
        environment=settings.environment,
    )


@router.get("/ready", response_model=ReadyResponse, summary="Readiness probe")
async def ready() -> JSONResponse:
    """Report whether every dependency this service needs is answering.

    Checks the model, Postgres and Redis. Returns 503 if any is down, so a
    sleeping free-tier dependency shows up as not-ready rather than as a crash.

    Returns:
        The readiness payload, at 200 when ready and 503 when not.
    """
    checks = {
        "model": model_is_loaded(),
        "database": database_is_reachable(),
        "cache": cache_is_reachable(),
    }
    everything_up = all(checks.values())
    payload = ReadyResponse(status="ready" if everything_up else "not_ready", checks=checks)
    return JSONResponse(
        status_code=HTTPStatus.OK if everything_up else HTTPStatus.SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )


@router.get("/model-info", response_model=ModelInfoResponse, summary="Served model")
async def model_info() -> ModelInfoResponse:
    """Describe the model currently being served.

    Returns:
        Version, checksum, opset, dimensions, signature, published metrics
        and known limitations.

    Raises:
        ModelLoadError: if the bundle cannot be loaded, surfaced as 503.
    """
    metadata = get_registry().metadata
    schema = metadata.input_schema
    return ModelInfoResponse(
        version=metadata.version,
        checksum=metadata.checksum,
        opset=metadata.opset,
        window=metadata.window,
        horizon=metadata.horizon,
        n_stations=metadata.n_stations,
        n_features=metadata.n_features,
        station_order=list(metadata.station_order),
        input_schema=InputSchemaResponse(
            input_names=list(schema.input_names),
            output_names=list(schema.output_names),
            input_shape_x=list(schema.input_shape_x),
            input_shape_A0=list(schema.input_shape_a0),
            output_shape=list(schema.output_shape),
        ),
        published_metrics=metadata.published_metrics,
        known_limitations=[
            KnownLimitationResponse(code=item.code, title=item.title, text=item.text)
            for item in get_known_limitations()
        ],
    )


@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Forecast from a window",
    dependencies=[Depends(enforce_predict_rate_limit)],
)
async def predict(request: PredictRequest) -> PredictResponse:
    """Run the model over a caller-supplied observation window.

    The window is validated strictly before it reaches the graph: exact shape,
    all values finite, and every feature inside its plausible range, with the
    offending index named on rejection.

    Args:
        request: The window, in raw physical units.

    Returns:
        A banded forecast per station.

    Raises:
        ValidationFailedError: if the window is the wrong shape, contains a
            non-finite value, or has an implausible reading. Surfaced as 422.
        ModelLoadError: if the bundle cannot be loaded, surfaced as 503.
        RateLimitedError: the caller's per-minute limit is spent, surfaced as
            429 with ``Retry-After`` (raised by the route's dependency).
    """
    registry = get_registry()

    # Shape is authoritative from the model, not from this module.
    raw = np.asarray(request.window, dtype=np.float32)[np.newaxis, ...]
    validate_raw_window(raw, feature_order=registry.scaler.features)

    normalized = normalize_window(raw, registry.scaler)
    result = run_inference(registry, normalized.array)

    return PredictResponse(
        model_version=registry.metadata.version,
        inference_ms=result.inference_ms,
        clipped_values=normalized.clipped,
        stations=[
            StationForecastResponse(
                station_id=station.station_id,
                station_name=station.station_name,
                points=[
                    ForecastPointResponse(
                        horizon_day=point.horizon_day,
                        predicted_aqi=point.predicted_aqi,
                        aqi_band=point.aqi_band,
                    )
                    for point in station.points
                ],
            )
            for station in result.stations
        ],
    )


@router.get("/metrics", summary="Prometheus metrics", response_class=Response)
def metrics() -> Response:
    """Expose every metric in the Prometheus text format (spec §7).

    Returns:
        The exposition, with Prometheus's content type.
    """
    body, content_type = render()
    return Response(content=body, media_type=content_type)
