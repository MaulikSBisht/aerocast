"""Application factory and ASGI entry point."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from aerocast import __version__
from aerocast.api.forecasts import router as forecast_router
from aerocast.api.internal import router as internal_router
from aerocast.api.middleware import RequestContextMiddleware, register_exception_handlers
from aerocast.api.routes import router as public_router
from aerocast.config import Settings, get_settings
from aerocast.core.registry import get_registry, model_is_loaded
from aerocast.data.freshness import seed_drift_gauges, seed_freshness_gauges
from aerocast.monitor.logging import configure_logging, get_logger
from aerocast.monitor.metrics import set_model_info

_logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Publish model info, seed the freshness and drift gauges, and log startup and shutdown.

    Args:
        app: The application being started.

    Yields:
        Control for the lifetime of the server.
    """
    settings: Settings = get_settings()
    _publish_model_info()
    # Bounded by the database connect timeout; a down database is logged, not fatal.
    await asyncio.to_thread(seed_freshness_gauges)
    await asyncio.to_thread(seed_drift_gauges)
    _logger.info(
        "service_started",
        service=settings.service_name,
        version=__version__,
        environment=settings.environment,
    )
    yield
    _logger.info("service_stopped", service=settings.service_name)


def _publish_model_info() -> None:
    """Set ``aerocast_model_info`` from the bundle, if it loads.

    A bundle that fails to load is not fatal here: ``/ready`` reports it and
    ``/predict`` answers 503, so the process stays up to say so.
    """
    if model_is_loaded():
        metadata = get_registry().metadata
        set_model_info(metadata.version, metadata.checksum)


def create_app() -> FastAPI:
    """Build the configured FastAPI application.

    Reads settings first, so a missing required environment variable fails the
    process at startup rather than on the first request.

    Deliberately not invoked at module import: the server is started with
    ``uvicorn aerocast.main:create_app --factory`` so that importing this
    module has no side effects.

    Returns:
        The wired application.

    Raises:
        pydantic.ValidationError: if required configuration is missing.
    """
    settings: Settings = get_settings()
    configure_logging(level=settings.log_level)

    app = FastAPI(
        title="aerocast",
        version=__version__,
        summary="Deployed inference service for a Delhi AQI forecasting model.",
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(public_router)
    app.include_router(forecast_router)
    app.include_router(internal_router)
    return app
