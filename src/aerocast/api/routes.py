"""Public HTTP routes."""

from __future__ import annotations

from fastapi import APIRouter

from aerocast import __version__
from aerocast.api.schemas import HealthResponse
from aerocast.config import Settings, get_settings

router = APIRouter(tags=["public"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health() -> HealthResponse:
    """Report that the process is up.

    Performs no dependency checks by design: readiness, added in Phase 3,
    is where Postgres, Redis and the model are verified.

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
