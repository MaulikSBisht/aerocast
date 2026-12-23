"""FastAPI dependencies shared by the public and internal routers."""

from __future__ import annotations

import time
from datetime import date
from typing import Annotated

from fastapi import Depends, Request

from aerocast.api.errors import RateLimitedError
from aerocast.config import Settings, get_settings
from aerocast.core.clock import today_ist
from aerocast.data.cache import hit_rate_limit

# Rate-limit key when the socket peer is unknown.
UNKNOWN_CLIENT = "unknown"


def today_ist_dependency() -> date:
    """Today's IST date, as a dependency tests can override."""
    return today_ist()


def unix_time_dependency() -> float:
    """The current Unix time, as a dependency tests can override."""
    return time.time()


def client_ip(request: Request, settings: Settings) -> str:
    """Return the caller's address for rate limiting.

    The configured proxy header is trusted only when ``CLIENT_IP_HEADER`` is
    set; otherwise the socket peer is used.

    Args:
        request: The active request.
        settings: Supplies ``client_ip_header``.

    Returns:
        The address, or ``unknown`` when neither source has one.
    """
    if settings.client_ip_header:
        forwarded = request.headers.get(settings.client_ip_header)
        if forwarded:
            return forwarded.strip()
    return request.client.host if request.client else UNKNOWN_CLIENT


def enforce_predict_rate_limit(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    now: Annotated[float, Depends(unix_time_dependency)],
) -> None:
    """Refuse a ``/predict`` request over the caller's per-minute limit.

    A plain ``def``, so the Redis round trip runs in the threadpool rather than
    on the event loop.

    Raises:
        RateLimitedError: the limit is spent; carries ``Retry-After`` (429).
    """
    limit = settings.predict_rate_limit_per_minute
    decision = hit_rate_limit(client_ip(request, settings), limit=limit, now=now)
    if not decision.allowed:
        raise RateLimitedError(
            f"more than {limit} /predict requests this minute; retry in {decision.retry_after} s",
            detail={"limit_per_minute": limit, "retry_after_seconds": decision.retry_after},
            headers={"Retry-After": str(decision.retry_after)},
        )
