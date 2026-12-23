"""Redis: the readiness ping and the forecast read-through cache.

``/ready`` reports the cache as down rather than letting the app fall over,
which keeps a sleeping free-tier Redis from looking like an outage. For the
same reason a cache failure never fails a read: the value is loaded from the
database instead (PLAN.md 5.4).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import date
from functools import lru_cache

import redis

from aerocast.config import get_settings
from aerocast.monitor.logging import get_logger
from aerocast.monitor.metrics import CACHE_EVENTS

_logger = get_logger(__name__)

CONNECT_TIMEOUT_SECONDS = 2.0

# Spec §5. A new forecast run changes the key, so the TTL only bounds memory.
CACHE_TTL_SECONDS = 6 * 3600


def build_client(url: str) -> redis.Redis:
    """Create a Redis client.

    Args:
        url: Redis connection URL.

    Returns:
        The client. No connection is opened until first use.
    """
    return redis.Redis.from_url(
        url,
        # A sleeping free-tier cache must fail readiness quickly rather than
        # hanging the probe.
        socket_connect_timeout=CONNECT_TIMEOUT_SECONDS,
        socket_timeout=CONNECT_TIMEOUT_SECONDS,
        decode_responses=True,
    )


@lru_cache(maxsize=1)
def get_client() -> redis.Redis:
    """Return the process-wide Redis client.

    Returns:
        The cached client, built from settings on first call.
    """
    return build_client(get_settings().redis_url.get_secret_value())


def check_connection(client: redis.Redis) -> bool:
    """Ping Redis for the readiness probe.

    Only connection-level failures are treated as "down". Anything else is a
    bug in this service and is allowed to propagate rather than being reported
    as a dependency outage.

    Args:
        client: The client to ping.

    Returns:
        ``True`` if the server answered.
    """
    try:
        client.ping()
    except (redis.ConnectionError, redis.TimeoutError) as exc:
        _logger.warning("redis_unreachable", error=str(exc))
        return False
    return True


def cache_is_reachable() -> bool:
    """Ping the process-wide Redis client, for the readiness probe.

    Returns:
        ``True`` if the server answered.
    """
    return check_connection(get_client())


def forecast_cache_key(
    run_id: uuid.UUID, *, station_id: int | None, target_date: date | None
) -> str:
    """Build the cache key for one ``/forecast`` read of one run.

    The run id is part of the key, so a new run makes every older entry
    unreachable: stale reads are impossible by construction, not by TTL.

    Args:
        run_id: The latest successful run.
        station_id: The station filter, if any.
        target_date: The date filter, if any.

    Returns:
        ``forecast:{run_id}:{station|all}:{date|all}``.
    """
    station = "all" if station_id is None else str(station_id)
    day = "all" if target_date is None else target_date.isoformat()
    return f"forecast:{run_id}:{station}:{day}"


def read_through(
    key: str,
    load: Callable[[], str],
    *,
    client: redis.Redis | None = None,
    ttl_seconds: int = CACHE_TTL_SECONDS,
) -> str:
    """Return the cached value for ``key``, or load, store and return it.

    Counts one ``aerocast_cache_events_total`` event per call. A Redis failure
    on lookup counts as a miss and skips the write, so a dead cache costs one
    timeout per read rather than two; a failure on write is logged and the
    loaded value is still returned.

    Args:
        key: The cache key.
        load: Produces the value on a miss; its errors propagate.
        client: The Redis client; the process-wide one by default.
        ttl_seconds: Expiry for a stored value.

    Returns:
        The cached or freshly loaded value.
    """
    redis_client = client if client is not None else get_client()
    try:
        cached = redis_client.get(key)
    except redis.RedisError as exc:
        _logger.warning("cache_lookup_failed", key=key, error=str(exc))
        CACHE_EVENTS.labels(result="miss").inc()
        return load()

    if isinstance(cached, str):
        CACHE_EVENTS.labels(result="hit").inc()
        return cached

    CACHE_EVENTS.labels(result="miss").inc()
    value = load()
    try:
        redis_client.set(key, value, ex=ttl_seconds)
    except redis.RedisError as exc:
        _logger.warning("cache_write_failed", key=key, error=str(exc))
    return value
