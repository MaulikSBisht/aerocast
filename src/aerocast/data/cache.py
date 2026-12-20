"""Redis connectivity.

Phase 3 needs only the readiness ping: ``/ready`` reports the cache as down
rather than letting the app fall over, which is what keeps a sleeping free-tier
Redis from looking like an outage. Cache reads and writes arrive in Phase 5.
"""

from __future__ import annotations

from functools import lru_cache

import redis

from aerocast.config import get_settings
from aerocast.monitor.logging import get_logger

_logger = get_logger(__name__)

CONNECT_TIMEOUT_SECONDS = 2.0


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
