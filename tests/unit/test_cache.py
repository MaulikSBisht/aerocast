"""Tier 1 unit tests for cache connectivity.

Backed by fakeredis, so no Redis server is involved: the readiness ping and
the forecast read-through cache.
"""

from __future__ import annotations

import uuid
from datetime import date

import fakeredis
import pytest
import redis
from prometheus_client import REGISTRY

from aerocast.data.cache import (
    CACHE_TTL_SECONDS,
    CONNECT_TIMEOUT_SECONDS,
    build_client,
    check_connection,
    forecast_cache_key,
    get_client,
    hit_rate_limit,
    read_through,
)


def test_check_connection_is_true_against_a_live_server() -> None:
    assert check_connection(fakeredis.FakeRedis()) is True


def test_check_connection_is_false_when_the_server_refuses() -> None:
    class Refusing(fakeredis.FakeRedis):
        def ping(self) -> bool:
            raise redis.ConnectionError("connection refused")

    assert check_connection(Refusing()) is False


def test_check_connection_is_false_when_the_server_times_out() -> None:
    class SlowToAnswer(fakeredis.FakeRedis):
        def ping(self) -> bool:
            raise redis.TimeoutError("timed out")

    assert check_connection(SlowToAnswer()) is False


def test_check_connection_does_not_swallow_an_unrelated_error() -> None:
    # A bug in our own code must not be reported as "cache is down".
    class Broken(fakeredis.FakeRedis):
        def ping(self) -> bool:
            raise TypeError("programming error")

    with pytest.raises(TypeError):
        check_connection(Broken())


def test_build_client_targets_the_supplied_url() -> None:
    client = build_client("redis://cache.example.com:6379/3")

    assert client.connection_pool.connection_kwargs["host"] == "cache.example.com"
    assert client.connection_pool.connection_kwargs["db"] == 3


def test_build_client_sets_a_connect_timeout() -> None:
    # A sleeping free-tier cache must fail readiness quickly, not hang it.
    kwargs = build_client("redis://localhost:6379/0").connection_pool.connection_kwargs

    assert kwargs["socket_connect_timeout"] == CONNECT_TIMEOUT_SECONDS


def test_get_client_is_cached() -> None:
    get_client.cache_clear()

    assert get_client() is get_client()
    get_client.cache_clear()


def test_get_client_reads_the_url_from_settings() -> None:
    get_client.cache_clear()

    kwargs = get_client().connection_pool.connection_kwargs

    assert kwargs["db"] == 1
    get_client.cache_clear()


# --------------------------------------------------------------------------
# forecast cache (Phase 5.4)
# --------------------------------------------------------------------------

RUN_ID = uuid.UUID("12345678-1234-5678-1234-567812345678")


def _events(result: str) -> float:
    return REGISTRY.get_sample_value("aerocast_cache_events_total", {"result": result}) or 0.0


def test_cache_key_contains_run_id_station_and_date() -> None:
    key = forecast_cache_key(RUN_ID, station_id=3, target_date=date(2026, 12, 21))

    assert key == f"forecast:{RUN_ID}:3:2026-12-21"


def test_cache_key_uses_all_for_absent_filters() -> None:
    assert forecast_cache_key(RUN_ID, station_id=None, target_date=None) == (
        f"forecast:{RUN_ID}:all:all"
    )


def test_cache_set_uses_six_hour_ttl() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)

    read_through("k", lambda: "payload", client=client)

    assert CACHE_TTL_SECONDS == 6 * 3600
    assert CACHE_TTL_SECONDS - 5 <= client.ttl("k") <= CACHE_TTL_SECONDS
    assert client.get("k") == "payload"


def test_read_through_miss_loads_and_counts_miss() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    before_miss, before_hit = _events("miss"), _events("hit")

    value = read_through("k", lambda: "payload", client=client)

    assert value == "payload"
    assert (_events("miss") - before_miss, _events("hit") - before_hit) == (1, 0)


def test_read_through_hit_skips_load_and_counts_hit() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    client.set("k", "cached")
    before = _events("hit")

    def load() -> str:
        raise AssertionError("a hit must not load")

    assert read_through("k", load, client=client) == "cached"
    assert _events("hit") - before == 1


def test_cache_get_redis_error_loads_without_writing_and_counts_miss() -> None:
    class Down(fakeredis.FakeRedis):
        def get(self, name: object) -> None:
            raise redis.ConnectionError("down")

        def set(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("no write after a failed lookup")

    before = _events("miss")

    assert read_through("k", lambda: "payload", client=Down(decode_responses=True)) == "payload"
    assert _events("miss") - before == 1


def test_read_through_write_error_still_returns_loaded_value() -> None:
    class ReadOnly(fakeredis.FakeRedis):
        def set(self, *args: object, **kwargs: object) -> None:
            raise redis.TimeoutError("slow")

    assert read_through("k", lambda: "payload", client=ReadOnly(decode_responses=True)) == "payload"


# --------------------------------------------------------------------------
# /predict rate limit (Phase 5.5)
# --------------------------------------------------------------------------

MINUTE_START = 1_798_000_020.0 - (1_798_000_020.0 % 60)


def test_hit_rate_limit_allows_limit_then_refuses_with_retry_after() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    now = MINUTE_START + 15.2

    decisions = [hit_rate_limit("1.2.3.4", limit=2, now=now, client=client) for _ in range(3)]

    assert [d.allowed for d in decisions] == [True, True, False]
    assert decisions[-1].retry_after == 45


def test_hit_rate_limit_window_is_per_ip_and_per_minute() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    hit_rate_limit("a", limit=1, now=MINUTE_START, client=client)

    assert hit_rate_limit("a", limit=1, now=MINUTE_START + 59.9, client=client).allowed is False
    assert hit_rate_limit("b", limit=1, now=MINUTE_START + 59.9, client=client).allowed is True
    assert hit_rate_limit("a", limit=1, now=MINUTE_START + 60, client=client).allowed is True


def test_hit_rate_limit_key_expires_with_its_window() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)

    hit_rate_limit("a", limit=1, now=MINUTE_START, client=client)

    (key,) = client.keys("ratelimit:predict:*")
    assert 0 < client.ttl(key) <= 60
