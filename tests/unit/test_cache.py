"""Tier 1 unit tests for cache connectivity.

Backed by fakeredis, so no Redis server is involved. Caching itself lands in
Phase 5; this is the readiness ping only.
"""

from __future__ import annotations

import fakeredis
import pytest
import redis

from aerocast.data.cache import (
    CONNECT_TIMEOUT_SECONDS,
    build_client,
    check_connection,
    get_client,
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
