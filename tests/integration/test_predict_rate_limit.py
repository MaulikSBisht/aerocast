"""Per-IP fixed-window rate limit on /predict (PLAN.md 5.5)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import fakeredis
import pytest
import redis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from aerocast.api.dependencies import unix_time_dependency
from aerocast.config import get_settings
from aerocast.data import cache
from aerocast.main import create_app

LIMIT = 3
# 30 s into a minute: Retry-After is 30.
NOW = 1_798_000_000.0 + 30.0 - (1_798_000_000.0 % 60)
WINDOW = [[[20.0] * 7 for _ in range(10)] for _ in range(30)]


def _client(monkeypatch: pytest.MonkeyPatch, *, ip_header: str | None = None) -> TestClient:
    monkeypatch.setenv("PREDICT_RATE_LIMIT_PER_MINUTE", str(LIMIT))
    if ip_header is not None:
        monkeypatch.setenv("CLIENT_IP_HEADER", ip_header)
    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[unix_time_dependency] = lambda: NOW
    return TestClient(app)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    with _client(monkeypatch) as test_client:
        yield test_client


def _predict(client: TestClient, headers: dict[str, str] | None = None) -> Any:
    return client.post("/predict", json={"window": WINDOW}, headers=headers or {})


def test_rate_limit_allows_up_to_limit(client: TestClient) -> None:
    statuses = [_predict(client).status_code for _ in range(LIMIT)]

    assert statuses == [200] * LIMIT


def test_rate_limit_429_envelope_and_retry_after(client: TestClient) -> None:
    for _ in range(LIMIT):
        _predict(client)

    response = _predict(client)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"
    assert response.headers["x-request-id"]
    error = response.json()["error"]
    assert error["code"] == "rate_limited"
    assert error["detail"] == {"limit_per_minute": LIMIT, "retry_after_seconds": 30}


def test_rate_limit_next_window_allows_again(client: TestClient) -> None:
    for _ in range(LIMIT + 1):
        _predict(client)
    cast(FastAPI, client.app).dependency_overrides[unix_time_dependency] = lambda: NOW + 30

    assert _predict(client).status_code == 200


def test_rate_limit_uses_configured_ip_header_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unset: a client cannot dodge the limit by varying the header.
    with _client(monkeypatch) as unset:
        statuses = [
            _predict(unset, {"Fly-Client-IP": f"10.0.0.{n}"}).status_code for n in range(LIMIT + 1)
        ]
    assert statuses[-1] == 429

    # Set: each forwarded address has its own window.
    with _client(monkeypatch, ip_header="Fly-Client-IP") as proxied:
        first = [_predict(proxied, {"Fly-Client-IP": "10.0.1.1"}).status_code for _ in range(4)]
        other = _predict(proxied, {"Fly-Client-IP": "10.0.1.2"}).status_code
    assert first == [200, 200, 200, 429]
    assert other == 200


def test_rate_limit_redis_down_fails_open(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Down(fakeredis.FakeRedis):
        def pipeline(self, *args: Any, **kwargs: Any) -> Any:
            raise redis.ConnectionError("down")

    monkeypatch.setattr(cache, "get_client", lambda: Down(decode_responses=True))

    statuses = [_predict(client).status_code for _ in range(LIMIT + 2)]

    assert statuses == [200] * (LIMIT + 2)
