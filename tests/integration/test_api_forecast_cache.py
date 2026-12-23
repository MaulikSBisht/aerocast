"""GET /forecast through the Redis read-through cache (PLAN.md 5.4)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, cast

import fakeredis
import pytest
import redis
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from pydantic import TypeAdapter
from sqlalchemy import Engine

from aerocast.api.dependencies import today_ist_dependency
from aerocast.data import cache
from aerocast.data.forecast_reads import LatestForecast

from .run_helpers import WINDOW_END, seed_ok_run

TODAY = date(2026, 12, 22)


@pytest.fixture
def client(api_client: TestClient) -> TestClient:
    cast(FastAPI, api_client.app).dependency_overrides[today_ist_dependency] = lambda: TODAY
    return api_client


def _events() -> tuple[float, float]:
    def value(result: str) -> float:
        labels = {"result": result}
        return REGISTRY.get_sample_value("aerocast_cache_events_total", labels) or 0.0

    return value("hit"), value("miss")


def _delta(before: tuple[float, float]) -> tuple[float, float]:
    hit, miss = _events()
    return hit - before[0], miss - before[1]


def test_forecast_second_read_is_hit(client: TestClient, isolated_migrated_engine: Engine) -> None:
    seed_ok_run(isolated_migrated_engine)
    before = _events()

    first = client.get("/forecast")
    second = client.get("/forecast")

    assert first.status_code == second.status_code == 200
    assert second.json() == first.json()
    assert _delta(before) == (1, 1)


def test_forecast_filters_are_cached_under_separate_keys(
    client: TestClient, isolated_migrated_engine: Engine, fake_redis: fakeredis.FakeRedis
) -> None:
    run_id = seed_ok_run(isolated_migrated_engine)
    before = _events()

    client.get("/forecast")
    client.get("/forecast", params={"station": 4})
    client.get("/forecast", params={"station": 4, "date": "2026-12-21"})

    assert _delta(before) == (0, 3)
    assert sorted(fake_redis.keys("forecast:*")) == sorted(
        [
            f"forecast:{run_id}:all:all",
            f"forecast:{run_id}:4:all",
            f"forecast:{run_id}:4:2026-12-21",
        ]
    )


def test_forecast_redis_error_falls_back_to_db_and_counts_miss(
    client: TestClient, isolated_migrated_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Down(fakeredis.FakeRedis):
        def get(self, name: Any) -> Any:
            raise redis.ConnectionError("down")

    monkeypatch.setattr(cache, "get_client", lambda: Down(decode_responses=True))
    run_id = seed_ok_run(isolated_migrated_engine)
    before = _events()

    response = client.get("/forecast")

    assert response.status_code == 200
    assert response.json()["run_id"] == str(run_id)
    assert len(response.json()["items"]) == 70
    assert _delta(before) == (0, 1)


def test_cached_payload_round_trips_through_pydantic(
    client: TestClient, isolated_migrated_engine: Engine, fake_redis: fakeredis.FakeRedis
) -> None:
    run_id = seed_ok_run(isolated_migrated_engine)
    client.get("/forecast", params={"station": 3})

    raw = fake_redis.get(f"forecast:{run_id}:3:all")

    assert isinstance(raw, str)
    restored = TypeAdapter(LatestForecast).validate_json(raw)
    assert restored.run_id == run_id
    assert restored.data_through == WINDOW_END
    assert len(restored.items) == 7
    assert restored.items[0].station.source_name == "Indirapuram, Ghaziabad - UPPCB"
    assert restored.items[0].co_source == "training_fill"


def test_forecast_cached_lead_days_follow_today(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    seed_ok_run(isolated_migrated_engine)
    app = cast(FastAPI, client.app)
    first = client.get("/forecast", params={"station": 0}).json()
    app.dependency_overrides[today_ist_dependency] = lambda: TODAY + timedelta(days=1)
    before = _events()

    second = client.get("/forecast", params={"station": 0}).json()

    assert _delta(before) == (1, 0)
    assert [item["lead_days"] for item in second["items"]] == [
        item["lead_days"] - 1 for item in first["items"]
    ]


def test_forecast_unknown_station_is_rejected_before_the_cache(
    client: TestClient, isolated_migrated_engine: Engine, fake_redis: fakeredis.FakeRedis
) -> None:
    seed_ok_run(isolated_migrated_engine)

    response = client.get("/forecast", params={"station": 42})

    assert response.status_code == 422
    assert fake_redis.keys("forecast:*") == []
