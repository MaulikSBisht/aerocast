"""Phase 5 acceptance tests: cache and metrics (PLAN.md Phase 5).

Each test arrives with the subphase that makes it pass.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy import Engine

from aerocast.api.dependencies import unix_time_dependency
from aerocast.main import create_app

from .run_helpers import seed_ok_run

SPEC_SECTION7 = (
    "aerocast_http_requests_total",
    "aerocast_http_request_duration_seconds",
    "aerocast_inference_duration_seconds",
    "aerocast_cache_events_total",
    "aerocast_ingestion_last_success_timestamp",
    "aerocast_forecast_last_success_timestamp",
    "aerocast_model_info",
    "aerocast_drift_psi",
)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


def test_phase5_metrics_exposes_every_spec_section7_name(client: TestClient) -> None:
    text = client.get("/metrics").text

    missing = [name for name in SPEC_SECTION7 if f"# HELP {name} " not in text]
    assert missing == []


def _cache_events(client: TestClient) -> dict[str, float]:
    """Hit and miss totals, read from the ``/metrics`` exposition."""
    events = {"hit": 0.0, "miss": 0.0}
    for family in text_string_to_metric_families(client.get("/metrics").text):
        if family.name == "aerocast_cache_events":
            for sample in family.samples:
                if sample.name == "aerocast_cache_events_total":
                    events[sample.labels["result"]] = sample.value
    return events


def test_phase5_repeated_forecast_reads_move_hit_counter_in_metrics(
    api_client: TestClient, isolated_migrated_engine: Engine
) -> None:
    seed_ok_run(isolated_migrated_engine)
    before = _cache_events(api_client)

    for _ in range(5):
        assert api_client.get("/forecast").status_code == 200

    after = _cache_events(api_client)
    assert after["hit"] - before["hit"] == 4
    assert after["miss"] - before["miss"] == 1


def test_phase5_new_run_structurally_invalidates_cache(
    api_client: TestClient, isolated_migrated_engine: Engine
) -> None:
    now = datetime.now(UTC)
    seed_ok_run(isolated_migrated_engine, generated_at=now - timedelta(hours=1), value=100.0)
    old = api_client.get("/forecast").json()
    assert api_client.get("/forecast").json() == old

    new_run = seed_ok_run(isolated_migrated_engine, generated_at=now, value=200.0)
    before = _cache_events(api_client)
    fresh = api_client.get("/forecast").json()

    assert fresh["run_id"] == str(new_run) != old["run_id"]
    assert fresh["items"][0]["predicted_aqi"] == 200.0
    assert _cache_events(api_client)["miss"] - before["miss"] == 1


def test_phase5_predict_rate_limit_returns_429_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PREDICT_RATE_LIMIT_PER_MINUTE", "2")
    app = create_app()
    # Pinned mid-minute, so the window cannot roll over during the test.
    app.dependency_overrides[unix_time_dependency] = lambda: 1_798_000_020.0
    window = [[[20.0] * 7 for _ in range(10)] for _ in range(30)]

    with TestClient(app) as client:
        statuses = [client.post("/predict", json={"window": window}).status_code for _ in range(2)]
        limited = client.post("/predict", json={"window": window})

    assert statuses == [200, 200]
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "rate_limited"
    assert int(limited.headers["retry-after"]) > 0
