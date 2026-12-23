"""Inference, ingest and forecast metrics, and their startup seed (PLAN.md 5.3).

The default registry is shared across the session, so assertions are on
changes, or on values these tests set themselves.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import cast

import pytest
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from aerocast.api.internal import today_ist_dependency
from aerocast.core.clock import today_ist
from aerocast.core.registry import (
    MANIFEST_FILE,
    ModelRegistry,
    get_registry,
    load_registry,
    read_pinned_version,
)
from aerocast.core.training_fill import SLOTS
from aerocast.data.repositories import (
    ObservationRecord,
    create_forecast_run,
    list_stations,
    upsert_observations,
)
from aerocast.db.models import ForecastRun, Observation
from aerocast.main import create_app
from aerocast.monitor import metrics

from ..conftest import TEST_ENV
from .archive_helpers import BASE_URL, all_files, serve_archive

BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"
END = date(2026, 12, 18)
AUTH = {"Authorization": f"Bearer {TEST_ENV['INTERNAL_TOKEN']}"}
LEVELS = {"pm25": 120.0, "pm10": 220.0, "no2": 50.0, "so2": 12.0, "o3": 30.0, "co": 1.5}


@pytest.fixture(autouse=True)
def _reset_freshness() -> Iterator[None]:
    yield
    metrics.set_latest_data_through(None)


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    dummy = load_registry(BUNDLE, version=read_pinned_version(BUNDLE / MANIFEST_FILE))
    return dataclasses.replace(
        dummy, metadata=dataclasses.replace(dummy.metadata, station_order=SLOTS)
    )


@pytest.fixture
def client(api_client: TestClient, registry: ModelRegistry) -> TestClient:
    app = cast(FastAPI, api_client.app)
    app.dependency_overrides[get_registry] = lambda: registry
    app.dependency_overrides[today_ist_dependency] = lambda: date(2026, 12, 22)
    return api_client


def _sample(name: str, labels: dict[str, str] | None = None) -> float | None:
    return REGISTRY.get_sample_value(name, labels or {})


def _observe(engine: Engine, *, dark_station: int | None = None) -> None:
    first = END - timedelta(days=32)
    records = [
        ObservationRecord(station_id=station, obs_date=first + timedelta(days=offset), **LEVELS)
        for station in range(10)
        for offset in range(33)
        if not (station == dark_station and offset >= 29)
    ]
    with Session(engine) as session:
        upsert_observations(session, records)
        session.commit()


def test_predict_observes_inference_histogram() -> None:
    before = _sample("aerocast_inference_duration_seconds_count") or 0.0
    window = [[[20.0] * 7 for _ in range(10)] for _ in range(30)]

    with TestClient(create_app()) as plain:
        response = plain.post("/predict", json={"window": window})

    assert response.status_code == 200
    assert _sample("aerocast_inference_duration_seconds_count") == before + 1


def test_successful_ingest_sets_last_success_timestamp(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    with Session(isolated_migrated_engine) as session:
        locations = [station.openaq_location_id for station in list_stations(session)]
    started = time.time()

    with respx.mock(base_url=BASE_URL, assert_all_called=False) as archive:
        archive.get(url__regex=r".*").mock(side_effect=serve_archive(all_files(locations, [END])))
        response = client.post(
            "/internal/ingest",
            headers=AUTH,
            json={"start_date": END.isoformat(), "end_date": END.isoformat()},
        )

    assert response.status_code == 200
    stamp = _sample("aerocast_ingestion_last_success_timestamp")
    assert stamp is not None and started <= stamp <= time.time()


def test_successful_forecast_sets_last_success_and_lead_days(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _observe(isolated_migrated_engine)
    started = time.time()

    response = client.post("/internal/forecast", headers=AUTH)

    assert response.status_code == 201
    stamp = _sample("aerocast_forecast_last_success_timestamp")
    assert stamp is not None and started <= stamp <= time.time()
    expected = (END + timedelta(days=7) - today_ist()).days
    assert _sample("aerocast_forecast_lead_days") == expected


def test_failed_forecast_does_not_set_last_success(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _observe(isolated_migrated_engine, dark_station=3)
    metrics.FORECAST_LAST_SUCCESS.set(123.0)

    response = client.post("/internal/forecast", headers=AUTH)

    assert response.status_code == 422
    assert _sample("aerocast_forecast_last_success_timestamp") == 123.0


def test_failed_forecast_counts_guard_failure_by_reason(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _observe(isolated_migrated_engine, dark_station=3)
    labels = {"reason": "insufficient_data"}
    before = _sample("aerocast_input_guard_failures_total", labels) or 0.0

    response = client.post("/internal/forecast", headers=AUTH)

    assert response.json()["error"]["code"] == "insufficient_data"
    assert _sample("aerocast_input_guard_failures_total", labels) == before + 1


def test_startup_seeds_freshness_gauges_from_db(
    api_client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _observe(isolated_migrated_engine)
    with Session(isolated_migrated_engine) as session:
        run = create_forecast_run(
            session,
            model_version="1.0.0",
            window_start=END - timedelta(days=29),
            window_end=END,
            status=ForecastRun.STATUS_OK,
            inference_ms=5.0,
        )
        session.commit()
        generated_at = run.generated_at.timestamp()
        ingested_at = session.execute(select(func.max(Observation.ingested_at))).scalar_one()
    metrics.INGESTION_LAST_SUCCESS.set(0)
    metrics.FORECAST_LAST_SUCCESS.set(0)

    with TestClient(create_app()):
        pass

    assert _sample("aerocast_ingestion_last_success_timestamp") == pytest.approx(
        ingested_at.timestamp()
    )
    assert _sample("aerocast_forecast_last_success_timestamp") == pytest.approx(generated_at)
    assert _sample("aerocast_forecast_lead_days") == (END + timedelta(days=7) - today_ist()).days


def test_startup_with_db_down_still_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    from aerocast.db.session import get_engine, get_session_factory

    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://nobody:nothing@127.0.0.1:1/none")
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    metrics.FORECAST_LAST_SUCCESS.set(456.0)

    try:
        with TestClient(create_app()) as down:
            assert down.get("/health").status_code == 200
    finally:
        get_engine.cache_clear()
        get_session_factory.cache_clear()

    assert _sample("aerocast_forecast_last_success_timestamp") == 456.0
