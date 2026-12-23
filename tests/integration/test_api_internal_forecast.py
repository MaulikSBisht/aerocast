"""Tier 2 tests for POST /internal/forecast: real Postgres, the dummy model."""

from __future__ import annotations

import dataclasses
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session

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
    list_forecasts_for_run,
    upsert_observations,
)
from aerocast.db.models import ForecastRun

from ..conftest import TEST_ENV

BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"
END = date(2026, 12, 18)
AUTH = {"Authorization": f"Bearer {TEST_ENV['INTERNAL_TOKEN']}"}
LEVELS = {"pm25": 120.0, "pm10": 220.0, "no2": 50.0, "so2": 12.0, "o3": 30.0, "co": 1.5}


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    """The dummy bundle, with the real slot names the seeded stations carry."""
    dummy = load_registry(BUNDLE, version=read_pinned_version(BUNDLE / MANIFEST_FILE))
    return dataclasses.replace(
        dummy, metadata=dataclasses.replace(dummy.metadata, station_order=SLOTS)
    )


@pytest.fixture
def client(api_client: TestClient, registry: ModelRegistry) -> TestClient:
    cast(FastAPI, api_client.app).dependency_overrides[get_registry] = lambda: registry
    return api_client


def _observe(engine: Engine, *, skip_station: int | None = None, dark_days: int = 0) -> None:
    first = END - timedelta(days=32)
    records = [
        ObservationRecord(station_id=station, obs_date=first + timedelta(days=offset), **LEVELS)
        for station in range(10)
        for offset in range(33)
        if not (station == skip_station and offset >= 33 - dark_days)
    ]
    with Session(engine) as session:
        upsert_observations(session, records)
        session.commit()


def test_internal_forecast_returns_201_with_run_id(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _observe(isolated_migrated_engine)

    response = client.post("/internal/forecast", headers=AUTH)

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "ok"
    assert body["window_end"] == END.isoformat()
    assert body["target_dates"][0] == (END + timedelta(days=1)).isoformat()
    assert len(body["target_dates"]) == 7
    assert body["imputed_days"] == {str(station): 0 for station in range(10)}
    with Session(isolated_migrated_engine) as session:
        assert len(list_forecasts_for_run(session, uuid.UUID(body["run_id"]))) == 70


def test_internal_forecast_failed_run_returns_422_with_run_id(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _observe(isolated_migrated_engine, skip_station=3, dark_days=4)

    response = client.post("/internal/forecast", headers=AUTH)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "insufficient_data"
    assert "dwarka_sector8" in error["message"]
    run_id = uuid.UUID(error["detail"]["run_id"])
    with Session(isolated_migrated_engine) as session:
        run = session.get(ForecastRun, run_id)
        assert run is not None
        assert (run.status, run.failure_code) == ("failed", "insufficient_data")


def test_internal_forecast_no_observations_returns_422_without_run(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    response = client.post("/internal/forecast", headers=AUTH)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "insufficient_data"
    with Session(isolated_migrated_engine) as session:
        assert session.query(ForecastRun).count() == 0


def test_internal_forecast_no_token_returns_401(client: TestClient) -> None:
    response = client.post("/internal/forecast")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
