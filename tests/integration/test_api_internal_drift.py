"""Tier 2 tests for POST /internal/drift: real Postgres, the dummy model (PLAN.md 6.5)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from aerocast.core.registry import (
    MANIFEST_FILE,
    ModelRegistry,
    get_registry,
    load_registry,
    read_pinned_version,
)
from aerocast.data.repositories import ObservationRecord, upsert_observations
from aerocast.db.models import DriftRun

from ..conftest import TEST_ENV
from .drift_helpers import END, observe_from_baseline

BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"
AUTH = {"Authorization": f"Bearer {TEST_ENV['INTERNAL_TOKEN']}"}
FEATURES = ["pm25", "pm10", "no2", "so2", "o3", "co", "aqi"]


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return load_registry(BUNDLE, version=read_pinned_version(BUNDLE / MANIFEST_FILE))


@pytest.fixture
def client(api_client: TestClient, registry: ModelRegistry) -> TestClient:
    cast(FastAPI, api_client.app).dependency_overrides[get_registry] = lambda: registry
    return api_client


def _results(body: dict[str, object]) -> dict[str, dict[str, object]]:
    return {item["feature"]: item for item in cast(list[dict[str, object]], body["results"])}


def test_drift_requires_bearer_token(client: TestClient, isolated_migrated_engine: Engine) -> None:
    assert client.post("/internal/drift").status_code == 401
    assert (
        client.post("/internal/drift", headers={"Authorization": "Bearer nope"}).status_code == 401
    )


def test_drift_no_observations_returns_422_insufficient_data(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    response = client.post("/internal/drift", headers=AUTH)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "insufficient_data"
    with Session(isolated_migrated_engine) as session:
        assert session.scalars(select(DriftRun)).all() == []


def test_drift_response_lists_seven_features_with_reasons(
    client: TestClient, isolated_migrated_engine: Engine, registry: ModelRegistry
) -> None:
    observe_from_baseline(isolated_migrated_engine, registry, days=30)

    response = client.post("/internal/drift", headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == registry.metadata.version
    assert body["window_end"] == END.isoformat()
    assert [item["feature"] for item in body["results"]] == FEATURES
    assert all(item["reason"] for item in body["results"])


def test_drift_windows_count_back_from_latest_observation(
    client: TestClient, isolated_migrated_engine: Engine, registry: ModelRegistry
) -> None:
    """370 days stored: 30 days of 10 stations feed z, 365 days feed PSI, which then counts."""
    observe_from_baseline(isolated_migrated_engine, registry, days=370)

    pm25 = _results(client.post("/internal/drift", headers=AUTH).json())["pm25"]

    assert (pm25["n_observations"], pm25["psi_observations"]) == (300, 3650)
    assert pm25["psi_counted"] is True


def test_drift_psi_not_counted_below_volume(
    client: TestClient, isolated_migrated_engine: Engine, registry: ModelRegistry
) -> None:
    observe_from_baseline(isolated_migrated_engine, registry, days=60)

    pm25 = _results(client.post("/internal/drift", headers=AUTH).json())["pm25"]

    assert (pm25["psi_observations"], pm25["psi_counted"]) == (600, False)
    assert "not counted (600 of 3285" in pm25["reason"]


def test_drift_skips_missing_values(
    client: TestClient, isolated_migrated_engine: Engine, registry: ModelRegistry
) -> None:
    observe_from_baseline(isolated_migrated_engine, registry, days=30)
    # Blank SO2 at five stations: those rows still exist, their SO2 is a gap.
    with Session(isolated_migrated_engine) as session:
        upsert_observations(
            session,
            [
                ObservationRecord(station_id=station, obs_date=END - timedelta(days=offset))
                for station in range(5)
                for offset in range(30)
            ],
        )
        session.commit()

    results = _results(client.post("/internal/drift", headers=AUTH).json())

    assert results["so2"]["n_observations"] == 150
    assert results["pm25"]["n_observations"] == 150


def test_drift_feature_without_observations_gets_null_stats_row(
    client: TestClient, isolated_migrated_engine: Engine, registry: ModelRegistry
) -> None:
    observe_from_baseline(isolated_migrated_engine, registry, days=30, missing=frozenset({"so2"}))

    so2 = _results(client.post("/internal/drift", headers=AUTH).json())["so2"]

    assert (so2["z_30d"], so2["psi"], so2["ks_stat"], so2["breached"]) == (None, None, None, False)
    assert so2["reason"] == "no observations in the 30-day window"
    with Session(isolated_migrated_engine) as session:
        row = session.scalars(select(DriftRun).where(DriftRun.feature == "so2")).one()
    assert (row.psi, row.reason) == (None, "no observations in the 30-day window")
