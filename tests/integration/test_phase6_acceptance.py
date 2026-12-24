"""Phase 6 acceptance: drift against the dummy model's own baseline (PLAN.md Phase 6)."""

from __future__ import annotations

import re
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
from aerocast.db.models import DriftRun

from ..conftest import TEST_ENV
from .drift_helpers import observe_from_baseline

BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"
AUTH = {"Authorization": f"Bearer {TEST_ENV['INTERNAL_TOKEN']}"}
FEATURES = ("pm25", "pm10", "no2", "so2", "o3", "co", "aqi")


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return load_registry(BUNDLE, version=read_pinned_version(BUNDLE / MANIFEST_FILE))


@pytest.fixture
def client(api_client: TestClient, registry: ModelRegistry) -> TestClient:
    cast(FastAPI, api_client.app).dependency_overrides[get_registry] = lambda: registry
    return api_client


def _breached(client: TestClient) -> dict[str, bool]:
    response = client.post("/internal/drift", headers=AUTH)
    assert response.status_code == 200
    return {item["feature"]: item["breached"] for item in response.json()["results"]}


def test_phase6_in_distribution_observations_no_breach(
    client: TestClient, isolated_migrated_engine: Engine, registry: ModelRegistry
) -> None:
    observe_from_baseline(isolated_migrated_engine, registry, days=90)

    assert _breached(client) == dict.fromkeys(FEATURES, False)


def test_phase6_shifted_feature_breaches_on_z(
    client: TestClient, isolated_migrated_engine: Engine, registry: ModelRegistry
) -> None:
    observe_from_baseline(isolated_migrated_engine, registry, days=90, shift={"no2": 0.5})

    response = client.post("/internal/drift", headers=AUTH)

    results = {item["feature"]: item for item in response.json()["results"]}
    assert {name for name, item in results.items() if item["breached"]} == {"no2"}
    assert results["no2"]["z_30d"] > 3.0
    assert re.search(r"z_30d \d+\.\d\d > 3", results["no2"]["reason"])


def test_phase6_drift_run_persists_one_row_per_feature(
    client: TestClient, isolated_migrated_engine: Engine, registry: ModelRegistry
) -> None:
    observe_from_baseline(isolated_migrated_engine, registry, days=90)

    _breached(client)

    with Session(isolated_migrated_engine) as session:
        rows = session.scalars(select(DriftRun)).all()
    assert sorted(row.feature for row in rows) == sorted(FEATURES)
    assert len({row.run_at for row in rows}) == 1
    assert all(row.reason and row.model_version == registry.metadata.version for row in rows)


def test_phase6_drift_gauges_appear_in_metrics(
    client: TestClient, isolated_migrated_engine: Engine, registry: ModelRegistry
) -> None:
    observe_from_baseline(isolated_migrated_engine, registry, days=90, shift={"no2": 0.5})

    _breached(client)
    text = client.get("/metrics").text

    for feature in FEATURES:
        for name in ("aerocast_drift_psi", "aerocast_drift_z", "aerocast_drift_breached"):
            assert f'{name}{{feature="{feature}"}}' in text
    assert 'aerocast_drift_breached{feature="no2"} 1.0' in text
    assert 'aerocast_drift_breached{feature="pm25"} 0.0' in text
