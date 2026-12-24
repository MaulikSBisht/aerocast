"""Drift gauges reseeded from the database at startup (PLAN.md 7.2).

A deploy restarts the process; without the seed the drift gauges would vanish
until the next nightly run, and a two-run alert would never see continuity.
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from aerocast.data.freshness import seed_drift_gauges
from aerocast.data.repositories import DriftRecord, insert_drift_results
from aerocast.db.session import get_engine, get_session_factory
from aerocast.main import create_app
from aerocast.monitor import metrics


def _gauge(name: str, feature: str) -> float | None:
    return REGISTRY.get_sample_value(name, {"feature": feature})


def test_seed_drift_gauges_restores_latest_run(
    api_client: TestClient, isolated_migrated_engine: Engine
) -> None:
    with Session(isolated_migrated_engine) as session:
        insert_drift_results(
            session,
            model_version="1.0.0",
            records=[DriftRecord(feature="pm25", psi=0.9, z_30d=9.0, breached=True, reason="old")],
        )
        session.commit()
    with Session(isolated_migrated_engine) as session:
        insert_drift_results(
            session,
            model_version="1.0.0",
            records=[
                DriftRecord(feature="pm25", psi=0.11, z_30d=0.16, breached=False, reason="r"),
                DriftRecord(feature="co", psi=2.35, z_30d=0.57, breached=True, reason="r"),
                DriftRecord(feature="so2", breached=False, reason="no observations"),
            ],
        )
        session.commit()
    for feature in ("pm25", "co", "so2"):
        metrics.record_drift(feature, psi=-1.0, z=-1.0, breached=False)

    with TestClient(create_app()):
        pass

    assert _gauge("aerocast_drift_psi", "pm25") == pytest.approx(0.11)
    assert _gauge("aerocast_drift_z", "pm25") == pytest.approx(0.16)
    assert _gauge("aerocast_drift_breached", "pm25") == 0.0
    assert _gauge("aerocast_drift_breached", "co") == 1.0
    so2_psi = _gauge("aerocast_drift_psi", "so2")
    assert so2_psi is not None and math.isnan(so2_psi)


def test_seed_drift_gauges_without_runs_sets_nothing(api_client: TestClient) -> None:
    metrics.record_drift("o3", psi=0.42, z=4.2, breached=True)

    assert seed_drift_gauges() is True

    assert _gauge("aerocast_drift_psi", "o3") == pytest.approx(0.42)
    assert _gauge("aerocast_drift_breached", "o3") == 1.0


def test_startup_survives_database_down_for_drift_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://nobody:nothing@127.0.0.1:1/none")
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    try:
        assert seed_drift_gauges() is False
        with TestClient(create_app()) as down:
            assert down.get("/health").status_code == 200
    finally:
        get_engine.cache_clear()
        get_session_factory.cache_clear()
