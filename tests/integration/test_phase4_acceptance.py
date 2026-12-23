"""Phase 4 acceptance: archive → ingest → forecast → GET /forecast, through the real app.

The archive is respx serving 40 days for all 10 stations; Postgres is real; the
model is the dummy bundle carrying the real slot names (PLAN.md Phase 4).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import cast

import pytest
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from aerocast.api.dependencies import today_ist_dependency
from aerocast.core.registry import (
    MANIFEST_FILE,
    ModelRegistry,
    get_registry,
    load_registry,
    read_pinned_version,
)
from aerocast.core.training_fill import SLOTS
from aerocast.data.repositories import list_stations
from aerocast.db.models import ForecastRun, Observation

from ..conftest import TEST_ENV
from .archive_helpers import BASE_URL, FULL_GASES, all_files, serve_archive

BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"
TODAY = date(2026, 12, 22)
FIRST = date(2026, 11, 9)
LAST = date(2026, 12, 18)
DAYS = [FIRST + timedelta(days=offset) for offset in range((LAST - FIRST).days + 1)]
AUTH = {"Authorization": f"Bearer {TEST_ENV['INTERNAL_TOKEN']}"}
RANGE = {"start_date": FIRST.isoformat(), "end_date": LAST.isoformat()}


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    dummy = load_registry(BUNDLE, version=read_pinned_version(BUNDLE / MANIFEST_FILE))
    return dataclasses.replace(
        dummy, metadata=dataclasses.replace(dummy.metadata, station_order=SLOTS)
    )


@pytest.fixture
def client(api_client: TestClient, registry: ModelRegistry) -> TestClient:
    overrides = cast(FastAPI, api_client.app).dependency_overrides
    overrides[today_ist_dependency] = lambda: TODAY
    overrides[get_registry] = lambda: registry
    return api_client


@pytest.fixture
def archive() -> Iterator[respx.Router]:
    with respx.mock(base_url=BASE_URL, assert_all_called=False) as router:
        yield router


@pytest.fixture
def locations(isolated_migrated_engine: Engine) -> list[int]:
    with Session(isolated_migrated_engine) as session:
        return [station.openaq_location_id for station in list_stations(session)]


def _serve(archive: respx.Router, files: dict[tuple[int, date], bytes]) -> None:
    archive.route(path__regex=r"^/records/").mock(side_effect=serve_archive(files))


def test_phase4_backfill_then_forecast_serves_seventy_points(
    client: TestClient, archive: respx.Router, locations: list[int]
) -> None:
    _serve(archive, all_files(locations, DAYS, pm25=120.0, gases=FULL_GASES))

    ingest = client.post("/internal/ingest", headers=AUTH, json=RANGE)
    run = client.post("/internal/forecast", headers=AUTH)
    forecast = client.get("/forecast")

    assert ingest.status_code == 200
    assert ingest.json()["rows_upserted"] == 400
    assert run.status_code == 201
    body = forecast.json()
    assert forecast.status_code == 200
    assert body["run_id"] == run.json()["run_id"]
    assert body["data_through"] == LAST.isoformat()
    assert len(body["items"]) == 70
    assert {item["station"]["id"] for item in body["items"]} == set(range(10))
    assert all(item["aqi_band"] for item in body["items"])


def test_phase4_reingest_same_range_is_idempotent(
    client: TestClient,
    archive: respx.Router,
    locations: list[int],
    isolated_migrated_engine: Engine,
) -> None:
    _serve(archive, all_files(locations, DAYS, pm25=120.0, gases=FULL_GASES))
    client.post("/internal/ingest", headers=AUTH, json=RANGE)

    _serve(archive, all_files(locations, DAYS, pm25=130.0, gases=FULL_GASES))
    second = client.post("/internal/ingest", headers=AUTH, json=RANGE)

    assert second.status_code == 200
    with Session(isolated_migrated_engine) as session:
        count = session.scalar(select(func.count()).select_from(Observation))
        values = set(session.scalars(select(Observation.pm25)).all())
    assert count == 400
    assert values == {130.0}  # exact in binary floating point


@pytest.mark.parametrize("path", ["/internal/ingest", "/internal/forecast"])
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong-token"}])
def test_phase4_internal_routes_reject_missing_or_wrong_token(
    client: TestClient, archive: respx.Router, path: str, headers: dict[str, str]
) -> None:
    route = archive.route(path__regex=r"^/records/").respond(404)

    response = client.post(path, headers=headers)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert not route.called


def test_phase4_forecast_with_too_many_imputed_days_records_failed_run(
    client: TestClient,
    archive: respx.Router,
    locations: list[int],
    isolated_migrated_engine: Engine,
) -> None:
    files = all_files(locations, DAYS, pm25=120.0, gases=FULL_GASES)
    for day in DAYS[-4:]:
        del files[(locations[3], day)]
    _serve(archive, files)
    client.post("/internal/ingest", headers=AUTH, json=RANGE)

    response = client.post("/internal/forecast", headers=AUTH)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "insufficient_data"
    assert error["detail"]["stations"][0]["station_id"] == 3
    with Session(isolated_migrated_engine) as session:
        runs = session.scalars(select(ForecastRun)).all()
    assert [(run.status, run.failure_code) for run in runs] == [("failed", "insufficient_data")]
