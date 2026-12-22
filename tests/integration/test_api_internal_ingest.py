"""Tier 2 tests for POST /internal/ingest: real Postgres, archive mocked with respx."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, timedelta
from typing import cast

import httpx
import pytest
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from aerocast.api.internal import today_ist_dependency
from aerocast.data.repositories import list_observations_between, list_stations

from ..conftest import TEST_ENV
from .archive_helpers import BASE_URL, all_files, requested_key, serve_archive

TODAY = date(2026, 12, 22)
# Default range with INGEST_LAG_DAYS=4: the 7 days ending 2026-12-18.
DEFAULT_START = date(2026, 12, 12)
DEFAULT_END = date(2026, 12, 18)
TOKEN = TEST_ENV["INTERNAL_TOKEN"]
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def client(api_client: TestClient) -> TestClient:
    """The app with today's IST date pinned."""
    cast(FastAPI, api_client.app).dependency_overrides[today_ist_dependency] = lambda: TODAY
    return api_client


@pytest.fixture
def archive() -> Iterator[respx.Router]:
    with respx.mock(base_url=BASE_URL, assert_all_called=False) as router:
        yield router


@pytest.fixture
def locations(isolated_migrated_engine: Engine) -> list[int]:
    with Session(isolated_migrated_engine) as session:
        return [station.openaq_location_id for station in list_stations(session)]


def _days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def _assert_envelope(response: httpx.Response, code: str) -> None:
    error = response.json()["error"]
    assert error["code"] == code
    assert error["message"]
    assert response.headers["x-request-id"]


def test_ingest_no_token_returns_401_envelope(client: TestClient, archive: respx.Router) -> None:
    route = archive.route(path__regex=r"^/records/").respond(404)

    response = client.post("/internal/ingest")

    assert response.status_code == 401
    _assert_envelope(response, "unauthorized")
    assert not route.called


def test_ingest_wrong_token_returns_401_envelope(client: TestClient, archive: respx.Router) -> None:
    route = archive.route(path__regex=r"^/records/").respond(404)

    response = client.post("/internal/ingest", headers={"Authorization": "Bearer wrong-token"})

    assert response.status_code == 401
    _assert_envelope(response, "unauthorized")
    assert TOKEN not in response.text
    assert not route.called


@pytest.mark.parametrize("header", [f"Basic {TOKEN}", "Bearer", "Bearer ", TOKEN])
def test_ingest_malformed_authorization_returns_401_envelope(
    client: TestClient, archive: respx.Router, header: str
) -> None:
    archive.route(path__regex=r"^/records/").respond(404)

    response = client.post("/internal/ingest", headers={"Authorization": header})

    assert response.status_code == 401
    _assert_envelope(response, "unauthorized")


def test_ingest_default_range_ends_lag_days_before_today_ist(
    client: TestClient, archive: respx.Router, locations: list[int]
) -> None:
    route = archive.route(path__regex=r"^/records/").mock(side_effect=serve_archive({}))

    response = client.post("/internal/ingest", headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert (body["start_date"], body["end_date"]) == ("2026-12-12", "2026-12-18")
    requested = {requested_key(call.request) for call in route.calls}
    assert requested == {
        (location, day) for location in locations for day in _days(DEFAULT_START, DEFAULT_END)
    }


def test_ingest_returns_counts_upserted_and_days_without_file(
    client: TestClient,
    archive: respx.Router,
    locations: list[int],
    isolated_migrated_engine: Engine,
) -> None:
    files = all_files(locations, [date(2026, 12, 1), date(2026, 12, 2)])
    del files[(locations[2], date(2026, 12, 2))]
    archive.route(path__regex=r"^/records/").mock(side_effect=serve_archive(files))

    response = client.post(
        "/internal/ingest",
        headers=AUTH,
        json={"start_date": "2026-12-01", "end_date": "2026-12-02"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["rows_upserted"] == 19
    assert body["days_without_file"] == [{"station_id": 2, "day": "2026-12-02"}]
    assert body["unresolved_readings"] == {}
    with Session(isolated_migrated_engine) as session:
        stored = list_observations_between(session, date(2026, 12, 1), date(2026, 12, 2))
    assert len(stored) == 19


@pytest.mark.parametrize("end_date", ["2026-12-22", "2026-12-25"])
def test_ingest_end_date_today_or_later_returns_422(
    client: TestClient, archive: respx.Router, end_date: str
) -> None:
    route = archive.route(path__regex=r"^/records/").respond(404)

    response = client.post("/internal/ingest", headers=AUTH, json={"end_date": end_date})

    assert response.status_code == 422
    _assert_envelope(response, "validation_failed")
    assert not route.called


def test_ingest_start_after_end_returns_422(client: TestClient, archive: respx.Router) -> None:
    route = archive.route(path__regex=r"^/records/").respond(404)

    response = client.post(
        "/internal/ingest",
        headers=AUTH,
        json={"start_date": "2026-12-10", "end_date": "2026-12-01"},
    )

    assert response.status_code == 422
    _assert_envelope(response, "validation_failed")
    assert not route.called


def test_ingest_range_over_max_days_returns_422(client: TestClient, archive: respx.Router) -> None:
    route = archive.route(path__regex=r"^/records/").respond(404)

    # 93 days, one more than the default INGEST_MAX_DAYS.
    response = client.post(
        "/internal/ingest",
        headers=AUTH,
        json={"start_date": "2026-09-01", "end_date": "2026-12-02"},
    )

    assert response.status_code == 422
    _assert_envelope(response, "validation_failed")
    assert not route.called


def test_ingest_upstream_failure_returns_502_envelope(
    client: TestClient, archive: respx.Router, isolated_migrated_engine: Engine
) -> None:
    archive.route(path__regex=r"^/records/").respond(403)

    response = client.post(
        "/internal/ingest",
        headers=AUTH,
        json={"start_date": "2026-12-01", "end_date": "2026-12-01"},
    )

    assert response.status_code == 502
    _assert_envelope(response, "upstream_error")
    with Session(isolated_migrated_engine) as session:
        assert list_observations_between(session, date(2026, 12, 1), date(2026, 12, 1)) == []


def test_ingest_unknown_body_field_returns_422(client: TestClient, archive: respx.Router) -> None:
    route = archive.route(path__regex=r"^/records/").respond(404)

    response = client.post("/internal/ingest", headers=AUTH, json={"days": 7})

    assert response.status_code == 422
    assert not route.called
