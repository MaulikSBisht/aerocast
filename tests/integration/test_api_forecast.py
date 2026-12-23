"""Tier 2 tests for GET /forecast and GET /forecast/history, with R7's transparency fields."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from aerocast.api.dependencies import today_ist_dependency
from aerocast.data.repositories import (
    ForecastRecord,
    ObservationRecord,
    create_forecast_run,
    insert_forecasts,
    upsert_observations,
)
from aerocast.db.models import ForecastRun

TODAY = date(2026, 12, 22)
WINDOW_END = date(2026, 12, 18)
TARGETS = [WINDOW_END + timedelta(days=h) for h in range(1, 8)]


@pytest.fixture
def client(api_client: TestClient) -> TestClient:
    cast(FastAPI, api_client.app).dependency_overrides[today_ist_dependency] = lambda: TODAY
    return api_client


def _seed_run(
    engine: Engine,
    *,
    generated_at: datetime,
    status: str = ForecastRun.STATUS_OK,
    value: float = 150.0,
    window_end: date = WINDOW_END,
) -> uuid.UUID:
    with Session(engine) as session:
        failed = status == ForecastRun.STATUS_FAILED
        run = create_forecast_run(
            session,
            model_version="1.0.0",
            window_start=window_end - timedelta(days=29),
            window_end=window_end,
            status=status,
            inference_ms=None if failed else 4.0,
            generated_at=generated_at,
            failure_code="insufficient_data" if failed else None,
            imputed_days=None if failed else {station: station % 3 for station in range(10)},
        )
        if not failed:
            insert_forecasts(
                session,
                run.id,
                [
                    ForecastRecord(
                        station_id=station,
                        target_date=window_end + timedelta(days=h),
                        predicted_aqi=value + station,
                        aqi_band="Poor",
                    )
                    for station in range(10)
                    for h in range(1, 8)
                ],
            )
        session.commit()
        return run.id


def test_forecast_no_runs_returns_404_envelope(client: TestClient) -> None:
    response = client.get("/forecast")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_forecast_returns_latest_successful_run_ignoring_failed(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    ok = _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, 1, tzinfo=UTC))
    _seed_run(
        isolated_migrated_engine,
        generated_at=datetime(2026, 12, 22, 2, tzinfo=UTC),
        status=ForecastRun.STATUS_FAILED,
    )

    response = client.get("/forecast")

    assert response.status_code == 200
    body = response.json()
    assert body["run_id"] == str(ok)
    assert len(body["items"]) == 70
    assert {item["aqi_band"] for item in body["items"]} == {"Poor"}


def test_forecast_reports_data_through_and_aqi_method(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, tzinfo=UTC))

    body = client.get("/forecast").json()

    assert body["data_through"] == WINDOW_END.isoformat()
    assert body["window_start"] == (WINDOW_END - timedelta(days=29)).isoformat()
    assert body["aqi_method"] == "cpcb_style_daily_mean"
    assert body["model_version"] == "1.0.0"


def test_forecast_station_filter(client: TestClient, isolated_migrated_engine: Engine) -> None:
    _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, tzinfo=UTC))

    items = client.get("/forecast", params={"station": 4}).json()["items"]

    assert len(items) == 7
    assert {item["station"]["id"] for item in items} == {4}
    assert [item["target_date"] for item in items] == [day.isoformat() for day in TARGETS]


def test_forecast_date_filter(client: TestClient, isolated_migrated_engine: Engine) -> None:
    _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, tzinfo=UTC))

    items = client.get("/forecast", params={"date": "2026-12-21"}).json()["items"]

    assert len(items) == 10
    assert {item["target_date"] for item in items} == {"2026-12-21"}


@pytest.mark.parametrize("station", ["42", "-1", "abc"])
def test_forecast_unknown_station_returns_422(
    client: TestClient, isolated_migrated_engine: Engine, station: str
) -> None:
    _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, tzinfo=UTC))

    response = client.get("/forecast", params={"station": station})

    assert response.status_code == 422
    assert "error" in response.json()


def test_forecast_item_names_true_source_station(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, tzinfo=UTC))

    item = client.get("/forecast", params={"station": 3}).json()["items"][0]

    assert item["station"] == {
        "id": 3,
        "slot": "dwarka_sector8",
        "source_name": "Indirapuram, Ghaziabad - UPPCB",
        "source_location_id": 6924,
        "latitude": pytest.approx(28.646233),
        "longitude": pytest.approx(77.358075),
    }
    assert item["imputed_inputs"] == 0  # 3 % 3, as seeded
    assert item["co_source"] == "training_fill"


def test_forecast_wazirpur_reports_observed_co(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, tzinfo=UTC))

    item = client.get("/forecast", params={"station": 9}).json()["items"][0]

    assert item["station"]["slot"] == "wazirpur"
    assert item["co_source"] == "observed"
    assert item["imputed_inputs"] == 0


def test_forecast_lead_days_counts_from_today_ist(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, tzinfo=UTC))

    items = client.get("/forecast", params={"station": 0}).json()["items"]

    # Targets 12-19..12-25 seen from 12-22: three past days, today, three ahead.
    assert [item["lead_days"] for item in items] == [-3, -2, -1, 0, 1, 2, 3]


def test_history_requires_start_and_end(client: TestClient) -> None:
    for params in ({}, {"start": "2026-12-19"}, {"end": "2026-12-19"}):
        response = client.get("/forecast/history", params=params)

        assert response.status_code == 422
        assert "error" in response.json()


def test_history_range_over_92_days_returns_422(client: TestClient) -> None:
    response = client.get("/forecast/history", params={"start": "2026-09-01", "end": "2026-12-02"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_failed"


def test_history_start_after_end_returns_422(client: TestClient) -> None:
    response = client.get("/forecast/history", params={"start": "2026-12-20", "end": "2026-12-19"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_failed"


def test_history_includes_observed_aqi_when_present_else_null(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, tzinfo=UTC))
    with Session(isolated_migrated_engine) as session:
        upsert_observations(
            session,
            [
                ObservationRecord(station_id=0, obs_date=date(2026, 12, 19), aqi=210.0),
                ObservationRecord(station_id=0, obs_date=date(2026, 12, 20), aqi=None),
            ],
        )
        session.commit()

    response = client.get(
        "/forecast/history", params={"start": "2026-12-19", "end": "2026-12-21", "station": 0}
    )

    assert response.status_code == 200
    items = response.json()["items"]
    assert [(item["target_date"], item["observed_aqi"]) for item in items] == [
        ("2026-12-19", 210.0),
        ("2026-12-20", None),
        ("2026-12-21", None),
    ]
    assert items[0]["predicted_aqi"] == pytest.approx(150.0)
    assert items[0]["station"]["slot"] == "anand_vihar"
    assert items[0]["data_through"] == WINDOW_END.isoformat()


def test_history_lists_every_run_for_a_target_date(
    client: TestClient, isolated_migrated_engine: Engine
) -> None:
    older = _seed_run(
        isolated_migrated_engine,
        generated_at=datetime(2026, 12, 21, tzinfo=UTC),
        window_end=WINDOW_END - timedelta(days=1),
        value=100.0,
    )
    newer = _seed_run(isolated_migrated_engine, generated_at=datetime(2026, 12, 22, tzinfo=UTC))

    items = client.get(
        "/forecast/history", params={"start": "2026-12-19", "end": "2026-12-19", "station": 0}
    ).json()["items"]

    assert [(item["run_id"], item["lead_days_at_generation"]) for item in items] == [
        (str(older), -2),  # generated 12-21 IST for 12-19
        (str(newer), -3),
    ]


def test_model_info_lists_known_limitations(client: TestClient) -> None:
    body = client.get("/model-info").json()

    codes = [item["code"] for item in body["known_limitations"]]
    assert codes == [
        "shifted_stations",
        "co_input",
        "unsupported_metrics",
        "no_baseline",
        "aqi_method",
        "lead_time",
    ]
    assert all(item["title"] and item["text"] for item in body["known_limitations"])
