"""Tier 2 tests for the forecast job: real Postgres, the dummy model, training's fill table."""

from __future__ import annotations

import dataclasses
from datetime import date, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from aerocast.api.errors import InputOutOfRangeError, InsufficientDataError, ServiceUnavailableError
from aerocast.core.registry import MANIFEST_FILE, ModelRegistry, load_registry, read_pinned_version
from aerocast.core.training_fill import SLOTS, TrainingFill, load_training_fill
from aerocast.core.window import LOOKBACK_DAYS
from aerocast.data.forecast_job import run_forecast_job
from aerocast.data.repositories import (
    ObservationRecord,
    list_forecasts_for_run,
    upsert_observations,
)
from aerocast.db.models import ForecastRun

BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"
WINDOW = 30
END = date(2026, 12, 18)
FIRST = END - timedelta(days=WINDOW - 1 + LOOKBACK_DAYS)
WAZIRPUR = SLOTS.index("wazirpur")
# Plausible December levels, inside the dummy scaler's range and near training's season.
LEVELS = {"pm25": 120.0, "pm10": 220.0, "no2": 50.0, "so2": 12.0, "o3": 30.0, "co": 1.5}


@pytest.fixture(scope="module")
def dummy_registry() -> ModelRegistry:
    return load_registry(BUNDLE, version=read_pinned_version(BUNDLE / MANIFEST_FILE))


@pytest.fixture(scope="module")
def registry(dummy_registry: ModelRegistry) -> ModelRegistry:
    """The dummy bundle, with the real slot names the seeded stations carry."""
    metadata = dataclasses.replace(dummy_registry.metadata, station_order=SLOTS)
    return dataclasses.replace(dummy_registry, metadata=metadata)


@pytest.fixture(scope="module")
def fill() -> TrainingFill:
    return load_training_fill()


def _days(first: date, last: date) -> list[date]:
    return [first + timedelta(days=offset) for offset in range((last - first).days + 1)]


def _records(
    *, stations: range = range(10), first: date = FIRST, last: date = END, **levels: float
) -> list[ObservationRecord]:
    values = {**LEVELS, **levels}
    return [
        ObservationRecord(station_id=station, obs_date=day, **values)
        for station in stations
        for day in _days(first, last)
    ]


def _write(session: Session, records: list[ObservationRecord]) -> None:
    upsert_observations(session, records)


def _runs(session: Session) -> list[ForecastRun]:
    return list(session.scalars(select(ForecastRun)).all())


def test_forecast_job_persists_run_and_seventy_rows_with_bands(
    session: Session, registry: ModelRegistry, fill: TrainingFill
) -> None:
    _write(session, _records())

    outcome = run_forecast_job(session, registry, fill)

    assert outcome.error is None
    assert outcome.status == "ok"
    rows = list_forecasts_for_run(session, outcome.run_id)
    assert len(rows) == 70
    assert all(row.aqi_band for row in rows)
    run = session.get(ForecastRun, outcome.run_id)
    assert run is not None
    assert run.status == "ok"
    assert run.failure_code is None
    assert (run.window_start, run.window_end) == (END - timedelta(days=WINDOW - 1), END)


def test_forecast_job_target_dates_are_window_end_plus_one_to_seven(
    session: Session, registry: ModelRegistry, fill: TrainingFill
) -> None:
    _write(session, _records())

    outcome = run_forecast_job(session, registry, fill)

    expected = [END + timedelta(days=h) for h in range(1, 8)]
    assert list(outcome.target_dates) == expected
    rows = list_forecasts_for_run(session, outcome.run_id)
    assert sorted({row.target_date for row in rows}) == expected


def test_forecast_job_window_ends_on_latest_majority_date(
    session: Session, registry: ModelRegistry, fill: TrainingFill
) -> None:
    _write(session, _records())
    # One station publishes a day early; the window must not follow it.
    _write(
        session,
        _records(stations=range(1), first=END + timedelta(days=1), last=END + timedelta(days=1)),
    )

    outcome = run_forecast_job(session, registry, fill)

    assert outcome.window_end == END


def test_forecast_job_records_imputed_days_per_station(
    session: Session, registry: ModelRegistry, fill: TrainingFill
) -> None:
    records = [
        record.model_copy(update={"pm25": None})
        if record.station_id == 5
        and record.obs_date in (END - timedelta(days=10), END - timedelta(days=11))
        else record
        for record in _records()
    ]
    _write(session, records)

    outcome = run_forecast_job(session, registry, fill)

    assert outcome.imputed_days[5] == 2
    run = session.get(ForecastRun, outcome.run_id)
    assert run is not None
    assert run.imputed_days is not None
    assert run.imputed_days["5"] == 2
    assert run.imputed_days["0"] == 0


def test_forecast_job_dark_station_persists_failed_run_naming_station(
    session: Session, registry: ModelRegistry, fill: TrainingFill
) -> None:
    # D14: slot 3 publishes nothing for the last 4 days; the run is refused, not served.
    last_seen = END - timedelta(days=4)
    records = [r for r in _records() if not (r.station_id == 3 and r.obs_date > last_seen)]
    _write(session, records)

    outcome = run_forecast_job(session, registry, fill)

    assert isinstance(outcome.error, InsufficientDataError)
    assert outcome.status == "failed"
    detail = outcome.error.detail
    assert detail is not None
    assert detail["run_id"] == str(outcome.run_id)
    station = detail["stations"][0]
    assert station["station_id"] == 3
    assert "dwarka_sector8" in station["station"]
    assert "location 6924" in station["station"]
    assert station["imputed_days"] == 4
    assert station["last_observed"] == last_seen.isoformat()
    run = session.get(ForecastRun, outcome.run_id)
    assert run is not None
    assert (run.status, run.failure_code) == ("failed", "insufficient_data")
    assert run.failure_detail is not None
    assert run.failure_detail["stations"][0]["station_id"] == 3
    assert list_forecasts_for_run(session, outcome.run_id) == []


def test_forecast_job_guard_failure_persists_failed_run(
    session: Session, registry: ModelRegistry, fill: TrainingFill
) -> None:
    # F1 at Wazirpur: CO a thousandfold too small.
    records = [
        record.model_copy(update={"co": 0.0015}) if record.station_id == WAZIRPUR else record
        for record in _records()
    ]
    _write(session, records)

    outcome = run_forecast_job(session, registry, fill)

    assert isinstance(outcome.error, InputOutOfRangeError)
    run = session.get(ForecastRun, outcome.run_id)
    assert run is not None
    assert (run.status, run.failure_code) == ("failed", "input_out_of_range")
    assert run.failure_detail is not None
    assert run.failure_detail["feature"] == "co"


def test_forecast_job_station_table_mismatch_with_registry_raises(
    session: Session, dummy_registry: ModelRegistry, fill: TrainingFill
) -> None:
    _write(session, _records())

    with pytest.raises(ServiceUnavailableError, match="station"):
        run_forecast_job(session, dummy_registry, fill)

    assert _runs(session) == []


def test_forecast_job_no_observations_raises_without_run(
    session: Session, registry: ModelRegistry, fill: TrainingFill
) -> None:
    with pytest.raises(InsufficientDataError):
        run_forecast_job(session, registry, fill)

    assert _runs(session) == []
