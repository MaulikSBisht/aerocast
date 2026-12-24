"""Tier 2: repository functions against a real Postgres.

Every test runs inside a transaction that is rolled back, so the shared
migrated schema is never mutated.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from aerocast.data import repositories as repo
from aerocast.data.repositories import (
    DriftRecord,
    ForecastRecord,
    ObservationRecord,
    StationRecord,
)
from aerocast.db.models import ForecastRun, Observation, Station

pytestmark = pytest.mark.integration


@pytest.fixture
def session(session: Session) -> Session:
    """The shared session with the seeded stations cleared, inside its rollback."""
    session.execute(delete(Station))
    return session


def _station(index: int) -> StationRecord:
    return StationRecord(
        id=index,
        openaq_location_id=8000 + index,
        name=f"Station {index}",
        archive_name=f"Archive station {index}",
        latitude=28.0 + index / 100,
        longitude=77.0 + index / 100,
    )


@pytest.fixture
def stations(session: Session) -> list[StationRecord]:
    records = [_station(index) for index in range(3)]
    repo.upsert_stations(session, records)
    session.flush()
    return records


# --------------------------------------------------------------------------
# connectivity
# --------------------------------------------------------------------------


def test_check_connection_succeeds_against_a_live_database(session: Session) -> None:
    assert repo.check_connection(session) is True


# --------------------------------------------------------------------------
# stations
# --------------------------------------------------------------------------


def test_upsert_stations_inserts_every_new_row(session: Session) -> None:
    written = repo.upsert_stations(session, [_station(0), _station(1)])

    assert written == 2
    assert len(repo.list_stations(session)) == 2


def test_upsert_stations_updates_an_existing_row_in_place(session: Session) -> None:
    repo.upsert_stations(session, [_station(0)])

    renamed = StationRecord(
        id=0,
        openaq_location_id=8000,
        name="Renamed",
        archive_name="Renamed",
        latitude=1.0,
        longitude=2.0,
    )
    repo.upsert_stations(session, [renamed])

    stored = repo.get_station(session, 0)
    assert stored is not None
    assert stored.name == "Renamed"
    assert len(repo.list_stations(session)) == 1


def test_upsert_stations_is_idempotent_when_replayed(session: Session) -> None:
    records = [_station(0), _station(1)]

    repo.upsert_stations(session, records)
    repo.upsert_stations(session, records)

    assert len(repo.list_stations(session)) == 2


def test_upsert_stations_with_no_records_writes_nothing(session: Session) -> None:
    assert repo.upsert_stations(session, []) == 0


def test_list_stations_is_ordered_by_station_index(session: Session) -> None:
    repo.upsert_stations(session, [_station(2), _station(0), _station(1)])

    assert [station.id for station in repo.list_stations(session)] == [0, 1, 2]


def test_get_station_returns_none_for_an_unknown_index(session: Session) -> None:
    assert repo.get_station(session, 99) is None


# --------------------------------------------------------------------------
# observations
# --------------------------------------------------------------------------


def test_upsert_observations_inserts_every_new_row(
    session: Session, stations: list[StationRecord]
) -> None:
    written = repo.upsert_observations(
        session,
        [
            ObservationRecord(station_id=0, obs_date=date(2026, 9, 1), pm25=10.0),
            ObservationRecord(station_id=1, obs_date=date(2026, 9, 1), pm25=20.0),
        ],
    )

    assert written == 2


def test_upsert_observations_replaces_the_values_for_an_existing_day(
    session: Session, stations: list[StationRecord]
) -> None:
    day = date(2026, 9, 1)
    repo.upsert_observations(session, [ObservationRecord(station_id=0, obs_date=day, pm25=10.0)])

    repo.upsert_observations(session, [ObservationRecord(station_id=0, obs_date=day, pm25=99.0)])

    rows = repo.list_observations_between(session, day, day)
    assert len(rows) == 1
    assert rows[0].pm25 == pytest.approx(99.0)


def test_upsert_observations_is_idempotent_when_replayed(
    session: Session, stations: list[StationRecord]
) -> None:
    records = [
        ObservationRecord(station_id=0, obs_date=date(2026, 9, 1), pm25=10.0),
        ObservationRecord(station_id=0, obs_date=date(2026, 9, 2), pm25=11.0),
    ]

    repo.upsert_observations(session, records)
    repo.upsert_observations(session, records)

    rows = repo.list_observations_between(session, date(2026, 9, 1), date(2026, 9, 2))
    assert len(rows) == 2


def test_upsert_observations_for_an_unknown_station_violates_the_foreign_key(
    session: Session, stations: list[StationRecord]
) -> None:
    with pytest.raises(IntegrityError):
        repo.upsert_observations(
            session, [ObservationRecord(station_id=99, obs_date=date(2026, 9, 1))]
        )
        session.flush()


def test_upsert_observations_with_no_records_writes_nothing(session: Session) -> None:
    assert repo.upsert_observations(session, []) == 0


def test_list_observations_between_includes_both_bounds(
    session: Session, stations: list[StationRecord]
) -> None:
    repo.upsert_observations(
        session,
        [ObservationRecord(station_id=0, obs_date=date(2026, 9, day)) for day in (1, 2, 3, 4)],
    )

    rows = repo.list_observations_between(session, date(2026, 9, 2), date(2026, 9, 3))

    assert [row.obs_date for row in rows] == [date(2026, 9, 2), date(2026, 9, 3)]


def test_list_observations_between_can_filter_to_one_station(
    session: Session, stations: list[StationRecord]
) -> None:
    day = date(2026, 9, 1)
    repo.upsert_observations(
        session,
        [
            ObservationRecord(station_id=0, obs_date=day),
            ObservationRecord(station_id=1, obs_date=day),
        ],
    )

    rows = repo.list_observations_between(session, day, day, station_id=1)

    assert [row.station_id for row in rows] == [1]


def test_list_observations_between_is_ordered_by_station_then_date(
    session: Session, stations: list[StationRecord]
) -> None:
    repo.upsert_observations(
        session,
        [
            ObservationRecord(station_id=1, obs_date=date(2026, 9, 2)),
            ObservationRecord(station_id=0, obs_date=date(2026, 9, 2)),
            ObservationRecord(station_id=1, obs_date=date(2026, 9, 1)),
            ObservationRecord(station_id=0, obs_date=date(2026, 9, 1)),
        ],
    )

    rows = repo.list_observations_between(session, date(2026, 9, 1), date(2026, 9, 2))

    assert [(row.station_id, row.obs_date.day) for row in rows] == [
        (0, 1),
        (0, 2),
        (1, 1),
        (1, 2),
    ]


def test_latest_observation_date_is_none_when_there_are_no_observations(
    session: Session,
) -> None:
    assert repo.latest_observation_date(session) is None


def test_latest_observation_date_returns_the_most_recent_day(
    session: Session, stations: list[StationRecord]
) -> None:
    repo.upsert_observations(
        session,
        [
            ObservationRecord(station_id=0, obs_date=date(2026, 9, 1)),
            ObservationRecord(station_id=0, obs_date=date(2026, 9, 7)),
            ObservationRecord(station_id=1, obs_date=date(2026, 9, 3)),
        ],
    )

    assert repo.latest_observation_date(session) == date(2026, 9, 7)


def test_latest_ingested_at_is_none_when_there_are_no_observations(session: Session) -> None:
    assert repo.latest_ingested_at(session) is None


def test_latest_ingested_at_returns_the_newest_write(
    session: Session, stations: list[StationRecord]
) -> None:
    repo.upsert_observations(session, [ObservationRecord(station_id=0, obs_date=date(2026, 9, 1))])
    newest = session.execute(select(func.max(Observation.ingested_at))).scalar_one()

    assert repo.latest_ingested_at(session) == newest


# --------------------------------------------------------------------------
# forecast runs and forecasts
# --------------------------------------------------------------------------


def _create_run(
    session: Session, *, status: str = ForecastRun.STATUS_OK, generated_at: datetime | None = None
) -> ForecastRun:
    return repo.create_forecast_run(
        session,
        model_version="1.0.0",
        window_start=date(2026, 8, 3),
        window_end=date(2026, 9, 1),
        status=status,
        inference_ms=12.5,
        generated_at=generated_at,
        # A failed run must name its failure (migration 0004).
        failure_code="insufficient_data" if status == ForecastRun.STATUS_FAILED else None,
    )


def test_create_forecast_run_assigns_an_id_and_timestamp(session: Session) -> None:
    run = _create_run(session)

    assert isinstance(run.id, uuid.UUID)
    assert run.generated_at is not None
    assert run.status == ForecastRun.STATUS_OK


def test_create_forecast_run_rejects_a_status_outside_the_check_constraint(
    session: Session,
) -> None:
    with pytest.raises(IntegrityError):
        _create_run(session, status="maybe")
        session.flush()


def test_insert_forecasts_writes_one_row_per_station_and_date(
    session: Session, stations: list[StationRecord]
) -> None:
    run = _create_run(session)

    written = repo.insert_forecasts(
        session,
        run.id,
        [
            ForecastRecord(
                station_id=station,
                target_date=date(2026, 9, 2),
                predicted_aqi=100.0 + station,
                aqi_band="Moderate",
            )
            for station in range(3)
        ],
    )

    assert written == 3
    assert len(repo.list_forecasts_for_run(session, run.id)) == 3


def test_insert_forecasts_with_no_records_writes_nothing(session: Session) -> None:
    run = _create_run(session)

    assert repo.insert_forecasts(session, run.id, []) == 0


def test_list_forecasts_for_run_can_filter_to_one_station(
    session: Session, stations: list[StationRecord]
) -> None:
    run = _create_run(session)
    repo.insert_forecasts(
        session,
        run.id,
        [
            ForecastRecord(
                station_id=station,
                target_date=date(2026, 9, 2),
                predicted_aqi=1.0,
                aqi_band="Good",
            )
            for station in range(3)
        ],
    )

    rows = repo.list_forecasts_for_run(session, run.id, station_id=2)

    assert [row.station_id for row in rows] == [2]


def test_latest_successful_run_returns_none_when_there_are_no_runs(session: Session) -> None:
    assert repo.latest_successful_run(session) is None


def test_latest_successful_run_ignores_failed_runs(session: Session) -> None:
    _create_run(
        session,
        status=ForecastRun.STATUS_FAILED,
        generated_at=datetime(2026, 9, 5, tzinfo=UTC),
    )

    assert repo.latest_successful_run(session) is None


def test_latest_successful_run_returns_the_most_recently_generated(session: Session) -> None:
    _create_run(session, generated_at=datetime(2026, 9, 1, tzinfo=UTC))
    newest = _create_run(session, generated_at=datetime(2026, 9, 5, tzinfo=UTC))
    _create_run(session, generated_at=datetime(2026, 9, 3, tzinfo=UTC))

    latest = repo.latest_successful_run(session)

    assert latest is not None
    assert latest.id == newest.id


def test_list_forecast_history_filters_by_target_date_range(
    session: Session, stations: list[StationRecord]
) -> None:
    run = _create_run(session)
    repo.insert_forecasts(
        session,
        run.id,
        [
            ForecastRecord(
                station_id=0,
                target_date=date(2026, 9, day),
                predicted_aqi=1.0,
                aqi_band="Good",
            )
            for day in (1, 2, 3, 4)
        ],
    )

    rows = repo.list_forecast_history(session, date(2026, 9, 2), date(2026, 9, 3))

    assert [row.target_date.day for row in rows] == [2, 3]


def test_list_forecast_history_can_filter_to_one_station(
    session: Session, stations: list[StationRecord]
) -> None:
    run = _create_run(session)
    day = date(2026, 9, 2)
    repo.insert_forecasts(
        session,
        run.id,
        [
            ForecastRecord(station_id=station, target_date=day, predicted_aqi=1.0, aqi_band="Good")
            for station in range(3)
        ],
    )

    rows = repo.list_forecast_history(session, day, day, station_id=1)

    assert [row.station_id for row in rows] == [1]


def test_deleting_a_run_cascades_to_its_forecasts(
    session: Session, stations: list[StationRecord]
) -> None:
    run = _create_run(session)
    repo.insert_forecasts(
        session,
        run.id,
        [
            ForecastRecord(
                station_id=0, target_date=date(2026, 9, 2), predicted_aqi=1.0, aqi_band="Good"
            )
        ],
    )
    session.flush()

    deleted = repo.delete_forecast_run(session, run.id)

    assert deleted == 1
    assert repo.list_forecasts_for_run(session, run.id) == []


def test_delete_forecast_run_reports_zero_for_an_unknown_run(session: Session) -> None:
    assert repo.delete_forecast_run(session, uuid.uuid4()) == 0


# --------------------------------------------------------------------------
# drift
# --------------------------------------------------------------------------


def test_insert_drift_results_writes_one_row_per_feature(session: Session) -> None:
    written = repo.insert_drift_results(
        session,
        model_version="1.0.0",
        records=[
            DriftRecord(
                feature="pm25",
                psi=0.1,
                ks_stat=0.05,
                ks_pvalue=0.4,
                breached=False,
                reason="fixture",
            ),
            DriftRecord(
                feature="no2",
                psi=0.3,
                ks_stat=0.2,
                ks_pvalue=0.001,
                breached=True,
                reason="fixture",
            ),
        ],
    )

    assert written == 2


def test_insert_drift_results_stores_reason_and_z_scores(session: Session) -> None:
    record = DriftRecord(
        feature="co",
        psi=4.1,
        ks_stat=0.6,
        ks_pvalue=0.0,
        breached=True,
        z_30d=3.4,
        z_7d=5.2,
        n_observations=290,
        psi_observations=870,
        reason="breach: z_30d 3.40 > 3; z_7d 5.20 > 3; psi 4.100 > 0.25 over 870 observations",
    )

    repo.insert_drift_results(session, model_version="1.0.0", records=[record])

    (row,) = repo.latest_drift_results(session)
    assert (row.z_30d, row.z_7d, row.n_observations, row.psi_observations) == pytest.approx(
        (3.4, 5.2, 290, 870)
    )
    assert row.reason == record.reason


def test_insert_drift_results_stores_a_vanishing_pvalue_as_zero(session: Session) -> None:
    record = DriftRecord(
        feature="no2", psi=11.7, ks_stat=0.98, ks_pvalue=1.26e-248, breached=True, reason="r"
    )

    repo.insert_drift_results(session, model_version="1.0.0", records=[record])

    (row,) = repo.latest_drift_results(session)
    assert row.ks_pvalue == 0.0


def test_insert_drift_results_allows_null_stats_for_empty_feature(session: Session) -> None:
    record = DriftRecord(
        feature="so2",
        breached=False,
        n_observations=0,
        psi_observations=0,
        reason="no observations in the 30-day window",
    )

    repo.insert_drift_results(session, model_version="1.0.0", records=[record])

    (row,) = repo.latest_drift_results(session)
    assert (row.psi, row.ks_stat, row.ks_pvalue, row.z_30d, row.z_7d) == (None,) * 5
    assert row.reason == "no observations in the 30-day window"


def test_insert_drift_results_with_no_records_writes_nothing(session: Session) -> None:
    assert repo.insert_drift_results(session, model_version="1.0.0", records=[]) == 0


def test_latest_drift_results_returns_only_the_most_recent_run(session: Session) -> None:
    older = datetime(2026, 9, 1, tzinfo=UTC)
    newer = datetime(2026, 9, 2, tzinfo=UTC)
    repo.insert_drift_results(
        session,
        model_version="1.0.0",
        records=[
            DriftRecord(
                feature="pm25",
                psi=0.1,
                ks_stat=0.0,
                ks_pvalue=0.5,
                breached=False,
                reason="fixture",
            )
        ],
        run_at=older,
    )
    repo.insert_drift_results(
        session,
        model_version="1.0.0",
        records=[
            DriftRecord(
                feature="pm25",
                psi=0.9,
                ks_stat=0.4,
                ks_pvalue=0.001,
                breached=True,
                reason="fixture",
            ),
            DriftRecord(
                feature="no2", psi=0.2, ks_stat=0.1, ks_pvalue=0.2, breached=False, reason="fixture"
            ),
        ],
        run_at=newer,
    )

    rows = repo.latest_drift_results(session)

    assert {row.feature for row in rows} == {"pm25", "no2"}
    assert all(row.run_at == newer for row in rows)


def test_latest_drift_results_is_empty_when_no_drift_has_run(session: Session) -> None:
    assert repo.latest_drift_results(session) == []


def test_create_forecast_run_failed_stores_failure_code_and_detail(session: Session) -> None:
    run = repo.create_forecast_run(
        session,
        model_version="1.0.0",
        window_start=date(2026, 8, 3),
        window_end=date(2026, 9, 1),
        status=ForecastRun.STATUS_FAILED,
        failure_code="insufficient_data",
        failure_detail={"stations": [{"station_id": 3, "name": "indirapuram"}]},
    )
    session.expire_all()

    stored = session.get(ForecastRun, run.id)
    assert stored is not None
    assert stored.failure_code == "insufficient_data"
    assert stored.failure_detail == {"stations": [{"station_id": 3, "name": "indirapuram"}]}
    assert stored.inference_ms is None


def test_create_forecast_run_stores_imputed_days(session: Session) -> None:
    run = repo.create_forecast_run(
        session,
        model_version="1.0.0",
        window_start=date(2026, 8, 3),
        window_end=date(2026, 9, 1),
        status=ForecastRun.STATUS_OK,
        inference_ms=3.0,
        imputed_days={0: 1, 3: 3},
    )
    session.expire_all()

    stored = session.get(ForecastRun, run.id)
    assert stored is not None
    assert stored.imputed_days == {"0": 1, "3": 3}
    assert stored.failure_code is None


def test_list_forecast_history_with_runs_pairs_each_row_with_its_run(
    session: Session, stations: list[StationRecord]
) -> None:
    day = date(2026, 9, 2)
    older = _create_run(session, generated_at=datetime(2026, 8, 30, tzinfo=UTC))
    newer = _create_run(session, generated_at=datetime(2026, 8, 31, tzinfo=UTC))
    for run, value in ((older, 10.0), (newer, 20.0)):
        repo.insert_forecasts(
            session,
            run.id,
            [ForecastRecord(station_id=0, target_date=day, predicted_aqi=value, aqi_band="Good")],
        )

    pairs = repo.list_forecast_history_with_runs(session, day, day)

    # No dedupe: every run's prediction for the date, oldest run first.
    assert [(forecast.predicted_aqi, run.id) for forecast, run in pairs] == [
        (10.0, older.id),
        (20.0, newer.id),
    ]


def test_list_forecast_history_with_runs_filters_station_and_dates(
    session: Session, stations: list[StationRecord]
) -> None:
    run = _create_run(session)
    repo.insert_forecasts(
        session,
        run.id,
        [
            ForecastRecord(
                station_id=station,
                target_date=date(2026, 9, day),
                predicted_aqi=1.0,
                aqi_band="Good",
            )
            for station in range(3)
            for day in (1, 2, 3)
        ],
    )

    pairs = repo.list_forecast_history_with_runs(
        session, date(2026, 9, 2), date(2026, 9, 3), station_id=1
    )

    assert [(f.station_id, f.target_date.day) for f, _ in pairs] == [(1, 2), (1, 3)]


def test_observed_aqi_between_maps_station_days_including_null(
    session: Session, stations: list[StationRecord]
) -> None:
    repo.upsert_observations(
        session,
        [
            ObservationRecord(station_id=0, obs_date=date(2026, 9, 1), aqi=150.0),
            ObservationRecord(station_id=1, obs_date=date(2026, 9, 1), aqi=None),
            ObservationRecord(station_id=0, obs_date=date(2026, 9, 9), aqi=90.0),
        ],
    )

    observed = repo.observed_aqi_between(session, date(2026, 9, 1), date(2026, 9, 2))

    assert observed == {(0, date(2026, 9, 1)): 150.0, (1, date(2026, 9, 1)): None}


def test_observed_aqi_between_can_filter_to_one_station(
    session: Session, stations: list[StationRecord]
) -> None:
    repo.upsert_observations(
        session,
        [
            ObservationRecord(station_id=station, obs_date=date(2026, 9, 1), aqi=100.0)
            for station in range(3)
        ],
    )

    observed = repo.observed_aqi_between(session, date(2026, 9, 1), date(2026, 9, 1), station_id=2)

    assert observed == {(2, date(2026, 9, 1)): 100.0}
