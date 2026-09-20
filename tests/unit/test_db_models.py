"""Tier 1 unit tests for the ORM schema.

These read SQLAlchemy metadata only: no database is involved. They exist to
pin the schema to spec section 4, so a careless model edit fails here rather
than in a migration review.
"""

from __future__ import annotations

from sqlalchemy import (
    REAL,
    Boolean,
    Date,
    DateTime,
    Double,
    Integer,
    SmallInteger,
    Table,
    Text,
    Uuid,
)

from aerocast.db.models import Base, DriftRun, Forecast, ForecastRun, Observation, Station

MEASUREMENT_COLUMNS = ("pm25", "pm10", "no2", "so2", "o3", "co", "aqi")


def _table(name: str) -> Table:
    return Base.metadata.tables[name]


def test_metadata_declares_exactly_the_five_specified_tables() -> None:
    assert set(Base.metadata.tables) == {
        "stations",
        "observations",
        "forecast_runs",
        "forecasts",
        "drift_runs",
    }


# --------------------------------------------------------------------------
# stations
# --------------------------------------------------------------------------


def test_stations_primary_key_is_the_model_station_index() -> None:
    table = _table("stations")

    assert [column.name for column in table.primary_key] == ["id"]
    assert isinstance(table.c.id.type, SmallInteger)


def test_stations_id_does_not_autoincrement() -> None:
    # The id is the model's station index, 0..9, not a surrogate key.
    assert Station.__table__.c.id.autoincrement is False


def test_stations_openaq_location_id_is_unique() -> None:
    table = _table("stations")

    assert isinstance(table.c.openaq_location_id.type, Integer)
    assert any(
        set(constraint.columns) == {table.c.openaq_location_id}
        for constraint in table.constraints
        if constraint.__class__.__name__ == "UniqueConstraint"
    )


def test_stations_stores_name_and_coordinates() -> None:
    table = _table("stations")

    assert isinstance(table.c.name.type, Text)
    assert isinstance(table.c.latitude.type, Double)
    assert isinstance(table.c.longitude.type, Double)


# --------------------------------------------------------------------------
# observations
# --------------------------------------------------------------------------


def test_observations_primary_key_is_station_and_date() -> None:
    table = _table("observations")

    assert [column.name for column in table.primary_key] == ["station_id", "obs_date"]


def test_observations_measurements_are_real_and_nullable() -> None:
    table = _table("observations")

    for name in MEASUREMENT_COLUMNS:
        column = table.c[name]
        assert isinstance(column.type, REAL), name
        assert column.nullable is True, name


def test_observations_imputed_defaults_to_false() -> None:
    column = _table("observations").c.imputed

    assert isinstance(column.type, Boolean)
    assert column.nullable is False
    assert column.server_default is not None


def test_observations_records_an_ingestion_timestamp_with_timezone() -> None:
    column = _table("observations").c.ingested_at

    assert isinstance(column.type, DateTime)
    assert column.type.timezone is True


def test_observations_station_id_references_stations() -> None:
    table = _table("observations")

    targets = {fk.target_fullname for fk in table.c.station_id.foreign_keys}
    assert targets == {"stations.id"}


def test_observations_is_indexed_on_obs_date() -> None:
    table = _table("observations")

    indexed = {tuple(column.name for column in index.columns) for index in table.indexes}
    assert ("obs_date",) in indexed


def test_observation_obs_date_is_a_date_not_a_timestamp() -> None:
    assert isinstance(Observation.__table__.c.obs_date.type, Date)


# --------------------------------------------------------------------------
# forecast_runs
# --------------------------------------------------------------------------


def test_forecast_runs_primary_key_is_a_uuid() -> None:
    table = _table("forecast_runs")

    assert [column.name for column in table.primary_key] == ["id"]
    assert isinstance(table.c.id.type, Uuid)


def test_forecast_runs_records_the_window_and_timing() -> None:
    table = _table("forecast_runs")

    assert isinstance(table.c.model_version.type, Text)
    assert isinstance(table.c.window_start.type, Date)
    assert isinstance(table.c.window_end.type, Date)
    assert isinstance(table.c.inference_ms.type, REAL)
    assert table.c.inference_ms.nullable is True
    assert table.c.generated_at.type.timezone is True


def test_forecast_runs_status_is_constrained_to_ok_or_failed() -> None:
    table = _table("forecast_runs")

    checks = [
        constraint
        for constraint in table.constraints
        if constraint.__class__.__name__ == "CheckConstraint"
    ]
    rendered = " ".join(str(check.sqltext) for check in checks)
    assert "ok" in rendered
    assert "failed" in rendered


def test_forecast_run_status_constants_match_the_spec() -> None:
    assert ForecastRun.STATUS_OK == "ok"
    assert ForecastRun.STATUS_FAILED == "failed"


# --------------------------------------------------------------------------
# forecasts
# --------------------------------------------------------------------------


def test_forecasts_primary_key_is_run_station_and_target_date() -> None:
    table = _table("forecasts")

    assert [column.name for column in table.primary_key] == [
        "run_id",
        "station_id",
        "target_date",
    ]


def test_forecasts_reference_their_run_and_station() -> None:
    table = _table("forecasts")

    assert {fk.target_fullname for fk in table.c.run_id.foreign_keys} == {"forecast_runs.id"}
    assert {fk.target_fullname for fk in table.c.station_id.foreign_keys} == {"stations.id"}


def test_forecasts_is_indexed_on_target_date() -> None:
    table = _table("forecasts")

    indexed = {tuple(column.name for column in index.columns) for index in table.indexes}
    assert ("target_date",) in indexed


def test_forecasts_store_a_predicted_value_and_band() -> None:
    table = _table("forecasts")

    assert isinstance(table.c.predicted_aqi.type, REAL)
    assert isinstance(table.c.aqi_band.type, Text)


def test_deleting_a_run_cascades_to_its_forecasts() -> None:
    # A run row is the unit of invalidation; orphan forecasts would be readable
    # through /forecast/history and silently wrong.
    table = Forecast.__table__

    ondelete = {fk.ondelete for fk in table.c.run_id.foreign_keys}
    assert ondelete == {"CASCADE"}


# --------------------------------------------------------------------------
# drift_runs
# --------------------------------------------------------------------------


def test_drift_runs_records_one_row_per_feature() -> None:
    table = _table("drift_runs")

    assert [column.name for column in table.primary_key] == ["id"]
    assert isinstance(table.c.id.type, Uuid)
    assert isinstance(table.c.feature.type, Text)


def test_drift_runs_stores_psi_ks_and_the_breach_flag() -> None:
    table = _table("drift_runs")

    assert isinstance(table.c.psi.type, REAL)
    assert isinstance(table.c.ks_stat.type, REAL)
    assert isinstance(table.c.ks_pvalue.type, REAL)
    assert isinstance(table.c.breached.type, Boolean)
    assert table.c.run_at.type.timezone is True
    assert isinstance(DriftRun.__table__.c.model_version.type, Text)
