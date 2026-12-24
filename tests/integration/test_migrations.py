"""Tier 2: Alembic migrations against a real Postgres.

Each test owns a throwaway database, so an upgrade/downgrade round trip here
cannot disturb the schema the repository tests rely on.
"""

from __future__ import annotations

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from aerocast.db.models import Base

from .alembic_helpers import alembic_config

pytestmark = pytest.mark.integration

EXPECTED_TABLES = {
    "stations",
    "observations",
    "forecast_runs",
    "forecasts",
    "drift_runs",
}


def _table_names(url: str) -> set[str]:
    engine = create_engine(url)
    try:
        return set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


def test_alembic_has_exactly_one_head() -> None:
    # Two heads mean a branch nobody merged, and `upgrade head` would fail.
    script = ScriptDirectory.from_config(alembic_config("postgresql+psycopg://unused/unused"))

    assert len(script.get_heads()) == 1


def test_upgrade_head_creates_every_specified_table(empty_database_url: str) -> None:
    command.upgrade(alembic_config(empty_database_url), "head")

    assert EXPECTED_TABLES <= _table_names(empty_database_url)


def test_upgrade_head_accepts_a_bare_postgresql_url(empty_database_url: str) -> None:
    """``alembic -x url=`` or a configured URL may be a provider's bare scheme (PLAN.md 7.2)."""
    bare = "postgresql://" + empty_database_url.partition("://")[2]

    command.upgrade(alembic_config(bare), "head")

    assert "alembic_version" in _table_names(empty_database_url)


def test_upgrade_head_records_its_version(empty_database_url: str) -> None:
    command.upgrade(alembic_config(empty_database_url), "head")

    assert "alembic_version" in _table_names(empty_database_url)


def test_upgrade_head_creates_the_specified_indexes(empty_database_url: str) -> None:
    command.upgrade(alembic_config(empty_database_url), "head")

    engine = create_engine(empty_database_url)
    try:
        inspector = inspect(engine)
        observation_indexes = {
            tuple(index["column_names"]) for index in inspector.get_indexes("observations")
        }
        forecast_indexes = {
            tuple(index["column_names"]) for index in inspector.get_indexes("forecasts")
        }
    finally:
        engine.dispose()

    assert ("obs_date",) in observation_indexes
    assert ("target_date",) in forecast_indexes


def test_downgrade_base_removes_every_table(empty_database_url: str) -> None:
    config = alembic_config(empty_database_url)
    command.upgrade(config, "head")

    command.downgrade(config, "base")

    remaining = _table_names(empty_database_url)
    assert remaining & EXPECTED_TABLES == set()


def test_upgrade_downgrade_upgrade_round_trip_restores_the_schema(
    empty_database_url: str,
) -> None:
    config = alembic_config(empty_database_url)

    command.upgrade(config, "head")
    command.downgrade(config, "base")
    command.upgrade(config, "head")

    assert EXPECTED_TABLES <= _table_names(empty_database_url)


def test_migration_leaves_no_difference_against_the_orm_metadata(
    empty_database_url: str,
) -> None:
    # The test that catches a model edited without a matching migration.
    command.upgrade(alembic_config(empty_database_url), "head")

    engine = create_engine(empty_database_url)
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(connection)
            diff = compare_metadata(context, Base.metadata)
    finally:
        engine.dispose()

    assert diff == [], f"migration and ORM metadata disagree: {diff}"


def test_forecast_runs_status_check_constraint_is_enforced(empty_database_url: str) -> None:
    command.upgrade(alembic_config(empty_database_url), "head")

    engine = create_engine(empty_database_url)
    try:
        inspector = inspect(engine)
        constraints = inspector.get_check_constraints("forecast_runs")
    finally:
        engine.dispose()

    rendered = " ".join(constraint["sqltext"] for constraint in constraints)
    assert "ok" in rendered
    assert "failed" in rendered


# The real release's dataset_info.json "station_order" (model-v1.0.0), and the
# location ID the training data for each slot was downloaded from.
STATION_ORDER = [
    "anand_vihar",
    "bawana",
    "chandni_chowk",
    "dwarka_sector8",
    "indirapuram",
    "lodhi_road",
    "loni",
    "rohini",
    "sector1_noida",
    "wazirpur",
]
TRAINING_IDS = [8472, 11603, 6931, 6924, 8235, 7005, 8239, 10831, 6980, 8915]


def _seeded_stations(url: str) -> list[tuple[int, str, str, int]]:
    command.upgrade(alembic_config(url), "head")
    engine = create_engine(url)
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text("SELECT id, name, archive_name, openaq_location_id FROM stations ORDER BY id")
            )
            return [(row[0], row[1], row[2], row[3]) for row in rows]
    finally:
        engine.dispose()


def test_migration_0002_seeds_ten_stations_matching_station_order(
    empty_database_url: str,
) -> None:
    rows = _seeded_stations(empty_database_url)

    assert [(row[0], row[1]) for row in rows] == list(enumerate(STATION_ORDER))


def test_migration_0002_seeds_training_ids_not_name_matched_ids(
    empty_database_url: str,
) -> None:
    rows = _seeded_stations(empty_database_url)

    assert [row[3] for row in rows] == TRAINING_IDS
    # Slot 0 is named anand_vihar but was trained on the Bawana station.
    assert rows[0][3] == 8472


def test_migration_0002_archive_name_recorded_for_every_station(
    empty_database_url: str,
) -> None:
    rows = _seeded_stations(empty_database_url)

    names = [row[2] for row in rows]
    assert len(names) == 10
    assert all(name.endswith((" - DPCC", " - IITM", " - UPPCB")) for name in names)
    assert names[0] == "Bawana, Delhi - DPCC"


def test_migration_round_trip_head_base_still_clean(empty_database_url: str) -> None:
    config = alembic_config(empty_database_url)
    command.upgrade(config, "head")
    command.downgrade(config, "base")
    assert _table_names(empty_database_url) & EXPECTED_TABLES == set()

    rows = _seeded_stations(empty_database_url)

    assert len(rows) == 10


def _observation_columns(url: str) -> dict[str, dict[str, object]]:
    engine = create_engine(url)
    try:
        return {c["name"]: c for c in inspect(engine).get_columns("observations")}
    finally:
        engine.dispose()


def test_migration_0003_drops_observations_imputed(empty_database_url: str) -> None:
    command.upgrade(alembic_config(empty_database_url), "head")

    assert "imputed" not in _observation_columns(empty_database_url)


def test_migration_0003_downgrade_restores_imputed_false(empty_database_url: str) -> None:
    config = alembic_config(empty_database_url)
    command.upgrade(config, "head")
    # 0003's parent: undoes 0003 and every later migration.
    command.downgrade(config, "7f3a9c1e5b20")

    column = _observation_columns(empty_database_url)["imputed"]
    assert column["nullable"] is False
    assert "false" in str(column["default"]).lower()


def _forecast_run_columns(url: str) -> dict[str, dict[str, object]]:
    engine = create_engine(url)
    try:
        return {c["name"]: c for c in inspect(engine).get_columns("forecast_runs")}
    finally:
        engine.dispose()


def test_migration_0004_adds_forecast_run_outcome_columns(empty_database_url: str) -> None:
    config = alembic_config(empty_database_url)
    command.upgrade(config, "head")

    columns = _forecast_run_columns(empty_database_url)
    assert {"failure_code", "failure_detail", "imputed_days"} <= set(columns)
    assert all(
        columns[name]["nullable"] for name in ("failure_code", "failure_detail", "imputed_days")
    )
    assert str(columns["failure_detail"]["type"]) == "JSONB"

    command.downgrade(config, "b4e1d27c9a03")
    assert not {"failure_code", "failure_detail", "imputed_days"} & set(
        _forecast_run_columns(empty_database_url)
    )


@pytest.mark.parametrize(
    ("status", "failure_code"), [("failed", None), ("ok", "insufficient_data")]
)
def test_forecast_runs_failed_requires_failure_code(
    empty_database_url: str, status: str, failure_code: str | None
) -> None:
    command.upgrade(alembic_config(empty_database_url), "head")
    engine = create_engine(empty_database_url)
    try:
        with pytest.raises(IntegrityError), engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO forecast_runs (id, model_version, window_start, window_end, "
                    "status, failure_code) VALUES (gen_random_uuid(), 'v', '2026-12-01', "
                    "'2026-12-30', :status, :code)"
                ),
                {"status": status, "code": failure_code},
            )
    finally:
        engine.dispose()


# --------------------------------------------------------------------------
# 0005: drift run explanations (PLAN.md 6.4)
# --------------------------------------------------------------------------

DRIFT_EXPLANATION = ("z_30d", "z_7d", "n_observations", "psi_observations", "reason")
DRIFT_STATISTICS = ("psi", "ks_stat", "ks_pvalue")


def _drift_run_columns(url: str) -> dict[str, dict[str, object]]:
    engine = create_engine(url)
    try:
        return {c["name"]: c for c in inspect(engine).get_columns("drift_runs")}
    finally:
        engine.dispose()


def test_migration_0005_adds_drift_explanation_columns(empty_database_url: str) -> None:
    config = alembic_config(empty_database_url)
    command.upgrade(config, "head")

    columns = _drift_run_columns(empty_database_url)
    assert set(DRIFT_EXPLANATION) <= set(columns)
    assert all(columns[name]["nullable"] for name in DRIFT_EXPLANATION + DRIFT_STATISTICS)

    command.downgrade(config, "c8f2a61d0e47")
    columns = _drift_run_columns(empty_database_url)
    assert not set(DRIFT_EXPLANATION) & set(columns)
    assert not any(columns[name]["nullable"] for name in DRIFT_STATISTICS)


def test_migration_0005_downgrade_refuses_rows_with_null_statistics(
    empty_database_url: str,
) -> None:
    config = alembic_config(empty_database_url)
    command.upgrade(config, "head")
    engine = create_engine(empty_database_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO drift_runs (id, model_version, feature, breached, reason) "
                    "VALUES (gen_random_uuid(), 'v', 'so2', false, "
                    "'no observations in the 30-day window')"
                )
            )
    finally:
        engine.dispose()

    with pytest.raises(RuntimeError, match="null drift statistics"):
        command.downgrade(config, "c8f2a61d0e47")
