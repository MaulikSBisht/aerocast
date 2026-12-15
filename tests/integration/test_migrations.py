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
from sqlalchemy import create_engine, inspect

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
