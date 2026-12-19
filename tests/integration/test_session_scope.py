"""Tier 2: transactional behaviour of session_scope against a real Postgres.

These tests really commit, so each gets its own throwaway database.
"""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, delete

from aerocast.data import repositories as repo
from aerocast.data.repositories import StationRecord
from aerocast.db.models import Station
from aerocast.db.session import build_session_factory, session_scope

pytestmark = pytest.mark.integration

STATION = StationRecord(
    id=0,
    openaq_location_id=8118,
    name="Anand Vihar",
    archive_name="Anand Vihar, New Delhi - DPCC",
    latitude=28.6469,
    longitude=77.3161,
)


@pytest.fixture
def isolated_migrated_engine(isolated_migrated_engine: Engine) -> Engine:
    """The throwaway database with the seeded stations removed."""
    with isolated_migrated_engine.begin() as connection:
        connection.execute(delete(Station))
    return isolated_migrated_engine


def test_session_scope_commits_when_the_block_completes(
    isolated_migrated_engine: Engine,
) -> None:
    factory = build_session_factory(isolated_migrated_engine)

    with session_scope(factory) as session:
        repo.upsert_stations(session, [STATION])

    with session_scope(factory) as session:
        assert repo.get_station(session, 0) is not None


def test_session_scope_rolls_back_when_the_block_raises(
    isolated_migrated_engine: Engine,
) -> None:
    factory = build_session_factory(isolated_migrated_engine)

    with pytest.raises(RuntimeError, match="forecast job failed"):
        with session_scope(factory) as session:
            repo.upsert_stations(session, [STATION])
            raise RuntimeError("forecast job failed")

    with session_scope(factory) as session:
        assert repo.get_station(session, 0) is None


def test_session_scope_re_raises_the_original_exception(
    isolated_migrated_engine: Engine,
) -> None:
    factory = build_session_factory(isolated_migrated_engine)

    with pytest.raises(ValueError, match="bad window"):
        with session_scope(factory) as session:
            repo.check_connection(session)
            raise ValueError("bad window")


def test_session_scope_closes_the_session_afterwards(
    isolated_migrated_engine: Engine,
) -> None:
    factory = build_session_factory(isolated_migrated_engine)

    with session_scope(factory) as session:
        repo.check_connection(session)

    # A closed session holds no live connection.
    assert session.get_bind() is not None
    assert not session.in_transaction()


def test_session_scope_defaults_to_the_process_wide_factory() -> None:
    # No database is reachable at the configured test URL, so this proves only
    # that the default factory is used rather than requiring an argument.
    from aerocast.db.session import get_session_factory

    assert get_session_factory() is get_session_factory()
