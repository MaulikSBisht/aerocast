"""Tier 1 unit tests for engine and session construction.

SQLAlchemy connects lazily, so building an engine here touches no database.
Transactional behaviour is covered by the tier 2 tests.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy import Engine

from aerocast.db.session import (
    build_engine,
    build_session_factory,
    get_engine,
    get_session_factory,
)

URL = "postgresql+psycopg://aerocast:secret@db.example.com:5432/aerocast"


@pytest.fixture(autouse=True)
def _clear_engine_cache() -> Iterator[None]:
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    yield
    get_engine.cache_clear()
    get_session_factory.cache_clear()


def test_build_engine_targets_the_supplied_url() -> None:
    engine = build_engine(URL)

    assert engine.url.database == "aerocast"
    assert engine.url.host == "db.example.com"


def test_build_engine_uses_the_psycopg3_driver() -> None:
    # psycopg2 is not a dependency; resolving to it would fail at connect time.
    assert build_engine(URL).url.drivername == "postgresql+psycopg"


def test_build_engine_enables_pool_pre_ping() -> None:
    # Neon's free tier drops idle connections; without pre-ping the first
    # query after a sleep fails instead of reconnecting.
    assert build_engine(URL).pool._pre_ping is True


def test_build_engine_does_not_echo_sql_by_default() -> None:
    assert build_engine(URL).echo is False


def test_build_session_factory_binds_to_the_engine() -> None:
    engine = build_engine(URL)

    factory = build_session_factory(engine)

    assert factory.kw["bind"] is engine


def test_build_session_factory_keeps_attributes_readable_after_commit() -> None:
    # expire_on_commit would force a refetch on attribute access after commit,
    # which fails once the session's scope has closed.
    factory = build_session_factory(build_engine(URL))

    assert factory.kw["expire_on_commit"] is False


def test_get_engine_is_cached() -> None:
    assert get_engine() is get_engine()


def test_get_engine_reads_the_url_from_settings() -> None:
    engine: Engine = get_engine()

    assert engine.url.drivername == "postgresql+psycopg"
    assert engine.url.database == "aerocast_test"


def test_get_session_factory_is_cached_and_bound_to_the_cached_engine() -> None:
    factory = get_session_factory()

    assert factory is get_session_factory()
    assert factory.kw["bind"] is get_engine()
