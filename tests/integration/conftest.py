"""Tier 2 fixtures: a real ephemeral Postgres via testcontainers.

Docker Desktop must be running. These tests are never skipped when Docker is
absent: a missing dependency should fail loudly, not silently reduce coverage.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import fakeredis
import pytest
from alembic import command
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from aerocast.data import cache
from aerocast.db.session import build_session_factory, get_engine, get_session_factory
from aerocast.main import create_app

from .alembic_helpers import alembic_config
from .archive_helpers import BASE_URL

POSTGRES_IMAGE = "postgres:16-alpine"


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    """Start one Postgres container for the whole test session."""
    try:
        from testcontainers.community.postgres import PostgresContainer
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        pytest.fail(f"testcontainers is required for tier 2 tests: {exc}")

    try:
        with PostgresContainer(POSTGRES_IMAGE, driver="psycopg") as container:
            yield container.get_connection_url()
    except Exception as exc:  # pragma: no cover - environment failure
        pytest.fail(
            "MISSING DEPENDENCY: Docker. Tier 2 tests need Docker Desktop running "
            f"to start {POSTGRES_IMAGE}. Original error: {exc}"
        )


def _url_with_database(url: str, database: str) -> str:
    """Return the same server URL pointing at a different database."""
    # str() masks the password; the rendered form is what a driver needs.
    return make_url(url).set(database=database).render_as_string(hide_password=False)


@pytest.fixture
def empty_database_url(postgres_url: str) -> Iterator[str]:
    """Create a throwaway database, and drop it afterwards.

    Tests that run migrations need a database whose schema they fully own, so
    they cannot disturb the shared migrated one.
    """
    name = f"aerocast_mig_{uuid.uuid4().hex[:12]}"
    admin = create_engine(postgres_url, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{name}"'))
        yield _url_with_database(postgres_url, name)
    finally:
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture
def isolated_migrated_engine(empty_database_url: str) -> Iterator[Engine]:
    """A throwaway database migrated to head, owned entirely by one test.

    For tests that must really commit: the database is dropped afterwards, so
    nothing has to be cleaned up by hand.
    """
    command.upgrade(alembic_config(empty_database_url), "head")
    engine = create_engine(empty_database_url)
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def migrated_engine(postgres_url: str) -> Iterator[Engine]:
    """A database migrated to head, shared across the repository tests.

    The schema is built by Alembic rather than ``metadata.create_all``, so the
    tests exercise the migration that production will actually run.
    """
    name = "aerocast_repo"
    admin = create_engine(postgres_url, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    admin.dispose()

    url = _url_with_database(postgres_url, name)
    command.upgrade(alembic_config(url), "head")

    engine = create_engine(url)
    yield engine
    engine.dispose()


@pytest.fixture
def session(migrated_engine: Engine) -> Iterator[Session]:
    """A session whose work is rolled back, leaving the schema untouched.

    The session joins an outer transaction as a savepoint, so repository code
    under test can call ``commit()`` normally while the test still discards
    everything it wrote.
    """
    connection = migrated_engine.connect()
    transaction = connection.begin()
    factory = build_session_factory(migrated_engine)
    db_session = factory(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield db_session
    finally:
        db_session.close()
        transaction.rollback()
        connection.close()


def _clear_database_caches() -> None:
    if get_engine.cache_info().currsize:
        get_engine().dispose()
    get_engine.cache_clear()
    get_session_factory.cache_clear()


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    """A fresh in-memory Redis per test, decoding to ``str`` like the real client."""
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def api_client(
    isolated_migrated_engine: Engine,
    fake_redis: fakeredis.FakeRedis,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    """The wired app, backed by a throwaway migrated database, fakeredis and the fake archive.

    Routes commit for real, so the database is the per-test one that is dropped
    afterwards. Archive requests go to ``archive_helpers.BASE_URL`` for respx.
    The cache is fakeredis: on Windows an unreachable Redis costs a 2 s timeout
    per address, which every forecast read would otherwise pay.
    """
    monkeypatch.setattr(cache, "get_client", lambda: fake_redis)
    monkeypatch.setenv(
        "DATABASE_URL", isolated_migrated_engine.url.render_as_string(hide_password=False)
    )
    monkeypatch.setenv("OPENAQ_ARCHIVE_URL", BASE_URL)
    _clear_database_caches()
    try:
        with TestClient(create_app()) as client:
            yield client
    finally:
        _clear_database_caches()
