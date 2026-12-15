"""Tier 1 unit tests for the dependency reachability helpers.

These are what /ready calls, so api/ never imports SQLAlchemy or redis.
The reachable cases are covered by the tier 2 readiness tests.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from aerocast.core.registry import get_registry, model_is_loaded
from aerocast.data.cache import cache_is_reachable, get_client
from aerocast.data.repositories import database_is_reachable
from aerocast.db.session import (
    CONNECT_TIMEOUT_SECONDS,
    build_engine,
    build_session_factory,
)

UNREACHABLE_DB = "postgresql+psycopg://nobody:nothing@127.0.0.1:1/absent"
FIXTURE_BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"


def test_database_is_reachable_is_false_when_the_server_refuses() -> None:
    factory = build_session_factory(build_engine(UNREACHABLE_DB))

    assert database_is_reachable(factory) is False


def test_database_is_reachable_gives_up_quickly_when_the_server_is_unreachable() -> None:
    # Without a connect timeout this blocks on the OS default, which turns a
    # sleeping free-tier Postgres into a hung readiness probe.
    factory = build_session_factory(build_engine(UNREACHABLE_DB))

    started = time.perf_counter()
    database_is_reachable(factory)
    elapsed = time.perf_counter() - started

    assert elapsed < CONNECT_TIMEOUT_SECONDS * 3


def test_cache_is_reachable_is_false_when_the_server_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerocast.data import cache

    get_client.cache_clear()
    monkeypatch.setattr(cache, "get_client", lambda: cache.build_client("redis://127.0.0.1:1/0"))

    assert cache_is_reachable() is False


def test_model_is_loaded_is_true_for_a_valid_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    get_registry.cache_clear()
    monkeypatch.setenv("MODEL_DIR", str(FIXTURE_BUNDLE))
    from aerocast.config import get_settings

    get_settings.cache_clear()

    assert model_is_loaded() is True
    get_registry.cache_clear()


def test_model_is_loaded_is_false_when_the_bundle_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    get_registry.cache_clear()
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "absent"))
    from aerocast.config import get_settings

    get_settings.cache_clear()

    assert model_is_loaded() is False
    get_registry.cache_clear()
