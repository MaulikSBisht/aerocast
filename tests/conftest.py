"""Shared pytest configuration.

Supplies the required environment so ``Settings`` constructs in tests, and
guarantees the settings cache never leaks values between tests.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import fakeredis
import pytest

from aerocast.config import get_settings
from aerocast.data import cache

TEST_ENV: dict[str, str] = {
    "DATABASE_URL": "postgresql+psycopg://aerocast:aerocast@localhost:5432/aerocast_test",
    "REDIS_URL": "redis://localhost:6379/1",
    "INTERNAL_TOKEN": "test-internal-token",
    "MODEL_RELEASE_TAG": "model-v1.0.0",
    "LOG_LEVEL": "INFO",
    "ENVIRONMENT": "development",
    # The committed dummy bundle stands in for the real release, which CI
    # never has at test time.
    "MODEL_DIR": str(Path(__file__).resolve().parent / "fixtures" / "dummy_model"),
}


@pytest.fixture(scope="session", autouse=True)
def _session_env() -> Iterator[None]:
    """Set the required variables for the whole session."""
    patcher = pytest.MonkeyPatch()
    for key, value in TEST_ENV.items():
        patcher.setenv(key, value)
    yield
    patcher.undo()


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Iterator[None]:
    """Clear the settings cache either side of every test."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    """A fresh in-memory Redis per test, decoding to ``str`` like the real client."""
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture(autouse=True)
def _fake_cache(fake_redis: fakeredis.FakeRedis, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put fakeredis behind the process-wide client, so no test reaches a real Redis.

    On Windows an unreachable Redis times out (2 s per address) rather than
    refusing, which every cached read and rate-limited request would pay.
    Tests of the client itself call ``build_client`` or patch this again.
    """
    monkeypatch.setattr(cache, "get_client", lambda: fake_redis)
