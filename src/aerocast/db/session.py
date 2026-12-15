"""Engine and session construction.

Sync SQLAlchemy, per the design decision recorded for this service: the
workload is a daily batch plus light reads, and sync keeps the driver and the
debugger simple.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from aerocast.config import get_settings

# A 256 MB Fly machine serving a daily batch plus light reads does not need a
# wide pool, and the managed Postgres free tier caps connections tightly.
_POOL_SIZE = 5
_MAX_OVERFLOW = 2
_POOL_RECYCLE_SECONDS = 1800

# Seconds to wait for a TCP connection. Without this, a sleeping free-tier
# Postgres hangs the readiness probe on the OS default instead of being
# reported as down.
CONNECT_TIMEOUT_SECONDS = 5


def build_engine(url: str, *, echo: bool = False) -> Engine:
    """Create an engine for the given database URL.

    Args:
        url: A SQLAlchemy database URL.
        echo: Whether to log every statement. Off outside local debugging.

    Returns:
        The configured engine. No connection is opened until first use.
    """
    return create_engine(
        url,
        echo=echo,
        # The managed free tier drops idle connections; without this the first
        # query after an idle period raises instead of reconnecting.
        pool_pre_ping=True,
        pool_size=_POOL_SIZE,
        max_overflow=_MAX_OVERFLOW,
        pool_recycle=_POOL_RECYCLE_SECONDS,
        connect_args={"connect_timeout": CONNECT_TIMEOUT_SECONDS},
    )


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a session factory bound to an engine.

    Args:
        engine: The engine sessions will use.

    Returns:
        A configured ``sessionmaker``.
    """
    return sessionmaker(
        bind=engine,
        # Keeps loaded attributes readable after commit, so a caller can return
        # an entity once its session scope has closed.
        expire_on_commit=False,
        autoflush=False,
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the process-wide engine, built from settings on first call.

    Returns:
        The cached engine.
    """
    settings = get_settings()
    return build_engine(settings.database_url.get_secret_value())


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return the process-wide session factory.

    Returns:
        The cached session factory, bound to the cached engine.
    """
    return build_session_factory(get_engine())


@contextmanager
def session_scope(factory: sessionmaker[Session] | None = None) -> Iterator[Session]:
    """Provide a transactional session scope.

    Commits when the block completes, rolls back if it raises, and closes the
    session either way.

    Args:
        factory: Session factory to use. Defaults to the process-wide one.

    Yields:
        The session, for the duration of the block.

    Raises:
        Exception: whatever the block raised, re-raised after rolling back.
    """
    session = (factory or get_session_factory())()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
