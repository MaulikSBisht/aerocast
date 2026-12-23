"""Database liveness checks for the readiness probe."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from aerocast.db.session import session_scope
from aerocast.monitor.logging import get_logger

_logger = get_logger(__name__)


def check_connection(session: Session) -> bool:
    """Confirm the database answers, for the readiness probe.

    Args:
        session: An open session.

    Returns:
        ``True`` if the round trip succeeded.
    """
    return bool(session.execute(text("SELECT 1")).scalar_one() == 1)


def database_is_reachable(factory: sessionmaker[Session] | None = None) -> bool:
    """Open a session and ping, for the readiness probe.

    Args:
        factory: Session factory to use. Defaults to the process-wide one.

    Returns:
        ``True`` if the round trip succeeded. A driver-level failure is
        reported rather than raised, so readiness can answer 503 instead of
        the request erroring.
    """
    try:
        with session_scope(factory) as session:
            return check_connection(session)
    except SQLAlchemyError as exc:
        _logger.warning("database_unreachable", error=str(exc))
        return False
