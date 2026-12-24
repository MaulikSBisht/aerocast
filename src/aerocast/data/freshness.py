"""Seed gauges from the database at startup (PLAN.md 5.3, 7.2).

Without this, a restart would reset "hours since the last ingest" to a false
value until the next daily run, and would blank the drift gauges, so a deploy
would break the drift alert's two-run continuity.
"""

from __future__ import annotations

from sqlalchemy.exc import SQLAlchemyError

from aerocast.data.repositories import (
    latest_drift_results,
    latest_ingested_at,
    latest_successful_run,
)
from aerocast.db.session import session_scope
from aerocast.monitor.logging import get_logger
from aerocast.monitor.metrics import record_drift, seed_freshness

_logger = get_logger(__name__)


def seed_freshness_gauges() -> bool:
    """Load the last ingest, last successful run and its window end into the gauges.

    The ingest gauge is seeded from the newest observation write, so an ingest
    that wrote no rows (every file missing) counts until a restart, then the
    gauge falls back to the last ingest that wrote something. ``ingested_at``
    is Postgres ``now()``, the ingest transaction's start, so the reseeded
    value is earlier than the in-process one by the ingest's duration (about
    two minutes for a 33-day backfill).

    Returns:
        ``True`` if the gauges were seeded; ``False`` if the database could not
        be read, which is logged and left to ``/ready`` to report.
    """
    try:
        with session_scope() as session:
            ingested_at = latest_ingested_at(session)
            run = latest_successful_run(session)
            seed_freshness(
                ingested_at=ingested_at,
                forecast_at=run.generated_at if run is not None else None,
                data_through=run.window_end if run is not None else None,
            )
    except SQLAlchemyError as exc:
        _logger.warning("freshness_seed_failed", error=str(exc))
        return False
    return True


def seed_drift_gauges() -> bool:
    """Load the latest stored drift run into the drift gauges.

    Each feature's PSI, 30-day z and verdict are published as the run left
    them (a null statistic as NaN). With no drift run stored, the gauges are
    left as they are.

    Returns:
        ``True`` if the database was read; ``False`` if it could not be, which
        is logged and left to ``/ready`` to report.
    """
    try:
        with session_scope() as session:
            rows = latest_drift_results(session)
            for row in rows:
                record_drift(row.feature, psi=row.psi, z=row.z_30d, breached=row.breached)
    except SQLAlchemyError as exc:
        _logger.warning("drift_seed_failed", error=str(exc))
        return False
    return True
