"""Drift result reads and writes."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from aerocast.db.models import DriftRun

# The smallest normal float32. drift_runs columns are REAL, and Postgres rejects
# a value that would round to zero there instead of storing 0.
_REAL_TINY = 1.1754944e-38


class DriftRecord(BaseModel):
    """One feature's drift statistics from a single comparison."""

    model_config = ConfigDict(frozen=True)

    feature: str = Field(min_length=1)
    psi: float | None = Field(
        default=None,
        ge=0.0,
        description="Population stability index, a sum of non-negative terms.",
    )
    ks_stat: float | None = Field(default=None, ge=0.0, le=1.0)
    ks_pvalue: float | None = Field(default=None, ge=0.0, le=1.0)
    breached: bool
    z_30d: float | None = Field(default=None, ge=0.0)
    z_7d: float | None = Field(default=None, ge=0.0)
    n_observations: int | None = Field(default=None, ge=0)
    psi_observations: int | None = Field(default=None, ge=0)
    reason: str = Field(min_length=1, description="Why the verdict is what it is.")

    @field_validator("psi", "ks_stat", "ks_pvalue", "z_30d", "z_7d")
    @classmethod
    def _flush_below_real(cls, value: float | None) -> float | None:
        """Store a statistic too small for REAL (a KS p-value of 1e-248) as 0."""
        if value is not None and abs(value) < _REAL_TINY:
            return 0.0
        return value


def insert_drift_results(
    session: Session,
    *,
    model_version: str,
    records: Sequence[DriftRecord],
    run_at: datetime | None = None,
) -> int:
    """Persist one nightly drift check, one row per feature.

    Args:
        session: An open session.
        model_version: Version of the model the baseline belongs to.
        records: Per-feature results. An empty sequence is a no-op.
        run_at: Timestamp shared by every row of this check. Left unset, the
            database supplies ``now()``.

    Returns:
        The number of rows written.
    """
    if not records:
        return 0

    # Every row of one check shares a timestamp, which is how a check is
    # grouped back together on read. func.now() is the transaction clock, so
    # all rows of this insert agree.
    stamp = run_at if run_at is not None else func.now()
    session.execute(
        insert(DriftRun).values(
            [
                {
                    "id": uuid.uuid4(),
                    "run_at": stamp,
                    "model_version": model_version,
                    **record.model_dump(),
                }
                for record in records
            ]
        )
    )
    return len(records)


def latest_drift_results(session: Session) -> list[DriftRun]:
    """Return every feature's result from the most recent drift check.

    Args:
        session: An open session.

    Returns:
        The rows sharing the newest ``run_at``, ordered by feature. Empty when
        drift has never run.
    """
    newest = session.execute(select(func.max(DriftRun.run_at))).scalar_one_or_none()
    if newest is None:
        return []

    statement = select(DriftRun).where(DriftRun.run_at == newest).order_by(DriftRun.feature)
    return list(session.scalars(statement).all())
