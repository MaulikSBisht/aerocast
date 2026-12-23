"""Record why a forecast run failed and what its window imputed.

D11 stores a refused run "with a reason" (PLAN.md R6, D14): ``failure_code`` is
the error code and ``failure_detail`` its detail, which names the offending
station. ``imputed_days`` keeps each station's imputed-day count for the
transparency fields of ``GET /forecast`` (PLAN.md R7).

Revision ID: c8f2a61d0e47
Revises: b4e1d27c9a03
Create Date: 2026-12-23
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "c8f2a61d0e47"
down_revision: str | None = "b4e1d27c9a03"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CONSTRAINT = "ck_forecast_runs_failure"


def upgrade() -> None:
    """Add the outcome columns; a failed run must name its failure, an ok run must not."""
    op.add_column("forecast_runs", sa.Column("failure_code", sa.Text(), nullable=True))
    op.add_column("forecast_runs", sa.Column("failure_detail", JSONB(), nullable=True))
    op.add_column("forecast_runs", sa.Column("imputed_days", JSONB(), nullable=True))
    op.create_check_constraint(
        _CONSTRAINT, "forecast_runs", "(status = 'failed') = (failure_code IS NOT NULL)"
    )


def downgrade() -> None:
    """Drop the constraint and the columns."""
    op.drop_constraint(_CONSTRAINT, "forecast_runs", type_="check")
    op.drop_column("forecast_runs", "imputed_days")
    op.drop_column("forecast_runs", "failure_detail")
    op.drop_column("forecast_runs", "failure_code")
