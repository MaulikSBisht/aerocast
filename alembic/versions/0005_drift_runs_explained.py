"""Let every drift row explain its verdict.

D3 decides a breach on the 30- and 7-day z-scores and on PSI only once its
window has enough volume (PLAN.md 6.3). The original table stored PSI and KS
alone, so a stored row could not say why it breached. ``z_30d``, ``z_7d``,
``n_observations``, ``psi_observations`` and ``reason`` record that. A feature
with no observations still gets a row, so the statistics become nullable.

Revision ID: 5d9e3b7a1c42
Revises: c8f2a61d0e47
Create Date: 2026-12-24
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "5d9e3b7a1c42"
down_revision: str | None = "c8f2a61d0e47"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_STATISTICS = ("psi", "ks_stat", "ks_pvalue")
_EXPLANATION: tuple[tuple[str, sa.types.TypeEngine[object]], ...] = (
    ("z_30d", sa.REAL()),
    ("z_7d", sa.REAL()),
    ("n_observations", sa.Integer()),
    ("psi_observations", sa.Integer()),
    ("reason", sa.Text()),
)


def upgrade() -> None:
    """Add the explanation columns and allow null statistics."""
    for name, column_type in _EXPLANATION:
        op.add_column("drift_runs", sa.Column(name, column_type, nullable=True))
    for name in _STATISTICS:
        op.alter_column("drift_runs", name, existing_type=sa.REAL(), nullable=True)


def downgrade() -> None:
    """Drop the explanation columns and make the statistics required again.

    Raises:
        RuntimeError: a row has null statistics, which the old schema cannot
            hold; deleting drift history is left to the operator.
    """
    connection = op.get_bind()
    nulls = connection.execute(
        sa.text(
            "SELECT count(*) FROM drift_runs "
            "WHERE psi IS NULL OR ks_stat IS NULL OR ks_pvalue IS NULL"
        )
    ).scalar_one()
    if nulls:
        raise RuntimeError(
            f"{nulls} drift_runs rows have null drift statistics; delete them before "
            "downgrading past 0005"
        )
    for name in _STATISTICS:
        op.alter_column("drift_runs", name, existing_type=sa.REAL(), nullable=False)
    for name, _ in reversed(_EXPLANATION):
        op.drop_column("drift_runs", name)
