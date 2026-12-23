"""Drop observations.imputed: observations hold observed values only.

Gap filling copies training's rule, which interpolates toward the next real day,
so a stored fill would go stale whenever a late archive file arrives. The user
decided on 2026-12-20 to fill at window build instead (PLAN.md 4.4), which leaves
nothing for this column to record.

Revision ID: b4e1d27c9a03
Revises: 7f3a9c1e5b20
Create Date: 2026-12-20
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b4e1d27c9a03"
down_revision: str | None = "7f3a9c1e5b20"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Remove the column."""
    op.drop_column("observations", "imputed")


def downgrade() -> None:
    """Restore the column as 0001 created it; every row comes back as not imputed."""
    op.add_column(
        "observations",
        sa.Column("imputed", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )
