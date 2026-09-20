"""Initial schema: stations, observations, forecast runs, forecasts and drift runs.

Mirrors spec section 4.

Revision ID: dc191a0a48b1
Revises:
Create Date: 2026-09-21 03:39:13.884551
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "dc191a0a48b1"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply the migration."""
    op.create_table(
        "drift_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "run_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("feature", sa.Text(), nullable=False),
        sa.Column("psi", sa.REAL(), nullable=False),
        sa.Column("ks_stat", sa.REAL(), nullable=False),
        sa.Column("ks_pvalue", sa.REAL(), nullable=False),
        sa.Column("breached", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_drift_runs_run_at", "drift_runs", ["run_at"], unique=False)
    op.create_table(
        "forecast_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column(
            "generated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("window_start", sa.Date(), nullable=False),
        sa.Column("window_end", sa.Date(), nullable=False),
        sa.Column("inference_ms", sa.REAL(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.CheckConstraint("status IN ('ok', 'failed')", name="ck_forecast_runs_status"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "stations",
        sa.Column("id", sa.SmallInteger(), autoincrement=False, nullable=False),
        sa.Column("openaq_location_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("latitude", sa.Double(), nullable=False),
        sa.Column("longitude", sa.Double(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("openaq_location_id"),
    )
    op.create_table(
        "forecasts",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("station_id", sa.SmallInteger(), nullable=False),
        sa.Column("target_date", sa.Date(), nullable=False),
        sa.Column("predicted_aqi", sa.REAL(), nullable=False),
        sa.Column("aqi_band", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["forecast_runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["station_id"], ["stations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id", "station_id", "target_date"),
    )
    op.create_index("ix_forecasts_target_date", "forecasts", ["target_date"], unique=False)
    op.create_table(
        "observations",
        sa.Column("station_id", sa.SmallInteger(), nullable=False),
        sa.Column("obs_date", sa.Date(), nullable=False),
        sa.Column("pm25", sa.REAL(), nullable=True),
        sa.Column("pm10", sa.REAL(), nullable=True),
        sa.Column("no2", sa.REAL(), nullable=True),
        sa.Column("so2", sa.REAL(), nullable=True),
        sa.Column("o3", sa.REAL(), nullable=True),
        sa.Column("co", sa.REAL(), nullable=True),
        sa.Column("aqi", sa.REAL(), nullable=True),
        sa.Column("imputed", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column(
            "ingested_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["station_id"], ["stations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("station_id", "obs_date"),
    )
    op.create_index("ix_observations_obs_date", "observations", ["obs_date"], unique=False)


def downgrade() -> None:
    """Revert the migration."""
    op.drop_index("ix_observations_obs_date", table_name="observations")
    op.drop_table("observations")
    op.drop_index("ix_forecasts_target_date", table_name="forecasts")
    op.drop_table("forecasts")
    op.drop_table("stations")
    op.drop_table("forecast_runs")
    op.drop_index("ix_drift_runs_run_at", table_name="drift_runs")
    op.drop_table("drift_runs")
