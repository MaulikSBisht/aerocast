"""SQLAlchemy ORM models, mirroring spec section 4.

The schema is owned by Alembic. Nothing here creates tables at runtime, and
the schema is never hand-edited in a live database.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    REAL,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base carrying the metadata Alembic compares against."""


class Station(Base):
    """One monitoring station, keyed by its index in the model's station axis."""

    __tablename__ = "stations"

    # 0..9, matching the station index the model was trained with, so this is
    # a natural key rather than a surrogate one.
    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True, autoincrement=False)
    openaq_location_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    # The model's slot name. archive_name is what the archive calls the location
    # feeding the slot, which differs for seven of them (decision D8).
    name: Mapped[str] = mapped_column(Text, nullable=False)
    archive_name: Mapped[str] = mapped_column(Text, nullable=False)
    latitude: Mapped[float] = mapped_column(Double, nullable=False)
    longitude: Mapped[float] = mapped_column(Double, nullable=False)


class Observation(Base):
    """One station's measurements for one day.

    Every measurement is nullable: OpenAQ returns partial days, and the feature
    builder decides what an acceptable gap is.
    """

    __tablename__ = "observations"
    __table_args__ = (Index("ix_observations_obs_date", "obs_date"),)

    station_id: Mapped[int] = mapped_column(
        SmallInteger, ForeignKey("stations.id", ondelete="CASCADE"), primary_key=True
    )
    obs_date: Mapped[date] = mapped_column(Date, primary_key=True)

    pm25: Mapped[float | None] = mapped_column(REAL, nullable=True)
    pm10: Mapped[float | None] = mapped_column(REAL, nullable=True)
    no2: Mapped[float | None] = mapped_column(REAL, nullable=True)
    so2: Mapped[float | None] = mapped_column(REAL, nullable=True)
    o3: Mapped[float | None] = mapped_column(REAL, nullable=True)
    co: Mapped[float | None] = mapped_column(REAL, nullable=True)
    aqi: Mapped[float | None] = mapped_column(REAL, nullable=True)

    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ForecastRun(Base):
    """One execution of the daily forecast job.

    The id doubles as the cache key component for ``GET /forecast``: a new run
    writes a new id, which structurally invalidates every cached entry.
    """

    __tablename__ = "forecast_runs"
    __table_args__ = (
        CheckConstraint("status IN ('ok', 'failed')", name="ck_forecast_runs_status"),
        CheckConstraint(
            "(status = 'failed') = (failure_code IS NOT NULL)", name="ck_forecast_runs_failure"
        ),
    )

    STATUS_OK = "ok"
    STATUS_FAILED = "failed"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    window_start: Mapped[date] = mapped_column(Date, nullable=False)
    window_end: Mapped[date] = mapped_column(Date, nullable=False)
    # Null on a failed run, which never reached inference.
    inference_ms: Mapped[float | None] = mapped_column(REAL, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    # Set exactly when status is failed: the error code and its detail, which
    # names the offending station (migration 0004, D11/D14).
    failure_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    failure_detail: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    # Imputed days per station id in the window, for GET /forecast (R7).
    imputed_days: Mapped[dict[str, int] | None] = mapped_column(JSONB, nullable=True)


class Forecast(Base):
    """One predicted AQI value, for one station, on one target date."""

    __tablename__ = "forecasts"
    __table_args__ = (Index("ix_forecasts_target_date", "target_date"),)

    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("forecast_runs.id", ondelete="CASCADE"), primary_key=True
    )
    station_id: Mapped[int] = mapped_column(
        SmallInteger, ForeignKey("stations.id", ondelete="CASCADE"), primary_key=True
    )
    target_date: Mapped[date] = mapped_column(Date, primary_key=True)
    predicted_aqi: Mapped[float] = mapped_column(REAL, nullable=False)
    aqi_band: Mapped[str] = mapped_column(Text, nullable=False)


class DriftRun(Base):
    """One feature's drift result from one nightly comparison.

    Spec section 4 gives every row its own id, so a nightly check writes one
    row per feature and the rows of a single check share ``run_at``.
    """

    __tablename__ = "drift_runs"
    __table_args__ = (Index("ix_drift_runs_run_at", "run_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    feature: Mapped[str] = mapped_column(Text, nullable=False)
    # Null when the feature had no observations in the window (migration 0005).
    psi: Mapped[float | None] = mapped_column(REAL, nullable=True)
    ks_stat: Mapped[float | None] = mapped_column(REAL, nullable=True)
    ks_pvalue: Mapped[float | None] = mapped_column(REAL, nullable=True)
    breached: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # Why the verdict is what it is (D3 with the F7 short window).
    z_30d: Mapped[float | None] = mapped_column(REAL, nullable=True)
    z_7d: Mapped[float | None] = mapped_column(REAL, nullable=True)
    n_observations: Mapped[int | None] = mapped_column(Integer, nullable=True)
    psi_observations: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
