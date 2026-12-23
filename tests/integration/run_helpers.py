"""Seed stored forecast runs directly, for tests that read them back."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from aerocast.data.repositories import ForecastRecord, create_forecast_run, insert_forecasts
from aerocast.db.models import ForecastRun

WINDOW_END = date(2026, 12, 18)


def seed_ok_run(
    engine: Engine,
    *,
    generated_at: datetime | None = None,
    value: float = 150.0,
    window_end: date = WINDOW_END,
) -> uuid.UUID:
    """Store a successful run with 70 predictions and return its id."""
    with Session(engine) as session:
        run = create_forecast_run(
            session,
            model_version="1.0.0",
            window_start=window_end - timedelta(days=29),
            window_end=window_end,
            status=ForecastRun.STATUS_OK,
            inference_ms=4.0,
            generated_at=generated_at or datetime.now(UTC),
            imputed_days=dict.fromkeys(range(10), 0),
        )
        insert_forecasts(
            session,
            run.id,
            [
                ForecastRecord(
                    station_id=station,
                    target_date=window_end + timedelta(days=horizon),
                    predicted_aqi=value + station,
                    aqi_band="Poor",
                )
                for station in range(10)
                for horizon in range(1, 8)
            ],
        )
        session.commit()
        return run.id
