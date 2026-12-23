"""Read stored forecasts for the public API (PLAN.md 4.7, R7).

Each item names the station that really feeds its slot (D8), how many of its
input days were filled, and where its CO input came from, so a caller can judge
a forecast without reading the code. Owns its session, so ``api/`` never
touches SQLAlchemy. The latest forecast is read through the Redis cache, keyed
by run id (PLAN.md 5.4); history is not cached.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

from pydantic import TypeAdapter
from sqlalchemy.orm import Session

from aerocast.api.errors import NotFoundError, ValidationFailedError
from aerocast.core.clock import today_ist
from aerocast.core.window import CoSource, co_source_for
from aerocast.data.cache import forecast_cache_key, read_through
from aerocast.data.repositories import (
    latest_successful_run,
    list_forecast_history_with_runs,
    list_forecasts_for_run,
    list_stations,
    observed_aqi_between,
)
from aerocast.db.models import ForecastRun, Station
from aerocast.db.session import session_scope

AQI_METHOD = "cpcb_style_daily_mean"


@dataclass(frozen=True)
class StationSource:
    """A model slot and the archive station whose data feeds it."""

    id: int
    slot: str
    source_name: str
    source_location_id: int
    latitude: float
    longitude: float


@dataclass(frozen=True)
class ForecastItem:
    """One station's prediction for one target date in the latest run."""

    station: StationSource
    co_source: CoSource
    imputed_inputs: int | None
    target_date: date
    predicted_aqi: float
    aqi_band: str


@dataclass(frozen=True)
class LatestForecast:
    """The latest successful run and its (filtered) predictions."""

    run_id: uuid.UUID
    generated_at: datetime
    model_version: str
    window_start: date
    data_through: date
    items: tuple[ForecastItem, ...]


# Serializes the cached read; validates it back on a hit.
_LATEST = TypeAdapter(LatestForecast)


@dataclass(frozen=True)
class HistoryItem:
    """One run's prediction for one station and target date, beside what was observed."""

    run_id: uuid.UUID
    generated_at: datetime
    model_version: str
    data_through: date
    station: StationSource
    target_date: date
    lead_days_at_generation: int
    predicted_aqi: float
    aqi_band: str
    observed_aqi: float | None


def read_latest_forecast(
    *, station_id: int | None = None, target_date: date | None = None
) -> LatestForecast:
    """Return the newest successful run's predictions.

    Args:
        station_id: Only this station, when given.
        target_date: Only this target date, when given.

    Returns:
        The run and its predictions, ordered by station then target date.

    Raises:
        ValidationFailedError: ``station_id`` is not a known station.
        NotFoundError: no run has succeeded yet.
    """
    with session_scope() as session:
        sources = _sources(list_stations(session), station_id)
        run = latest_successful_run(session)
        if run is None:
            raise NotFoundError("no successful forecast run yet")
        key = forecast_cache_key(run.id, station_id=station_id, target_date=target_date)

        def load() -> str:
            latest = _build_latest(session, run, sources, station_id, target_date)
            return _LATEST.dump_json(latest).decode("utf-8")

        # Hit or miss, the value takes the same JSON round trip, so both
        # paths return identical objects.
        return _LATEST.validate_json(read_through(key, load))


def read_forecast_history(
    start: date, end: date, *, station_id: int | None = None
) -> list[HistoryItem]:
    """Return every run's predictions for a range of target dates, with observed AQI.

    The observed AQI is the stored one, built from observed daily means only,
    or ``None`` when that day has no observation or no AQI (D13).

    Args:
        start: First target date.
        end: Last target date.
        station_id: Only this station, when given.

    Returns:
        One item per run, station and target date; ordered by target date,
        station, then generation time.

    Raises:
        ValidationFailedError: ``station_id`` is not a known station.
    """
    with session_scope() as session:
        sources = _sources(list_stations(session), station_id)
        pairs = list_forecast_history_with_runs(session, start, end, station_id=station_id)
        observed = observed_aqi_between(session, start, end, station_id=station_id)
        return [
            HistoryItem(
                run_id=run.id,
                generated_at=run.generated_at,
                model_version=run.model_version,
                data_through=run.window_end,
                station=sources[forecast.station_id],
                target_date=forecast.target_date,
                lead_days_at_generation=(forecast.target_date - today_ist(run.generated_at)).days,
                predicted_aqi=forecast.predicted_aqi,
                aqi_band=forecast.aqi_band,
                observed_aqi=observed.get((forecast.station_id, forecast.target_date)),
            )
            for forecast, run in pairs
        ]


def _build_latest(
    session: Session,
    run: ForecastRun,
    sources: dict[int, StationSource],
    station_id: int | None,
    target_date: date | None,
) -> LatestForecast:
    """Read one run's predictions from the database, filtered."""
    rows = list_forecasts_for_run(session, run.id, station_id=station_id)
    imputed = run.imputed_days or {}
    items = tuple(
        ForecastItem(
            station=sources[row.station_id],
            co_source=co_source_for(sources[row.station_id].slot),
            imputed_inputs=imputed.get(str(row.station_id)),
            target_date=row.target_date,
            predicted_aqi=row.predicted_aqi,
            aqi_band=row.aqi_band,
        )
        for row in rows
        if target_date is None or row.target_date == target_date
    )
    return LatestForecast(
        run_id=run.id,
        generated_at=run.generated_at,
        model_version=run.model_version,
        window_start=run.window_start,
        data_through=run.window_end,
        items=items,
    )


def _sources(stations: Sequence[Station], station_id: int | None) -> dict[int, StationSource]:
    """Describe every station; reject a filter naming none of them."""
    sources = {
        station.id: StationSource(
            id=station.id,
            slot=station.name,
            source_name=station.archive_name,
            source_location_id=station.openaq_location_id,
            latitude=station.latitude,
            longitude=station.longitude,
        )
        for station in stations
    }
    if station_id is not None and station_id not in sources:
        raise ValidationFailedError(
            f"unknown station {station_id}",
            detail={"station": station_id, "known_stations": sorted(sources)},
        )
    return sources
