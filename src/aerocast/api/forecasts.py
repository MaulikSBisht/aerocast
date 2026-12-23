"""Public forecast reads: ``GET /forecast`` and ``GET /forecast/history`` (spec §5).

Like ``routes``, this module calls ``core`` and ``data`` only. Routes are plain
``def``, since each reads the database.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from aerocast.api.dependencies import today_ist_dependency
from aerocast.api.errors import ValidationFailedError
from aerocast.api.schemas import (
    ForecastHistoryResponse,
    ForecastItemResponse,
    ForecastResponse,
    HistoryItemResponse,
    StationSourceResponse,
)
from aerocast.data.forecast_reads import (
    AQI_METHOD,
    StationSource,
    read_forecast_history,
    read_latest_forecast,
)

# Widest target-date range one history request may cover (spec §5).
HISTORY_MAX_DAYS = 92

router = APIRouter(tags=["public"])


@router.get("/forecast", response_model=ForecastResponse, summary="Latest forecast")
def forecast(
    today: Annotated[date, Depends(today_ist_dependency)],
    station: Annotated[int | None, Query(ge=0, description="Station id (slot index).")] = None,
    target: Annotated[date | None, Query(alias="date", description="One target date.")] = None,
) -> ForecastResponse:
    """Return the latest successful run, optionally for one station or date.

    Raises:
        NotFoundError: no run has succeeded yet (404).
        ValidationFailedError: the station is unknown (422).
    """
    latest = read_latest_forecast(station_id=station, target_date=target)
    return ForecastResponse(
        run_id=str(latest.run_id),
        generated_at=latest.generated_at,
        model_version=latest.model_version,
        window_start=latest.window_start,
        data_through=latest.data_through,
        aqi_method=AQI_METHOD,
        items=[
            ForecastItemResponse(
                station=_station(item.station),
                target_date=item.target_date,
                lead_days=(item.target_date - today).days,
                predicted_aqi=item.predicted_aqi,
                aqi_band=item.aqi_band,
                imputed_inputs=item.imputed_inputs,
                co_source=item.co_source,
            )
            for item in latest.items
        ],
    )


@router.get("/forecast/history", response_model=ForecastHistoryResponse, summary="Past forecasts")
def forecast_history(
    start: Annotated[date, Query(description="First target date.")],
    end: Annotated[date, Query(description="Last target date.")],
    station: Annotated[int | None, Query(ge=0, description="Station id (slot index).")] = None,
) -> ForecastHistoryResponse:
    """Return every run's predictions for a target date range, beside observed AQI.

    Raises:
        ValidationFailedError: the range is reversed, wider than
            ``HISTORY_MAX_DAYS``, or the station is unknown (422).
    """
    span = (end - start).days + 1
    if span < 1:
        raise ValidationFailedError(
            "start must not be after end",
            detail={"start": start.isoformat(), "end": end.isoformat()},
        )
    if span > HISTORY_MAX_DAYS:
        raise ValidationFailedError(
            "date range is too wide", detail={"days": span, "max_days": HISTORY_MAX_DAYS}
        )
    items = read_forecast_history(start, end, station_id=station)
    return ForecastHistoryResponse(
        start_date=start,
        end_date=end,
        aqi_method=AQI_METHOD,
        items=[
            HistoryItemResponse(
                run_id=str(item.run_id),
                generated_at=item.generated_at,
                model_version=item.model_version,
                data_through=item.data_through,
                station=_station(item.station),
                target_date=item.target_date,
                lead_days_at_generation=item.lead_days_at_generation,
                predicted_aqi=item.predicted_aqi,
                aqi_band=item.aqi_band,
                observed_aqi=item.observed_aqi,
            )
            for item in items
        ],
    )


def _station(source: StationSource) -> StationSourceResponse:
    return StationSourceResponse(
        id=source.id,
        slot=source.slot,
        source_name=source.source_name,
        source_location_id=source.source_location_id,
        latitude=source.latitude,
        longitude=source.longitude,
    )
