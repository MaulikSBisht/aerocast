"""Every SQL statement in the service.

No other module builds queries. Callers pass a ``Session``; transaction
boundaries belong to the caller, which is normally
``aerocast.db.session.session_scope``.

Inputs are typed records rather than dicts, so a malformed value is rejected
before a statement is built. Names are re-exported here so callers import from
``aerocast.data.repositories`` regardless of which module defines them.
"""

from __future__ import annotations

from aerocast.data.repositories.drift import DriftRecord, insert_drift_results, latest_drift_results
from aerocast.data.repositories.forecasts import (
    ForecastRecord,
    create_forecast_run,
    delete_forecast_run,
    insert_forecasts,
    latest_successful_run,
    list_forecast_history,
    list_forecast_history_with_runs,
    list_forecasts_for_run,
)
from aerocast.data.repositories.health import check_connection, database_is_reachable
from aerocast.data.repositories.observations import (
    MEASUREMENT_FIELDS,
    ObservationRecord,
    latest_ingested_at,
    latest_observation_date,
    list_observations_between,
    observed_aqi_between,
    upsert_observations,
)
from aerocast.data.repositories.stations import (
    StationRecord,
    get_station,
    list_stations,
    upsert_stations,
)

__all__ = [
    "MEASUREMENT_FIELDS",
    "DriftRecord",
    "ForecastRecord",
    "ObservationRecord",
    "StationRecord",
    "check_connection",
    "create_forecast_run",
    "database_is_reachable",
    "delete_forecast_run",
    "get_station",
    "insert_drift_results",
    "insert_forecasts",
    "latest_drift_results",
    "latest_ingested_at",
    "latest_observation_date",
    "latest_successful_run",
    "list_forecast_history",
    "list_forecast_history_with_runs",
    "list_forecasts_for_run",
    "list_observations_between",
    "list_stations",
    "observed_aqi_between",
    "upsert_observations",
    "upsert_stations",
]
