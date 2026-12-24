"""Prometheus metrics: every series the service exposes (spec §7).

All metrics live on the default registry, so the process collectors come with
them on Linux. Values are process-local: production runs one uvicorn process
(Fly.io), so ``prometheus_client``'s multiprocess mode is not needed.

The drift gauges are defined here and set in Phase 6. A labelled metric with no
samples yet still appears in the exposition, as its ``# HELP`` and ``# TYPE``
lines.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from datetime import date, datetime, timedelta

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
    generate_latest,
)

from aerocast.core.clock import today_ist

# No ``*_created`` series: no panel uses them, and each one counts against the
# Grafana Cloud free tier's active-series limit.
disable_created_metrics()  # type: ignore[no-untyped-call]  # prometheus_client leaves it unannotated

# Days a forecast run covers past its window end (the model's horizon).
FORECAST_HORIZON_DAYS = 7

# The real model runs in about 5 ms, so the buckets start at 1 ms.
INFERENCE_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)

# Label names per metric, in the order the series are labelled.
LABELS: dict[str, tuple[str, ...]] = {
    "aerocast_http_requests_total": ("method", "path", "status"),
    "aerocast_http_request_duration_seconds": ("path",),
    "aerocast_inference_duration_seconds": (),
    "aerocast_cache_events_total": ("result",),
    "aerocast_ingestion_last_success_timestamp": (),
    "aerocast_forecast_last_success_timestamp": (),
    "aerocast_model_info": ("version", "checksum"),
    "aerocast_drift_psi": ("feature",),
    "aerocast_drift_breached": ("feature",),
    "aerocast_drift_z": ("feature",),
    "aerocast_unit_unresolved_total": ("pollutant",),
    "aerocast_input_guard_failures_total": ("reason",),
    "aerocast_forecast_lead_days": (),
}

HTTP_REQUESTS = Counter(
    "aerocast_http_requests_total",
    "HTTP requests by method, route template and status.",
    LABELS["aerocast_http_requests_total"],
)
HTTP_DURATION = Histogram(
    "aerocast_http_request_duration_seconds",
    "HTTP request latency by route template.",
    LABELS["aerocast_http_request_duration_seconds"],
)
INFERENCE_DURATION = Histogram(
    "aerocast_inference_duration_seconds",
    "Time spent in one ONNX session run.",
    buckets=INFERENCE_BUCKETS,
)
CACHE_EVENTS = Counter(
    "aerocast_cache_events_total",
    "Forecast cache lookups by result (hit or miss).",
    LABELS["aerocast_cache_events_total"],
)
INGESTION_LAST_SUCCESS = Gauge(
    "aerocast_ingestion_last_success_timestamp",
    "Unix time of the last successful ingest.",
)
FORECAST_LAST_SUCCESS = Gauge(
    "aerocast_forecast_last_success_timestamp",
    "Unix time of the last successful forecast run.",
)
MODEL_INFO = Gauge(
    "aerocast_model_info",
    "The served model; always 1, labelled with its version and checksum.",
    LABELS["aerocast_model_info"],
)
DRIFT_PSI = Gauge(
    "aerocast_drift_psi",
    "Population stability index of a feature against the training baseline.",
    LABELS["aerocast_drift_psi"],
)
DRIFT_BREACHED = Gauge(
    "aerocast_drift_breached",
    "1 if a feature breached a drift threshold on the last drift run, else 0.",
    LABELS["aerocast_drift_breached"],
)
DRIFT_Z = Gauge(
    "aerocast_drift_z",
    "Z-score of a feature's recent mean against the training baseline.",
    LABELS["aerocast_drift_z"],
)
UNIT_UNRESOLVED = Counter(
    "aerocast_unit_unresolved_total",
    "Archive readings dropped because no unit rule fits them, by pollutant.",
    LABELS["aerocast_unit_unresolved_total"],
)
INPUT_GUARD_FAILURES = Counter(
    "aerocast_input_guard_failures_total",
    "Forecast runs refused before inference, by failure code.",
    LABELS["aerocast_input_guard_failures_total"],
)
FORECAST_LEAD_DAYS = Gauge(
    "aerocast_forecast_lead_days",
    "Furthest target date of the latest successful run, in days after today (IST).",
)

_latest_data_through: date | None = None


def label_names(name: str) -> tuple[str, ...]:
    """Return the label names a metric was defined with.

    Args:
        name: The metric's full name, including any ``_total`` suffix.

    Returns:
        Its label names, in order.

    Raises:
        KeyError: no such metric.
    """
    return LABELS[name]


def record_http_request(*, method: str, path: str, status: int, seconds: float) -> None:
    """Count one HTTP request and observe its latency.

    Args:
        method: HTTP method.
        path: Route template, or ``unmatched``; never the raw path.
        status: Response status code.
        seconds: Time from request start to the end of the response.
    """
    HTTP_REQUESTS.labels(method=method, path=path, status=str(status)).inc()
    HTTP_DURATION.labels(path=path).observe(seconds)


def set_model_info(version: str, checksum: str) -> None:
    """Point ``aerocast_model_info`` at the served model, keeping one series.

    Args:
        version: Model version.
        checksum: Model checksum, as ``/model-info`` reports it.
    """
    MODEL_INFO.clear()
    MODEL_INFO.labels(version=version, checksum=checksum).set(1)


def set_latest_data_through(day: date | None) -> None:
    """Record the window end of the latest successful run, for the lead-days gauge.

    Args:
        day: The run's last day of observed data, or ``None`` before any run.
    """
    global _latest_data_through
    _latest_data_through = day


def record_ingest_success(unresolved: Mapping[str, int]) -> None:
    """Mark an ingest as succeeded now and count the readings it dropped.

    Args:
        unresolved: Readings no unit rule fits, by pollutant.
    """
    INGESTION_LAST_SUCCESS.set(time.time())
    for pollutant, count in unresolved.items():
        UNIT_UNRESOLVED.labels(pollutant=pollutant).inc(count)


def record_forecast_success(data_through: date) -> None:
    """Mark a forecast run as succeeded now.

    Args:
        data_through: The run's window end, for the lead-days gauge.
    """
    FORECAST_LAST_SUCCESS.set(time.time())
    set_latest_data_through(data_through)


def record_forecast_refused(reason: str) -> None:
    """Count a forecast run refused before inference.

    Args:
        reason: The failed run's code, e.g. ``insufficient_data``.
    """
    INPUT_GUARD_FAILURES.labels(reason=reason).inc()


def record_drift(feature: str, *, psi: float | None, z: float | None, breached: bool) -> None:
    """Publish one feature's latest drift result.

    A statistic that could not be computed (no observations) is NaN, so the
    gauge shows a gap rather than a stale value. PSI is published even when it
    did not count towards the verdict; alerts read ``aerocast_drift_breached``.

    Args:
        feature: The feature name.
        psi: Its PSI over the PSI window, if computed.
        z: Its 30-day z-score, if computed.
        breached: Whether it breached on this run.
    """
    DRIFT_PSI.labels(feature=feature).set(math.nan if psi is None else psi)
    DRIFT_Z.labels(feature=feature).set(math.nan if z is None else z)
    DRIFT_BREACHED.labels(feature=feature).set(1 if breached else 0)


def seed_freshness(
    *, ingested_at: datetime | None, forecast_at: datetime | None, data_through: date | None
) -> None:
    """Load the freshness gauges from stored state, so a restart keeps them true.

    Args:
        ingested_at: When an observation row was last written, if ever.
        forecast_at: When the latest successful run was generated, if ever.
        data_through: That run's window end, if any.
    """
    if ingested_at is not None:
        INGESTION_LAST_SUCCESS.set(ingested_at.timestamp())
    if forecast_at is not None:
        FORECAST_LAST_SUCCESS.set(forecast_at.timestamp())
    set_latest_data_through(data_through)


def forecast_lead_days(today: date | None = None) -> float:
    """Return the furthest lead day of the latest successful run.

    Evaluated on every scrape, so the value falls as days pass without a new
    run: it is the stale-forecast signal.

    Args:
        today: Today in IST; defaults to now.

    Returns:
        ``(data_through + 7) - today`` in days, or NaN before any run.
    """
    if _latest_data_through is None:
        return math.nan
    last_target = _latest_data_through + timedelta(days=FORECAST_HORIZON_DAYS)
    return float((last_target - (today or today_ist())).days)


FORECAST_LEAD_DAYS.set_function(forecast_lead_days)


def render() -> tuple[bytes, str]:
    """Render every metric in the Prometheus text format.

    Returns:
        The exposition body and its content type.
    """
    return generate_latest(), CONTENT_TYPE_LATEST
