"""Prometheus metrics (spec §7) and the ``/metrics`` endpoint (PLAN.md 5.1)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from aerocast.core.clock import today_ist
from aerocast.main import create_app
from aerocast.monitor import metrics

# Every metric the service exposes, with its type and labels. Spec §7, plus
# the drift gauges and the audit's additions (PLAN.md 5.1).
EXPECTED: list[tuple[str, str, tuple[str, ...]]] = [
    ("aerocast_http_requests_total", "counter", ("method", "path", "status")),
    ("aerocast_http_request_duration_seconds", "histogram", ("path",)),
    ("aerocast_inference_duration_seconds", "histogram", ()),
    ("aerocast_cache_events_total", "counter", ("result",)),
    ("aerocast_ingestion_last_success_timestamp", "gauge", ()),
    ("aerocast_forecast_last_success_timestamp", "gauge", ()),
    ("aerocast_model_info", "gauge", ("version", "checksum")),
    ("aerocast_drift_psi", "gauge", ("feature",)),
    ("aerocast_drift_breached", "gauge", ("feature",)),
    ("aerocast_drift_z", "gauge", ("feature",)),
    ("aerocast_unit_unresolved_total", "counter", ("pollutant",)),
    ("aerocast_input_guard_failures_total", "counter", ("reason",)),
    ("aerocast_forecast_lead_days", "gauge", ()),
]


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def restore_data_through() -> Iterator[None]:
    yield
    metrics.set_latest_data_through(None)


def test_metrics_endpoint_content_type_is_prometheus_text(client: TestClient) -> None:
    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "version=" in response.headers["content-type"]


@pytest.mark.parametrize(("name", "kind", "labels"), EXPECTED, ids=[e[0] for e in EXPECTED])
def test_metrics_names_and_labels_match_spec(
    client: TestClient, name: str, kind: str, labels: tuple[str, ...]
) -> None:
    text = client.get("/metrics").text
    # The collector's family name drops a counter's ``_total``; the text keeps it.
    family = name.removesuffix("_total") if kind == "counter" else name

    assert f"# TYPE {name} {kind}" in text
    assert any(m.name == family and m.type == kind for m in REGISTRY.collect())
    assert metrics.label_names(name) == labels


def test_model_info_gauge_is_one_with_version_and_checksum(client: TestClient) -> None:
    body = client.get("/model-info").json()

    client.get("/metrics")

    value = REGISTRY.get_sample_value(
        "aerocast_model_info", {"version": body["version"], "checksum": body["checksum"]}
    )
    assert value == 1.0


def test_model_info_gauge_keeps_one_series_when_reset() -> None:
    metrics.set_model_info("a", "1")
    metrics.set_model_info("b", "2")

    assert (
        REGISTRY.get_sample_value("aerocast_model_info", {"version": "a", "checksum": "1"}) is None
    )
    assert (
        REGISTRY.get_sample_value("aerocast_model_info", {"version": "b", "checksum": "2"}) == 1.0
    )


def test_forecast_lead_days_gauge_counts_from_today_ist(restore_data_through: None) -> None:
    metrics.set_latest_data_through(today_ist() - timedelta(days=5))

    assert REGISTRY.get_sample_value("aerocast_forecast_lead_days") == 2.0


def test_forecast_lead_days_gauge_is_nan_before_any_run(restore_data_through: None) -> None:
    metrics.set_latest_data_through(None)

    value = REGISTRY.get_sample_value("aerocast_forecast_lead_days")
    assert value is not None and math.isnan(value)


def test_metrics_exposes_no_created_series(client: TestClient) -> None:
    metrics.CACHE_EVENTS.labels(result="miss").inc(0)

    assert "_created" not in client.get("/metrics").text


def test_ingest_counts_unresolved_readings_by_pollutant() -> None:
    def count(pollutant: str) -> float:
        labels = {"pollutant": pollutant}
        return REGISTRY.get_sample_value("aerocast_unit_unresolved_total", labels) or 0.0

    before_co, before_no2 = count("co"), count("no2")

    metrics.record_ingest_success({"co": 3, "no2": 1})

    assert count("co") - before_co == 3
    assert count("no2") - before_no2 == 1


def test_record_drift_sets_gauges_and_nan_for_missing_statistics() -> None:
    metrics.record_drift("pm25", psi=0.12, z=1.5, breached=True)
    metrics.record_drift("so2", psi=None, z=None, breached=False)

    def value(name: str, feature: str) -> float | None:
        return REGISTRY.get_sample_value(name, {"feature": feature})

    assert value("aerocast_drift_psi", "pm25") == pytest.approx(0.12)
    assert value("aerocast_drift_z", "pm25") == pytest.approx(1.5)
    assert value("aerocast_drift_breached", "pm25") == 1.0
    assert math.isnan(cast_float(value("aerocast_drift_psi", "so2")))
    assert math.isnan(cast_float(value("aerocast_drift_z", "so2")))
    assert value("aerocast_drift_breached", "so2") == 0.0


def cast_float(value: float | None) -> float:
    assert value is not None
    return value
