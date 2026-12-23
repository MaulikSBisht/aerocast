"""Phase 5 acceptance tests: cache and metrics (PLAN.md Phase 5).

Each test arrives with the subphase that makes it pass.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from aerocast.main import create_app

SPEC_SECTION7 = (
    "aerocast_http_requests_total",
    "aerocast_http_request_duration_seconds",
    "aerocast_inference_duration_seconds",
    "aerocast_cache_events_total",
    "aerocast_ingestion_last_success_timestamp",
    "aerocast_forecast_last_success_timestamp",
    "aerocast_model_info",
    "aerocast_drift_psi",
)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


def test_phase5_metrics_exposes_every_spec_section7_name(client: TestClient) -> None:
    text = client.get("/metrics").text

    missing = [name for name in SPEC_SECTION7 if f"# HELP {name} " not in text]
    assert missing == []
