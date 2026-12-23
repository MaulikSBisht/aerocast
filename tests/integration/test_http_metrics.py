"""HTTP request metrics recorded by the middleware (PLAN.md 5.2).

The default registry is shared across the test session, so every assertion is
on the change a request makes, never on an absolute value.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from aerocast.main import create_app

TEMPLATE = "/test-items/{item_id}"


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app()

    def read_item(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    def explode() -> None:
        raise RuntimeError("boom")

    app.add_api_route(TEMPLATE, read_item, methods=["GET"])
    app.add_api_route("/test-explode", explode, methods=["GET"])
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def _requests(method: str, path: str, status: int) -> float:
    value = REGISTRY.get_sample_value(
        "aerocast_http_requests_total",
        {"method": method, "path": path, "status": str(status)},
    )
    return value or 0.0


def _duration_count(path: str) -> float:
    value = REGISTRY.get_sample_value(
        "aerocast_http_request_duration_seconds_count", {"path": path}
    )
    return value or 0.0


def test_http_metrics_use_route_template_not_raw_path(client: TestClient) -> None:
    before = _requests("GET", TEMPLATE, 200)

    client.get("/test-items/41")
    client.get("/test-items/42")

    assert _requests("GET", TEMPLATE, 200) - before == 2
    assert _requests("GET", "/test-items/41", 200) == 0


def test_http_metrics_unmatched_path_labelled_unmatched(client: TestClient) -> None:
    before = _requests("GET", "unmatched", 404)

    client.get("/no-such-route/123")

    assert _requests("GET", "unmatched", 404) - before == 1
    assert _requests("GET", "/no-such-route/123", 404) == 0


def test_http_metrics_count_error_statuses(client: TestClient) -> None:
    before_422 = _requests("POST", "/predict", 422)
    before_bad_param = _requests("GET", TEMPLATE, 422)

    client.post("/predict", json={"window": [[[1.0]]]})
    client.get("/test-items/not-a-number")

    assert _requests("POST", "/predict", 422) - before_422 == 1
    assert _requests("GET", TEMPLATE, 422) - before_bad_param == 1


def test_http_duration_histogram_observed(client: TestClient) -> None:
    before = _duration_count("/health")

    client.get("/health")

    assert _duration_count("/health") - before == 1


def test_http_metrics_count_unhandled_error_as_500(client: TestClient) -> None:
    before = _requests("GET", "/test-explode", 500)

    response = client.get("/test-explode")

    assert response.status_code == 500
    assert _requests("GET", "/test-explode", 500) - before == 1
