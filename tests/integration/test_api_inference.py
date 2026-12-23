"""Phase 3 endpoints: /model-info, /predict and /ready.

Driven through TestClient against the committed dummy bundle. The readiness
dependencies are patched, so no container is needed here; the reachable paths
are covered by the tier 2 readiness test.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aerocast.core.registry import get_registry, load_registry
from aerocast.main import create_app

FIXTURE_BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def healthy(monkeypatch: pytest.MonkeyPatch) -> None:
    from aerocast.api import routes

    monkeypatch.setattr(routes, "model_is_loaded", lambda: True)
    monkeypatch.setattr(routes, "database_is_reachable", lambda: True)
    monkeypatch.setattr(routes, "cache_is_reachable", lambda: True)


def _window(value: float = 20.0) -> list[list[list[float]]]:
    return [[[value] * 7 for _ in range(10)] for _ in range(30)]


# --------------------------------------------------------------------------
# /model-info
# --------------------------------------------------------------------------


def test_model_info_reports_the_served_version_and_checksum(client: TestClient) -> None:
    expected = load_registry(FIXTURE_BUNDLE, version="dummy-1.0.0")

    body = client.get("/model-info").json()

    assert body["version"] == expected.metadata.version
    assert body["checksum"] == expected.metadata.checksum


def test_model_info_reports_the_opset_and_dimensions(client: TestClient) -> None:
    body = client.get("/model-info").json()

    assert body["opset"] == 17
    assert body["window"] == 30
    assert body["horizon"] == 7
    assert body["n_stations"] == 10
    assert body["n_features"] == 7


def test_model_info_reports_the_input_schema(client: TestClient) -> None:
    schema = client.get("/model-info").json()["input_schema"]

    assert schema["input_names"] == ["x", "A0"]
    assert schema["input_shape_x"] == [1, 30, 10, 7]
    assert schema["output_shape"] == [1, 7, 10]


def test_model_info_lists_the_stations_in_model_order(client: TestClient) -> None:
    body = client.get("/model-info").json()

    assert len(body["station_order"]) == 10


def test_model_info_carries_a_request_id(client: TestClient) -> None:
    assert client.get("/model-info").headers["x-request-id"]


# --------------------------------------------------------------------------
# /predict
# --------------------------------------------------------------------------


def test_predict_returns_a_forecast_for_every_station(client: TestClient) -> None:
    body = client.post("/predict", json={"window": _window()}).json()

    assert len(body["stations"]) == 10


def test_predict_returns_a_point_for_every_horizon_day(client: TestClient) -> None:
    body = client.post("/predict", json={"window": _window()}).json()

    points = body["stations"][0]["points"]
    assert [point["horizon_day"] for point in points] == [1, 2, 3, 4, 5, 6, 7]


def test_predict_bands_every_predicted_value(client: TestClient) -> None:
    body = client.post("/predict", json={"window": _window()}).json()

    for station in body["stations"]:
        for point in station["points"]:
            assert point["aqi_band"]
            assert point["predicted_aqi"] >= 0.0


def test_predict_reports_the_model_version_and_timing(client: TestClient) -> None:
    body = client.post("/predict", json={"window": _window()}).json()

    assert body["model_version"] == "dummy-1.0.0"
    assert body["inference_ms"] > 0.0


def test_predict_reports_how_many_values_were_clipped(client: TestClient) -> None:
    body = client.post("/predict", json={"window": _window()}).json()

    assert body["clipped_values"] == 0


def test_predict_rejects_a_window_of_the_wrong_shape(client: TestClient) -> None:
    short = [[[1.0] * 7 for _ in range(10)] for _ in range(5)]

    response = client.post("/predict", json={"window": short})

    assert response.status_code == 422
    assert response.json()["error"]["code"] in {"validation_failed", "validation_error"}


def test_predict_rejects_a_window_with_too_few_features_as_422(client: TestClient) -> None:
    response = client.post("/predict", json={"window": [[[1.0]]]})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_failed"


def test_predict_rejects_a_ragged_window(client: TestClient) -> None:
    ragged = _window()
    ragged[0][0] = [1.0, 2.0]

    response = client.post("/predict", json={"window": ragged})

    assert response.status_code == 422


def test_predict_rejects_a_value_outside_the_plausible_range(client: TestClient) -> None:
    window = _window()
    window[4][2][0] = 99999.0

    response = client.post("/predict", json={"window": window})

    assert response.status_code == 422
    detail = response.json()["error"]["detail"]
    assert detail["day"] == 4
    assert detail["station"] == 2
    assert detail["feature"] == "pm25"


def test_predict_rejects_a_negative_measurement(client: TestClient) -> None:
    window = _window()
    window[0][0][1] = -1.0

    response = client.post("/predict", json={"window": window})

    assert response.status_code == 422
    assert response.json()["error"]["detail"]["feature"] == "pm10"


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_predict_rejects_a_non_finite_value(client: TestClient, token: str) -> None:
    # Strict JSON has no NaN or Infinity, but Python's parser accepts these
    # tokens, so a raw body really can carry one into the service.
    payload: dict[str, object] = {"window": _window()}
    payload["window"][1][1][1] = "__TOKEN__"  # type: ignore[index] -- placeholder swap
    raw = json.dumps(payload).replace('"__TOKEN__"', token)

    response = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})

    assert response.status_code == 422


def test_predict_error_uses_the_standard_envelope(client: TestClient) -> None:
    window = _window()
    window[0][0][0] = 99999.0

    body = client.post("/predict", json={"window": window}).json()

    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "detail"}


def test_predict_rejects_a_missing_body(client: TestClient) -> None:
    assert client.post("/predict", json={}).status_code == 422


# --------------------------------------------------------------------------
# /ready
# --------------------------------------------------------------------------


def test_ready_returns_200_when_every_dependency_answers(client: TestClient, healthy: None) -> None:
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_ready_reports_each_dependency(client: TestClient, healthy: None) -> None:
    checks = client.get("/ready").json()["checks"]

    assert checks == {"model": True, "database": True, "cache": True}


@pytest.mark.parametrize(
    "failing", ["model_is_loaded", "database_is_reachable", "cache_is_reachable"]
)
def test_ready_returns_503_when_a_dependency_is_down(
    client: TestClient, healthy: None, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    from aerocast.api import routes

    monkeypatch.setattr(routes, failing, lambda: False)

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_ready_names_the_failing_dependency(
    client: TestClient, healthy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aerocast.api import routes

    monkeypatch.setattr(routes, "database_is_reachable", lambda: False)

    checks = client.get("/ready").json()["checks"]

    assert checks["database"] is False
    assert checks["model"] is True


def test_ready_carries_a_request_id_even_when_not_ready(
    client: TestClient, healthy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aerocast.api import routes

    monkeypatch.setattr(routes, "cache_is_reachable", lambda: False)

    assert client.get("/ready").headers["x-request-id"]


def test_health_still_ignores_dependencies(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Liveness must stay up when a dependency is down, or the platform
    # restarts a process that is working fine.
    from aerocast.api import routes

    monkeypatch.setattr(routes, "database_is_reachable", lambda: False)

    assert client.get("/health").status_code == 200


@pytest.fixture(autouse=True)
def _reset_registry_cache() -> Iterator[None]:
    get_registry.cache_clear()
    yield
    get_registry.cache_clear()
