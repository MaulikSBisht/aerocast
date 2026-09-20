"""Application-level tests: middleware, error handlers and the health endpoint.

These exercise the wired FastAPI app through TestClient. Phase 1 has no
database or cache, so nothing here needs a container.
"""

from __future__ import annotations

import io
import json
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from aerocast.api.errors import NotFoundError, ValidationFailedError
from aerocast.api.middleware import RequestContextMiddleware, register_exception_handlers
from aerocast.main import create_app
from aerocast.monitor.logging import clear_log_context, configure_logging


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


class _Payload(BaseModel):
    value: int


@pytest.fixture
def failing_app() -> FastAPI:
    """An app wired with the production middleware and handlers, plus routes that fail."""
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    @app.get("/boom")
    async def boom() -> dict[str, str]:
        raise RuntimeError("secret internal detail")

    @app.get("/missing")
    async def missing() -> dict[str, str]:
        raise NotFoundError("no such forecast", detail={"run_id": "abc"})

    @app.get("/rejected")
    async def rejected() -> dict[str, str]:
        raise ValidationFailedError("window is short", detail={"index": 3})

    @app.post("/echo")
    async def echo(payload: _Payload) -> dict[str, int]:
        return {"value": payload.value}

    return app


def test_health_returns_200_with_ok_status(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_reports_service_name_and_version(client: TestClient) -> None:
    body = client.get("/health").json()

    assert body["service"] == "aerocast"
    assert body["version"]


def test_health_response_carries_a_generated_request_id(client: TestClient) -> None:
    response = client.get("/health")

    uuid.UUID(response.headers["x-request-id"])


def test_health_echoes_a_client_supplied_request_id(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "caller-supplied-id"})

    assert response.headers["x-request-id"] == "caller-supplied-id"


def test_distinct_requests_receive_distinct_request_ids(client: TestClient) -> None:
    first = client.get("/health").headers["x-request-id"]
    second = client.get("/health").headers["x-request-id"]

    assert first != second


def test_unknown_path_returns_the_error_envelope(client: TestClient) -> None:
    response = client.get("/no-such-route")

    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "not_found", "message": "Not Found", "detail": None}
    }


def test_aerocast_error_is_rendered_as_the_error_envelope(failing_app: FastAPI) -> None:
    with TestClient(failing_app) as client:
        response = client.get("/missing")

    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "not_found", "message": "no such forecast", "detail": {"run_id": "abc"}}
    }


def test_validation_failed_error_returns_422_naming_the_offending_index(
    failing_app: FastAPI,
) -> None:
    with TestClient(failing_app) as client:
        response = client.get("/rejected")

    assert response.status_code == 422
    assert response.json()["error"]["detail"] == {"index": 3}


def test_request_validation_error_returns_422_envelope(failing_app: FastAPI) -> None:
    with TestClient(failing_app) as client:
        response = client.post("/echo", json={"value": "not-an-int"})

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["detail"]["errors"]


def test_unhandled_exception_returns_500_envelope(failing_app: FastAPI) -> None:
    with TestClient(failing_app, raise_server_exceptions=False) as client:
        response = client.get("/boom")

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "internal_error",
            "message": "Internal server error.",
            "detail": None,
        }
    }


def test_unhandled_exception_does_not_leak_internal_detail(failing_app: FastAPI) -> None:
    with TestClient(failing_app, raise_server_exceptions=False) as client:
        response = client.get("/boom")

    assert "secret internal detail" not in response.text


def test_unhandled_exception_response_still_carries_a_request_id(
    failing_app: FastAPI,
) -> None:
    with TestClient(failing_app, raise_server_exceptions=False) as client:
        response = client.get("/boom", headers={"X-Request-ID": "trace-me"})

    assert response.headers["x-request-id"] == "trace-me"


def test_error_response_carries_a_request_id(failing_app: FastAPI) -> None:
    with TestClient(failing_app) as client:
        response = client.get("/missing", headers={"X-Request-ID": "trace-me"})

    assert response.headers["x-request-id"] == "trace-me"


def test_access_log_line_carries_request_id_path_status_and_duration() -> None:
    app = create_app()
    # Configured after the factory, which points logging at stdout on startup.
    stream = io.StringIO()
    configure_logging(level="INFO", stream=stream)
    clear_log_context()

    with TestClient(app) as client:
        client.get("/health", headers={"X-Request-ID": "log-me"})

    records: list[dict[str, Any]] = [
        json.loads(line) for line in stream.getvalue().splitlines() if line.strip()
    ]
    access = [record for record in records if record.get("event") == "http_request"]
    assert len(access) == 1
    assert access[0]["request_id"] == "log-me"
    assert access[0]["path"] == "/health"
    assert access[0]["method"] == "GET"
    assert access[0]["status"] == 200
    assert isinstance(access[0]["duration_ms"], float)


def test_openapi_schema_is_served(client: TestClient) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "aerocast"
