"""Tier 1 unit tests for the aerocast error envelope and exception hierarchy."""

from __future__ import annotations

from http import HTTPStatus

import pytest

from aerocast.api.errors import (
    AerocastError,
    ErrorEnvelope,
    InputOutOfRangeError,
    NotFoundError,
    ServiceUnavailableError,
    UnauthorizedError,
    UpstreamError,
    ValidationFailedError,
    envelope_for,
)


def test_error_envelope_serializes_to_spec_shape() -> None:
    envelope = ErrorEnvelope.from_parts(code="not_found", message="nope", detail={"id": 7})

    assert envelope.model_dump() == {
        "error": {"code": "not_found", "message": "nope", "detail": {"id": 7}}
    }


def test_error_envelope_detail_defaults_to_none() -> None:
    envelope = ErrorEnvelope.from_parts(code="internal_error", message="boom")

    assert envelope.model_dump() == {
        "error": {"code": "internal_error", "message": "boom", "detail": None}
    }


def test_aerocast_error_carries_message_code_and_status() -> None:
    error = AerocastError("something broke")

    assert error.message == "something broke"
    assert error.code == "internal_error"
    assert error.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert error.detail is None
    assert str(error) == "something broke"


def test_aerocast_error_accepts_structured_detail() -> None:
    error = AerocastError("bad", detail={"field": "pm25"})

    assert error.detail == {"field": "pm25"}


@pytest.mark.parametrize(
    ("exc_type", "expected_code", "expected_status"),
    [
        (NotFoundError, "not_found", HTTPStatus.NOT_FOUND),
        (UnauthorizedError, "unauthorized", HTTPStatus.UNAUTHORIZED),
        (ValidationFailedError, "validation_failed", HTTPStatus.UNPROCESSABLE_ENTITY),
        (ServiceUnavailableError, "service_unavailable", HTTPStatus.SERVICE_UNAVAILABLE),
        (InputOutOfRangeError, "input_out_of_range", HTTPStatus.UNPROCESSABLE_ENTITY),
    ],
)
def test_error_subclass_has_expected_code_and_status(
    exc_type: type[AerocastError], expected_code: str, expected_status: HTTPStatus
) -> None:
    error = exc_type("message")

    assert error.code == expected_code
    assert error.status_code == expected_status
    assert isinstance(error, AerocastError)


def test_envelope_for_builds_envelope_from_an_aerocast_error() -> None:
    error = NotFoundError("no forecast", detail={"run_id": "abc"})

    assert envelope_for(error).model_dump() == {
        "error": {"code": "not_found", "message": "no forecast", "detail": {"run_id": "abc"}}
    }


def test_upstream_error_maps_to_502_envelope() -> None:
    error = UpstreamError("archive unavailable", detail={"status": 503})

    assert error.status_code == HTTPStatus.BAD_GATEWAY
    assert envelope_for(error).model_dump() == {
        "error": {
            "code": "upstream_error",
            "message": "archive unavailable",
            "detail": {"status": 503},
        }
    }
