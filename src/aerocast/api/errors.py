"""Custom exceptions and the single error envelope every failure is rendered into.

The envelope is ``{"error": {"code": str, "message": str, "detail": dict | null}}``
as required by the design spec. Nothing else in the codebase builds an error body.
"""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from pydantic import BaseModel, ConfigDict


class ErrorBody(BaseModel):
    """The inner object of the error envelope."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    detail: dict[str, Any] | None = None


class ErrorEnvelope(BaseModel):
    """The single response shape for every error returned by the service."""

    model_config = ConfigDict(frozen=True)

    error: ErrorBody

    @classmethod
    def from_parts(
        cls, *, code: str, message: str, detail: dict[str, Any] | None = None
    ) -> ErrorEnvelope:
        """Build an envelope from its three parts.

        Args:
            code: Stable, machine-readable error identifier.
            message: Human-readable description, safe to show a caller.
            detail: Optional structured context.

        Returns:
            The populated envelope.
        """
        return cls(error=ErrorBody(code=code, message=message, detail=detail))


class AerocastError(Exception):
    """Base class for every error this service raises deliberately.

    Subclasses set ``code`` and ``status_code``; a single handler in
    ``aerocast.api.middleware`` turns any instance into the error envelope.
    """

    code: str = "internal_error"
    status_code: HTTPStatus = HTTPStatus.INTERNAL_SERVER_ERROR

    def __init__(
        self,
        message: str,
        *,
        detail: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Store the message, optional structured detail and response headers.

        Args:
            message: Human-readable description, safe to show a caller.
            detail: Optional structured context attached to the envelope.
            headers: Optional headers for the error response, e.g. ``Retry-After``.
        """
        super().__init__(message)
        self.message = message
        self.detail = detail
        self.headers = dict(headers or {})


class NotFoundError(AerocastError):
    """A requested resource does not exist."""

    code = "not_found"
    status_code = HTTPStatus.NOT_FOUND


class UnauthorizedError(AerocastError):
    """The caller supplied no credential, or the wrong one."""

    code = "unauthorized"
    status_code = HTTPStatus.UNAUTHORIZED


class ValidationFailedError(AerocastError):
    """The request body was well-formed but semantically unacceptable."""

    code = "validation_failed"
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY


class ServiceUnavailableError(AerocastError):
    """A dependency the request needs is unreachable."""

    code = "service_unavailable"
    status_code = HTTPStatus.SERVICE_UNAVAILABLE


class ModelLoadError(AerocastError):
    """The model bundle is missing, corrupt, or internally inconsistent.

    Raised at startup and surfaced by readiness, never swallowed: serving a
    model whose adjacency or scaler disagrees with its graph produces
    confident, wrong forecasts.
    """

    code = "model_load_failed"
    status_code = HTTPStatus.SERVICE_UNAVAILABLE


class InsufficientDataError(AerocastError):
    """The observation window is too sparse to forecast from."""

    code = "insufficient_data"
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY


class InputOutOfRangeError(AerocastError):
    """The built window fails the input guard: a unit or scale error is likely (R6)."""

    code = "input_out_of_range"
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY


class UpstreamError(AerocastError):
    """An external data source failed or returned something unusable."""

    code = "upstream_error"
    status_code = HTTPStatus.BAD_GATEWAY


def envelope_for(error: AerocastError) -> ErrorEnvelope:
    """Render an :class:`AerocastError` into the error envelope.

    Args:
        error: The exception to render.

    Returns:
        The envelope carrying the error's code, message and detail.
    """
    return ErrorEnvelope.from_parts(code=error.code, message=error.message, detail=error.detail)


class RateLimitedError(AerocastError):
    """The caller sent more requests this minute than the limit allows."""

    code = "rate_limited"
    status_code = HTTPStatus.TOO_MANY_REQUESTS
