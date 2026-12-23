"""Request-context middleware and the single set of exception handlers.

The middleware is plain ASGI rather than ``BaseHTTPMiddleware`` so that it sits
outside every failure path: it can stamp ``X-Request-ID`` on a response even
when the handler raised, which a ``BaseHTTPMiddleware`` dispatch cannot.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from time import perf_counter
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from aerocast.api.errors import AerocastError, ErrorEnvelope, envelope_for
from aerocast.monitor.logging import bind_log_context, clear_log_context, get_logger
from aerocast.monitor.metrics import record_http_request

REQUEST_ID_HEADER = "x-request-id"

# Metric path label for requests that matched no route.
UNMATCHED_PATH = "unmatched"

_logger = get_logger(__name__)

_STATUS_CODES: dict[int, str] = {
    HTTPStatus.BAD_REQUEST: "bad_request",
    HTTPStatus.UNAUTHORIZED: "unauthorized",
    HTTPStatus.FORBIDDEN: "forbidden",
    HTTPStatus.NOT_FOUND: "not_found",
    HTTPStatus.METHOD_NOT_ALLOWED: "method_not_allowed",
    HTTPStatus.UNPROCESSABLE_ENTITY: "validation_error",
    HTTPStatus.TOO_MANY_REQUESTS: "rate_limited",
    HTTPStatus.SERVICE_UNAVAILABLE: "service_unavailable",
}


def _envelope_response(
    *, status_code: int, code: str, message: str, detail: dict[str, Any] | None = None
) -> JSONResponse:
    """Build a JSON response carrying the error envelope."""
    envelope = ErrorEnvelope.from_parts(code=code, message=message, detail=detail)
    return JSONResponse(status_code=status_code, content=envelope.model_dump())


class RequestContextMiddleware:
    """Assign a request ID, bind it to the log context, and emit one access log line.

    Reuses an inbound ``X-Request-ID`` when the caller supplies one, otherwise
    generates a UUID4. The value is echoed on every response, including error
    responses, and is bound to the log context so every line for the request
    carries it.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the downstream ASGI application."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI event, stamping and logging HTTP requests."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = Headers(scope=scope).get(REQUEST_ID_HEADER) or str(uuid.uuid4())
        method: str = scope["method"]
        path: str = scope["path"]

        clear_log_context()
        bind_log_context(request_id=request_id, path=path, method=method)
        scope.setdefault("state", {})["request_id"] = request_id

        status_code = HTTPStatus.INTERNAL_SERVER_ERROR.value
        started = perf_counter()

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            # Rendered here rather than re-raised, so the response still carries
            # the request ID. Starlette's ServerErrorMiddleware sits outside this
            # middleware and would otherwise respond without the header.
            _logger.exception("unhandled_exception")
            response = _envelope_response(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                code="internal_error",
                message="Internal server error.",
            )
            await response(scope, receive, send_with_request_id)
        finally:
            elapsed = perf_counter() - started
            record_http_request(
                method=method, path=_route_template(scope), status=status_code, seconds=elapsed
            )
            _logger.info(
                "http_request",
                status=status_code,
                duration_ms=round(elapsed * 1000, 3),
            )
            clear_log_context()


def _route_template(scope: Scope) -> str:
    """Return the matched route's template, so metric labels stay bounded.

    The router writes the matched route into the request scope. A request that
    matched nothing is labelled ``unmatched`` rather than by its raw path,
    which a client could vary without limit.
    """
    route = scope.get("route")
    template = getattr(route, "path_format", None)
    return template if isinstance(template, str) else UNMATCHED_PATH


async def handle_aerocast_error(request: Request, exc: Exception) -> JSONResponse:
    """Render an :class:`AerocastError` into the error envelope.

    Args:
        request: The active request, unused beyond the handler signature.
        exc: The raised exception, always an ``AerocastError``.

    Returns:
        The envelope response at the error's own status code.
    """
    assert isinstance(exc, AerocastError)  # noqa: S101 -- handler is registered for this type
    _logger.warning("request_failed", code=exc.code, message=exc.message)
    envelope = envelope_for(exc)
    return JSONResponse(
        status_code=exc.status_code, content=envelope.model_dump(), headers=exc.headers
    )


async def handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
    """Render Starlette's ``HTTPException`` into the error envelope.

    Args:
        request: The active request, unused beyond the handler signature.
        exc: The raised exception, always an ``HTTPException``.

    Returns:
        The envelope response at the exception's status code.
    """
    assert isinstance(exc, HTTPException)  # noqa: S101 -- handler is registered for this type
    code = _STATUS_CODES.get(exc.status_code, "http_error")
    return _envelope_response(status_code=exc.status_code, code=code, message=str(exc.detail))


async def handle_request_validation_error(request: Request, exc: Exception) -> JSONResponse:
    """Render FastAPI request validation failures into the error envelope.

    Args:
        request: The active request, unused beyond the handler signature.
        exc: The raised exception, always a ``RequestValidationError``.

    Returns:
        A 422 envelope response whose detail lists the individual field errors.
    """
    assert isinstance(exc, RequestValidationError)  # noqa: S101 -- registered for this type
    errors = [
        {"loc": [str(part) for part in error["loc"]], "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return _envelope_response(
        status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
        code="validation_error",
        message="Request validation failed.",
        detail={"errors": errors},
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach every exception handler to the application.

    Args:
        app: The application to configure.
    """
    handlers: dict[Any, Callable[[Request, Exception], Awaitable[JSONResponse]]] = {
        AerocastError: handle_aerocast_error,
        HTTPException: handle_http_exception,
        RequestValidationError: handle_request_validation_error,
    }
    for exception_type, handler in handlers.items():
        app.add_exception_handler(exception_type, handler)
