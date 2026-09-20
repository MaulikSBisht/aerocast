"""Tier 1 unit tests for aerocast.monitor.logging."""

from __future__ import annotations

import io
import json
import logging
from typing import Any

import pytest

from aerocast.monitor.logging import (
    bind_log_context,
    clear_log_context,
    configure_logging,
    get_logger,
)


@pytest.fixture
def stream() -> io.StringIO:
    return io.StringIO()


@pytest.fixture(autouse=True)
def _reset_context() -> Any:
    clear_log_context()
    yield
    clear_log_context()


def _lines(stream: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


def test_configure_logging_writes_a_json_object_per_event(stream: io.StringIO) -> None:
    configure_logging(level="INFO", stream=stream)

    get_logger("test").info("hello", extra_field=1)

    records = _lines(stream)
    assert len(records) == 1
    assert records[0]["event"] == "hello"
    assert records[0]["extra_field"] == 1


def test_configure_logging_includes_level_and_iso_timestamp(stream: io.StringIO) -> None:
    configure_logging(level="INFO", stream=stream)

    get_logger("test").warning("careful")

    record = _lines(stream)[0]
    assert record["level"] == "warning"
    assert record["timestamp"].endswith("Z")


def test_configure_logging_suppresses_events_below_the_configured_level(
    stream: io.StringIO,
) -> None:
    configure_logging(level="WARNING", stream=stream)

    logger = get_logger("test")
    logger.info("not emitted")
    logger.warning("emitted")

    records = _lines(stream)
    assert [record["event"] for record in records] == ["emitted"]


def test_bind_log_context_appears_in_every_subsequent_line(stream: io.StringIO) -> None:
    configure_logging(level="INFO", stream=stream)
    bind_log_context(request_id="req-123")

    logger = get_logger("test")
    logger.info("first")
    logger.info("second")

    records = _lines(stream)
    assert [record["request_id"] for record in records] == ["req-123", "req-123"]


def test_clear_log_context_removes_previously_bound_values(stream: io.StringIO) -> None:
    configure_logging(level="INFO", stream=stream)
    bind_log_context(request_id="req-123")
    clear_log_context()

    get_logger("test").info("after clear")

    assert "request_id" not in _lines(stream)[0]


def test_configure_logging_renders_exception_info_as_a_string_field(
    stream: io.StringIO,
) -> None:
    configure_logging(level="INFO", stream=stream)

    try:
        raise ValueError("kaboom")
    except ValueError:
        get_logger("test").exception("handler failed")

    record = _lines(stream)[0]
    assert "kaboom" in record["exception"]


@pytest.mark.parametrize("logger_name", ["uvicorn", "uvicorn.error"])
def test_configure_logging_routes_uvicorn_loggers_through_the_json_sink(
    stream: io.StringIO, logger_name: str
) -> None:
    # Reproduce uvicorn installing its own plain-text handler before we configure.
    hijacked = logging.getLogger(logger_name)
    hijacked.handlers = [logging.StreamHandler(io.StringIO())]
    hijacked.propagate = False

    configure_logging(level="INFO", stream=stream)
    hijacked.info("started")

    records = _lines(stream)
    assert [record["event"] for record in records] == ["started"]


def test_configure_logging_silences_the_uvicorn_access_logger(stream: io.StringIO) -> None:
    # The middleware emits the access line, carrying request_id and duration_ms.
    # Letting uvicorn.access propagate here would log every request twice.
    access = logging.getLogger("uvicorn.access")
    access.handlers = [logging.StreamHandler(io.StringIO())]
    access.propagate = True

    configure_logging(level="INFO", stream=stream)
    access.info('127.0.0.1 - "GET /health HTTP/1.1" 200')

    assert _lines(stream) == []
