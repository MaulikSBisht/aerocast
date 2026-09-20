"""structlog configuration: one JSON object per line, on stdout.

Every line carries whatever is bound to the request context, which the
request-ID middleware uses to attach ``request_id`` to all logs for a request.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, TextIO

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars, merge_contextvars
from structlog.typing import Processor

from aerocast.config import LogLevel

_LEVEL_NUMBERS: dict[LogLevel, int] = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
}

# Loggers that configure themselves with their own handlers and must be
# redirected to the JSON sink.
_HIJACKED_LOGGERS: tuple[str, ...] = ("uvicorn", "uvicorn.error")

# The request-context middleware emits the access line, with request_id and
# duration_ms attached. uvicorn's own access logger would duplicate it.
_SILENCED_LOGGERS: tuple[str, ...] = ("uvicorn.access",)


def configure_logging(level: LogLevel = "INFO", *, stream: TextIO | None = None) -> None:
    """Configure structlog to emit JSON lines.

    Also points the stdlib root logger at the same stream and level, so records
    from uvicorn and third-party libraries do not bypass the configured sink.

    Args:
        level: Minimum level to emit.
        stream: Destination. Defaults to ``sys.stdout``.
    """
    destination = sys.stdout if stream is None else stream
    level_number = _LEVEL_NUMBERS[level]

    processors: list[Processor] = [
        merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.EventRenamer("event"),
        structlog.processors.JSONRenderer(),
    ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level_number),
        logger_factory=structlog.WriteLoggerFactory(file=destination),
        # Reconfiguration must take effect immediately, including between tests.
        cache_logger_on_first_use=False,
    )

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    stdlib_handler = logging.StreamHandler(destination)
    stdlib_handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=[
                merge_contextvars,
                structlog.stdlib.add_log_level,
                structlog.processors.TimeStamper(fmt="iso", utc=True),
            ],
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.EventRenamer("event"),
                structlog.processors.JSONRenderer(),
            ],
        )
    )
    root.addHandler(stdlib_handler)
    root.setLevel(level_number)

    # uvicorn installs its own plain-text handlers on these loggers and sets
    # propagate=False. Strip them so its records reach the JSON sink above
    # instead of appearing as unstructured lines alongside our own.
    for logger_name in _HIJACKED_LOGGERS:
        hijacked = logging.getLogger(logger_name)
        hijacked.handlers.clear()
        hijacked.propagate = True

    for logger_name in _SILENCED_LOGGERS:
        silenced = logging.getLogger(logger_name)
        silenced.handlers.clear()
        silenced.propagate = False


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound logger.

    Args:
        name: Logger name, conventionally ``__name__``.

    Returns:
        A structlog bound logger writing through the configured processors.
    """
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger


def bind_log_context(**values: Any) -> None:
    """Bind values onto the current context so later log lines carry them.

    Args:
        **values: Key/value pairs to merge into every subsequent log line in
            this context (task or request).
    """
    bind_contextvars(**values)


def clear_log_context() -> None:
    """Drop everything bound to the current log context."""
    clear_contextvars()
