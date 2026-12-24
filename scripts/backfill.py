"""Backfill a deployment from the archive in short chunks (PLAN.md 7.5).

A long ingest is one silent HTTP request of several minutes, which a proxy may
cut off, so the range is ingested in chunks of at most ``--chunk-days`` (14 by
default, about a minute each). A failed chunk is retried once. Then the
forecast runs, where a refusal (for example D14, a dark station) is reported
rather than fatal, and finally drift, which must succeed.

The bearer token is read from ``INTERNAL_TOKEN`` and never from the command
line, so it stays out of process listings and shell history.

Usage:
    INTERNAL_TOKEN=... python scripts/backfill.py --url URL [--days 365]
        [--end YYYY-MM-DD] [--chunk-days 14]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, timezone

import httpx

# The server's ceiling on one ingest request (INGEST_MAX_DAYS, spec section 8).
INGEST_MAX_DAYS = 92
DEFAULT_CHUNK_DAYS = 14
DEFAULT_DAYS = 365
# The archive publishes about 72 h late (INGEST_LAG_DAYS, spec section 5).
DEFAULT_LAG_DAYS = 4
REQUEST_TIMEOUT_SECONDS = 600.0
DEFAULT_PAUSE_SECONDS = 5.0
IST = timezone(timedelta(hours=5, minutes=30))
HTTP_OK = 200
HTTP_CREATED = 201


class BackfillError(RuntimeError):
    """An ingest chunk failed twice; nothing after it was attempted."""


@dataclass
class BackfillReport:
    """What a backfill did, for the log and the exit code."""

    chunks: int = 0
    rows_upserted: int = 0
    days_without_file: int = 0
    forecast_status: int | None = None
    forecast_detail: str = ""
    drift_status: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Every chunk landed, the forecast ran or was refused, and drift ran."""
        forecast_ran = self.forecast_status in (HTTP_CREATED, 422)
        return forecast_ran and self.drift_status == HTTP_OK


def default_end(*, today: date, lag_days: int = DEFAULT_LAG_DAYS) -> date:
    """The last day the archive can have: ``lag_days`` before today (IST).

    Args:
        today: Today's IST date.
        lag_days: The archive's publication lag.

    Returns:
        The default end of the range.
    """
    return today - timedelta(days=lag_days)


def chunks(start: date, end: date, *, chunk_days: int) -> list[tuple[date, date]]:
    """Split an inclusive date range into consecutive spans of at most ``chunk_days``.

    Args:
        start: First day.
        end: Last day.
        chunk_days: Longest span, ``1`` to ``INGEST_MAX_DAYS``.

    Returns:
        The spans, in order, covering every day once.

    Raises:
        ValueError: the range is reversed or ``chunk_days`` is out of bounds.
    """
    if not 1 <= chunk_days <= INGEST_MAX_DAYS:
        raise ValueError(f"chunk_days must be 1 to {INGEST_MAX_DAYS}, got {chunk_days}")
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    spans: list[tuple[date, date]] = []
    first = start
    while first <= end:
        last = min(first + timedelta(days=chunk_days - 1), end)
        spans.append((first, last))
        first = last + timedelta(days=1)
    return spans


def _post(client: httpx.Client, path: str, body: dict[str, str] | None = None) -> httpx.Response:
    return client.post(path, json=body) if body is not None else client.post(path)


def _ingest_chunk(
    client: httpx.Client, first: date, last: date, *, pause: float
) -> dict[str, object]:
    """Ingest one span, retrying once; return the response body."""
    body = {"start_date": first.isoformat(), "end_date": last.isoformat()}
    failure = ""
    for attempt in (1, 2):
        try:
            response = _post(client, "/internal/ingest", body)
        except httpx.HTTPError as error:
            failure = f"{type(error).__name__}: {error}"
        else:
            if response.status_code == HTTP_OK:
                parsed: dict[str, object] = response.json()
                return parsed
            failure = f"HTTP {response.status_code}: {response.text[:300]}"
        if attempt == 1:
            print(f"  {first}..{last} failed ({failure}); retrying", file=sys.stderr)
            time.sleep(pause)
    raise BackfillError(f"ingest {first}..{last} failed twice: {failure}")


def run_backfill(
    client: httpx.Client,
    *,
    start: date,
    end: date,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
    pause: float = DEFAULT_PAUSE_SECONDS,
) -> BackfillReport:
    """Ingest ``start``..``end`` in chunks, then forecast, then drift.

    Args:
        client: A client for the deployment, carrying the bearer token.
        start: First day to ingest.
        end: Last day to ingest.
        chunk_days: Longest span per ingest request.
        pause: Seconds to wait before retrying a failed chunk.

    Returns:
        The report; ``report.ok`` is false if drift failed or the forecast
        failed for any reason other than a refusal (422).

    Raises:
        BackfillError: a chunk failed twice; forecast and drift are not run.
        ValueError: the range or ``chunk_days`` is invalid.
    """
    report = BackfillReport()
    spans = chunks(start, end, chunk_days=chunk_days)
    for index, (first, last) in enumerate(spans, start=1):
        result = _ingest_chunk(client, first, last, pause=pause)
        rows = int(str(result.get("rows_upserted", 0)))
        missing = result.get("days_without_file", [])
        report.chunks += 1
        report.rows_upserted += rows
        report.days_without_file += len(missing) if isinstance(missing, list) else 0
        print(f"  [{index}/{len(spans)}] {first}..{last}: {rows} rows")

    forecast = _post(client, "/internal/forecast")
    report.forecast_status = forecast.status_code
    report.forecast_detail = forecast.text[:500]
    if forecast.status_code != HTTP_CREATED:
        report.notes.append(f"forecast returned {forecast.status_code}: {report.forecast_detail}")

    drift = _post(client, "/internal/drift")
    report.drift_status = drift.status_code
    if drift.status_code != HTTP_OK:
        report.notes.append(f"drift returned {drift.status_code}: {drift.text[:300]}")
    return report


def main(argv: list[str] | None = None) -> int:
    """Run a backfill from the command line.

    Args:
        argv: Arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` when every chunk landed and drift ran (a refused forecast still
        counts), ``1`` when a chunk failed twice or forecast or drift failed
        otherwise, ``2`` on bad arguments or a missing token.
    """
    parser = argparse.ArgumentParser(description="Backfill a deployment from the archive.")
    parser.add_argument("--url", required=True, help="the deployment's base URL")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="days ending on --end")
    parser.add_argument(
        "--end", type=date.fromisoformat, help="last day (default: lag before today, IST)"
    )
    parser.add_argument("--chunk-days", type=int, default=DEFAULT_CHUNK_DAYS)
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS)
    args = parser.parse_args(argv)

    token = os.environ.get("INTERNAL_TOKEN", "").strip()
    if not token:
        print("error: set INTERNAL_TOKEN in the environment", file=sys.stderr)
        return 2
    end = args.end or default_end(today=datetime.now(UTC).astimezone(IST).date())
    start = end - timedelta(days=args.days - 1)
    try:
        spans = chunks(start, end, chunk_days=args.chunk_days)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"backfilling {start}..{end} in {len(spans)} chunk(s) of up to {args.chunk_days} days")
    headers = {"Authorization": f"Bearer {token}"}
    base_url = str(args.url).rstrip("/")
    try:
        with httpx.Client(
            base_url=base_url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS
        ) as client:
            report = run_backfill(
                client, start=start, end=end, chunk_days=args.chunk_days, pause=args.pause
            )
    except (BackfillError, httpx.HTTPError) as error:
        print(f"BACKFILL FAILED: {error}", file=sys.stderr)
        return 1

    print(
        f"ingested {report.rows_upserted} rows in {report.chunks} chunks "
        f"({report.days_without_file} station-days without a file); "
        f"forecast {report.forecast_status}, drift {report.drift_status}"
    )
    for note in report.notes:
        print(f"  note: {note}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
