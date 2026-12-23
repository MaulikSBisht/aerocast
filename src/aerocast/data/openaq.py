"""Client for the public OpenAQ archive on S3 (no credentials).

Findings from probing the real bucket (2026-12-17):

* One gzipped CSV per location per local day, at
  ``records/csv.gz/locationid={id}/year={YYYY}/month={MM}/location-{id}-{YYYYMMDD}.csv.gz``.
* A day without a file is a plain 404. It means "no data", not a failure.
* Publication lag: day D's file appears at about 00:00 IST on D+4.
* Columns: location_id, sensors_id, location, datetime, lat, lon, parameter,
  units, value. Location names are quoted and contain commas.
* Timestamps carry ``+05:30`` and fall in ``(D 00:00, D+1 00:00]``. CPCB
  stations report every 15 minutes, other sources hourly with each hour
  labelled by its end, so a file may include next-day midnight.
* Units are UTF-8 (U+00B5 for micro). CO is in ug/m3, not mg/m3.
* Values can be negative (sensor sentinels). They're returned as found; the
  aggregation step decides what to drop.

Daily aggregation and unit conversion are not done here.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
import time
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from http import HTTPStatus

import httpx

from aerocast.api.errors import UpstreamError
from aerocast.data.openaq_listing import month_prefixes, parse_listing
from aerocast.monitor.logging import get_logger

_logger = get_logger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))
POLLUTANTS = frozenset({"pm25", "pm10", "no2", "so2", "o3", "co"})
_COLUMNS = frozenset(
    {"location_id", "sensors_id", "location", "datetime", "lat", "lon"}
) | frozenset({"parameter", "units", "value"})


@dataclass(frozen=True)
class Reading:
    """One measurement of one pollutant, in the units the archive reports."""

    parameter: str
    units: str
    value: float
    observed_at: datetime
    sensor_id: int


@dataclass(frozen=True)
class LocationDay:
    """One location's file for one local day, reduced to the model's pollutants."""

    location_id: int
    name: str
    lat: float
    lon: float
    readings: tuple[Reading, ...]


def archive_key(location_id: int, day: date) -> str:
    """Return the bucket key of a location's file for one day.

    Args:
        location_id: OpenAQ location ID.
        day: Local (IST) calendar day.

    Returns:
        The object key, without a leading slash.
    """
    return (
        f"records/csv.gz/locationid={location_id}/year={day.year}/month={day.month:02d}/"
        f"location-{location_id}-{day:%Y%m%d}.csv.gz"
    )


def parse_day_csv(raw: bytes, location_id: int, day: date) -> LocationDay:
    """Decompress and parse one archive file.

    Args:
        raw: The gzipped CSV as downloaded.
        location_id: Location the file was requested for.
        day: Day the file was requested for.

    Returns:
        The location's metadata and its readings for the model's pollutants.

    Raises:
        UpstreamError: if the file is corrupt, lacks a column or any row, holds
            a row for another location or day, or a pollutant value is not a
            finite number.
    """
    context = {"location_id": location_id, "day": day.isoformat()}
    start = datetime(day.year, day.month, day.day, tzinfo=IST)
    end = start + timedelta(days=1)
    try:
        text = gzip.decompress(raw).decode("utf-8")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        missing = _COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise UpstreamError(
                "archive file lacks expected columns",
                detail={**context, "missing": sorted(missing)},
            )
        rows = list(reader)
        if not rows:
            raise UpstreamError("archive file has no rows", detail=context)

        readings: list[Reading] = []
        for row in rows:
            if int(row["location_id"]) != location_id:
                raise ValueError("row belongs to another location")
            observed_at = datetime.fromisoformat(row["datetime"])
            # A naive timestamp raises TypeError on comparison.
            if not start < observed_at <= end:
                raise ValueError("timestamp outside the requested day")
            if row["parameter"] not in POLLUTANTS:
                continue
            value = float(row["value"])
            if not math.isfinite(value):
                raise ValueError("value is not finite")
            readings.append(
                Reading(row["parameter"], row["units"], value, observed_at, int(row["sensors_id"]))
            )

        return LocationDay(
            location_id=location_id,
            name=rows[0]["location"],
            lat=float(rows[0]["lat"]),
            lon=float(rows[0]["lon"]),
            readings=tuple(readings),
        )
    except (OSError, EOFError, zlib.error, csv.Error, ValueError, TypeError) as error:
        # A short row leaves None in a column, which surfaces as TypeError.
        raise UpstreamError(
            "archive file could not be parsed", detail={**context, "reason": str(error)}
        ) from error


class ArchiveClient:
    """Fetches location-day files over HTTPS, retrying transient failures."""

    def __init__(
        self,
        http: httpx.Client,
        *,
        base_url: str,
        timeout: float = 10.0,
        max_retries: int = 3,
        base_backoff: float = 1.0,
        max_backoff: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Configure the client.

        Args:
            http: HTTP client, owned and closed by the caller.
            base_url: Endpoint of the bucket.
            timeout: Seconds allowed for each request.
            max_retries: Retries after the first attempt.
            base_backoff: First retry delay in seconds; doubles each time.
            max_backoff: Longest delay, including a server's ``Retry-After``.
            sleep: Delay function.
        """
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff
        self._sleep = sleep

    def fetch_day(self, location_id: int, day: date) -> LocationDay | None:
        """Download and parse one location's file for one day.

        Args:
            location_id: OpenAQ location ID.
            day: Local (IST) calendar day.

        Returns:
            The parsed day, or None when the archive has no file for it.

        Raises:
            UpstreamError: if the download keeps failing, is refused, or the
                file cannot be parsed.
        """
        content = self._get(archive_key(location_id, day))
        return None if content is None else parse_day_csv(content, location_id, day)

    def available_days(self, location_id: int, start: date, end: date) -> set[date]:
        """List the days in a range for which a location has a file.

        Args:
            location_id: OpenAQ location ID.
            start: First day, inclusive.
            end: Last day, inclusive.

        Returns:
            The days with a file. Empty when the location has none.

        Raises:
            UpstreamError: if a listing keeps failing, is refused, or cannot be
                parsed.
        """
        days: set[date] = set()
        for prefix in month_prefixes(location_id, start, end):
            token: str | None = None
            while True:
                params = {"list-type": "2", "prefix": prefix}
                if token is not None:
                    params["continuation-token"] = token
                body = self._get("", params)
                if body is None:
                    raise UpstreamError("OpenAQ archive listing not found", detail=params)
                page = parse_listing(body, location_id)
                days.update(day for day in page.days if start <= day <= end)
                token = page.next_token
                if token is None:
                    break
        return days

    def _get(self, key: str, params: Mapping[str, str] | None = None) -> bytes | None:
        """Return a response body, None on 404, retrying 429, 5xx and network errors."""
        url = f"{self._base_url}/{key}"
        # A listing has no object key; its prefix identifies it in logs and errors.
        target = key or (params or {}).get("prefix", "")
        attempt = 0
        while True:
            status: int | None = None
            headers: Mapping[str, str] = {}
            try:
                response = self._http.get(url, params=params, timeout=self._timeout)
            except httpx.TransportError as error:
                reason = type(error).__name__
            else:
                status, headers = response.status_code, response.headers
                if status == HTTPStatus.OK:
                    return response.content
                if status == HTTPStatus.NOT_FOUND:
                    return None
                reason = f"HTTP {status}"
                if status != HTTPStatus.TOO_MANY_REQUESTS and status < 500:
                    break

            if attempt >= self._max_retries:
                break
            delay = self._delay(attempt, headers.get("Retry-After"))
            _logger.warning("archive_retry", key=target, reason=reason, delay_s=delay)
            self._sleep(delay)
            attempt += 1

        raise UpstreamError(
            "OpenAQ archive request failed",
            detail={"key": target, "status": status, "reason": reason, "attempts": attempt + 1},
        )

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        """Seconds to wait: ``Retry-After`` if usable, else exponential; always capped."""
        delay = self._base_backoff * 2**attempt
        if retry_after is not None and retry_after.strip().isdigit():
            delay = float(retry_after)
        return float(min(delay, self._max_backoff))
