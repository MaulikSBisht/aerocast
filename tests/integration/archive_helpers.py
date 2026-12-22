"""Fake OpenAQ archive files for tier 2 tests, served through respx."""

from __future__ import annotations

import gzip
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta

import httpx

from aerocast.core.daily import IST

BASE_URL = "https://archive.test"
HEADER = '"location_id","sensors_id","location","datetime","lat","lon","parameter","units","value"'
KEY = re.compile(r"location-(?P<location>\d+)-(?P<day>\d{8})\.csv\.gz$")

Files = dict[tuple[int, date], bytes]


def archive_file(
    location_id: int, day: date, *, pm25: float = 100.0, co_ugm3: float = 1500.0
) -> bytes:
    """A day of hourly PM2.5 and CO readings, end-labelled as the archive labels them."""
    midnight = datetime(day.year, day.month, day.day, tzinfo=IST)
    rows = [HEADER]
    for hour in range(24):
        when = (midnight + timedelta(hours=hour + 1)).isoformat()
        for parameter, units, value in (("pm25", "µg/m³", pm25), ("co", "µg/m³", co_ugm3)):
            rows.append(
                f'{location_id},1,"Station {location_id}","{when}","28.6","77.2",'
                f'"{parameter}","{units}","{value}"'
            )
    return gzip.compress("\n".join([*rows, ""]).encode("utf-8"))


def all_files(locations: list[int], days: list[date], **values: float) -> Files:
    """A file for every location and day."""
    return {
        (location, day): archive_file(location, day, **values)
        for location in locations
        for day in days
    }


def requested_key(request: httpx.Request) -> tuple[int, date]:
    """The (location, day) an archive request asks for."""
    match = KEY.search(request.url.path)
    assert match is not None, request.url
    return int(match["location"]), datetime.strptime(match["day"], "%Y%m%d").date()


def serve_archive(
    files: Files, status_for_missing: int = 404
) -> Callable[[httpx.Request], httpx.Response]:
    """A respx side effect serving ``files`` and ``status_for_missing`` for anything else."""

    def handler(request: httpx.Request) -> httpx.Response:
        key = requested_key(request)
        if key in files:
            return httpx.Response(200, content=files[key])
        return httpx.Response(status_for_missing)

    return handler
