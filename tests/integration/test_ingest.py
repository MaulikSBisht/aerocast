"""Tier 2 tests for the ingest service: respx serves archive files, Postgres stores rows."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, timedelta

import httpx
import pytest
import respx
from sqlalchemy.orm import Session

from aerocast.api.errors import UpstreamError, ValidationFailedError
from aerocast.data.ingest import StationDay, ingest_range
from aerocast.data.openaq import ArchiveClient
from aerocast.data.repositories import MEASUREMENT_FIELDS, list_observations_between, list_stations

from .archive_helpers import BASE_URL, all_files, serve_archive

FIRST = date(2026, 12, 1)
SECOND = date(2026, 12, 2)


@pytest.fixture
def archive() -> Iterator[respx.Router]:
    with respx.mock(base_url=BASE_URL, assert_all_called=False) as router:
        yield router


@pytest.fixture
def client() -> Iterator[ArchiveClient]:
    with httpx.Client() as http:
        yield ArchiveClient(http, base_url=BASE_URL, sleep=lambda _seconds: None)


@pytest.fixture
def locations(session: Session) -> list[int]:
    """The seeded stations' archive location IDs, in slot order."""
    return [station.openaq_location_id for station in list_stations(session)]


def _stored(session: Session) -> list[tuple[object, ...]]:
    return [
        (row.station_id, row.obs_date, *(getattr(row, field) for field in MEASUREMENT_FIELDS))
        for row in list_observations_between(session, FIRST, SECOND)
    ]


def test_ingest_range_upserts_one_row_per_station_day(
    session: Session, client: ArchiveClient, archive: respx.Router, locations: list[int]
) -> None:
    archive.route(path__regex=r"^/records/").mock(
        side_effect=serve_archive(all_files(locations, [FIRST, SECOND]))
    )

    report = ingest_range(session, client, FIRST, SECOND, max_days=92)

    rows = list_observations_between(session, FIRST, SECOND)
    assert len(locations) == 10
    assert report.rows_upserted == 20
    assert len(rows) == 20
    assert report.days_without_file == []
    assert [row.pm25 for row in rows] == pytest.approx([100.0] * 20)
    # PM2.5 100 on the 90-120 → 201-300 segment: 201 + 10/30 * 99 = 234.
    assert [row.aqi for row in rows] == pytest.approx([234.0] * 20)


def test_ingest_converts_units_before_storing(
    session: Session, client: ArchiveClient, archive: respx.Router, locations: list[int]
) -> None:
    archive.route(path__regex=r"^/records/").mock(
        side_effect=serve_archive(all_files(locations, [FIRST], co_ugm3=1800.0))
    )

    ingest_range(session, client, FIRST, FIRST, max_days=92)

    rows = list_observations_between(session, FIRST, FIRST)
    assert [row.co for row in rows] == pytest.approx([1.8] * 10)


def test_ingest_rerun_is_idempotent(
    session: Session, client: ArchiveClient, archive: respx.Router, locations: list[int]
) -> None:
    archive.route(path__regex=r"^/records/").mock(
        side_effect=serve_archive(all_files(locations, [FIRST, SECOND]))
    )

    first = ingest_range(session, client, FIRST, SECOND, max_days=92)
    stored_once = _stored(session)
    second = ingest_range(session, client, FIRST, SECOND, max_days=92)

    assert second == first
    assert _stored(session) == stored_once


def test_ingest_missing_file_writes_no_row_and_is_reported(
    session: Session, client: ArchiveClient, archive: respx.Router, locations: list[int]
) -> None:
    files = all_files(locations, [FIRST, SECOND])
    del files[(locations[4], SECOND)]
    archive.route(path__regex=r"^/records/").mock(side_effect=serve_archive(files))

    report = ingest_range(session, client, FIRST, SECOND, max_days=92)

    assert report.rows_upserted == 19
    assert report.days_without_file == [StationDay(station_id=4, day=SECOND)]
    assert list_observations_between(session, SECOND, SECOND, station_id=4) == []


def test_ingest_late_file_replaces_earlier_row(
    session: Session, client: ArchiveClient, archive: respx.Router, locations: list[int]
) -> None:
    route = archive.route(path__regex=r"^/records/")
    route.mock(side_effect=serve_archive(all_files(locations, [FIRST], pm25=100.0)))
    ingest_range(session, client, FIRST, FIRST, max_days=92)

    route.mock(side_effect=serve_archive(all_files(locations, [FIRST], pm25=200.0)))
    ingest_range(session, client, FIRST, FIRST, max_days=92)

    rows = list_observations_between(session, FIRST, FIRST)
    assert len(rows) == 10
    assert [row.pm25 for row in rows] == pytest.approx([200.0] * 10)


def test_ingest_range_over_limit_raises_validation_error(
    session: Session, client: ArchiveClient, archive: respx.Router
) -> None:
    route = archive.route(path__regex=r"^/records/").respond(404)

    with pytest.raises(ValidationFailedError):
        ingest_range(session, client, FIRST, FIRST + timedelta(days=2), max_days=2)

    assert not route.called


def test_ingest_start_after_end_raises_validation_error(
    session: Session, client: ArchiveClient, archive: respx.Router
) -> None:
    route = archive.route(path__regex=r"^/records/").respond(404)

    with pytest.raises(ValidationFailedError):
        ingest_range(session, client, SECOND, FIRST, max_days=92)

    assert not route.called


def test_ingest_upstream_failure_propagates_and_writes_nothing(
    session: Session, client: ArchiveClient, archive: respx.Router, locations: list[int]
) -> None:
    # Only the first three stations have files; the fourth is refused (403).
    files = all_files(locations[:3], [FIRST])
    archive.route(path__regex=r"^/records/").mock(
        side_effect=serve_archive(files, status_for_missing=403)
    )

    with pytest.raises(UpstreamError):
        ingest_range(session, client, FIRST, FIRST, max_days=92)

    assert list_observations_between(session, FIRST, SECOND) == []
