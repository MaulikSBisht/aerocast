"""Tier 1 tests for the archive unit-history audit. All HTTP is mocked with respx."""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from datetime import date

import httpx
import pytest
import respx
from audit_archive_units import (
    MonthAudit,
    UnitStat,
    audit_days,
    audit_location,
    find_switches,
    months_between,
    render,
    sample_days,
)

from aerocast.data.openaq import ArchiveClient, archive_key

BASE_URL = "https://archive.test"
HEADER = '"location_id","sensors_id","location","datetime","lat","lon","parameter","units","value"'
UGM3 = "\u00b5g/m\u00b3"


def _file(day: date, rows: list[tuple[int, str, str, float]], location_id: int = 10831) -> bytes:
    lines = [HEADER]
    for sensor, parameter, units, value in rows:
        lines.append(
            f'{location_id},{sensor},"Rohini, Delhi - DPCC-3379515",'
            f'"{day.isoformat()}T10:00:00+05:30","28.73","77.11","{parameter}","{units}","{value}"'
        )
    return gzip.compress(("\n".join(lines) + "\n").encode("utf-8"))


@pytest.fixture
def client() -> Iterator[ArchiveClient]:
    with httpx.Client() as http:
        yield ArchiveClient(http, base_url=BASE_URL, max_retries=0, sleep=lambda _: None)


def _mock(day: date, content: bytes | None, location_id: int = 10831) -> None:
    route = respx.get(f"{BASE_URL}/{archive_key(location_id, day)}")
    if content is None:
        route.respond(404)
    else:
        route.respond(200, content=content)


def test_audit_units_sample_days_are_fifth_and_twentieth() -> None:
    assert sample_days(2026, 1) == (date(2026, 1, 5), date(2026, 1, 20))


def test_audit_units_months_between_is_inclusive() -> None:
    assert months_between(date(2025, 11, 30), date(2026, 2, 1)) == [
        (2025, 11),
        (2025, 12),
        (2026, 1),
        (2026, 2),
    ]


@respx.mock
def test_audit_units_records_label_per_sensor_month(client: ArchiveClient) -> None:
    _mock(
        date(2026, 1, 5), _file(date(2026, 1, 5), [(1, "co", "ppb", 0.6), (2, "pm25", UGM3, 100)])
    )
    _mock(date(2026, 1, 20), _file(date(2026, 1, 20), [(1, "co", "ppb", 1.0)]))

    [month] = audit_location(client, 10831, [(2026, 1)])

    assert month.missing is False
    assert (
        UnitStat(
            location_id=10831,
            month="2026-01",
            pollutant="co",
            sensor_id=1,
            unit="ppb",
            n=2,
            median=0.8,
            p99=1.0,
        )
        in month.stats
    )
    assert {(s.pollutant, s.unit) for s in month.stats} == {("co", "ppb"), ("pm25", UGM3)}


@respx.mock
def test_audit_units_missing_month_is_reported_not_fatal(client: ArchiveClient) -> None:
    _mock(date(2026, 1, 5), None)
    _mock(date(2026, 1, 20), None)
    _mock(date(2026, 2, 5), _file(date(2026, 2, 5), [(1, "co", UGM3, 1800)]))
    _mock(date(2026, 2, 20), None)

    months = audit_location(client, 10831, [(2026, 1), (2026, 2)])

    assert [(m.month, m.missing) for m in months] == [("2026-01", True), ("2026-02", False)]
    assert months[1].stats[0].median == 1800


@respx.mock
def test_audit_units_unparseable_day_is_recorded_as_error(client: ArchiveClient) -> None:
    respx.get(f"{BASE_URL}/{archive_key(10831, date(2026, 1, 5))}").respond(
        200, content=b"not gzip"
    )
    _mock(date(2026, 1, 20), None)

    [month] = audit_location(client, 10831, [(2026, 1)])

    assert month.missing is True
    assert month.errors == ("2026-01-05",)


def _stat(month: str, unit: str, median: float, sensor: int = 1) -> UnitStat:
    return UnitStat(
        location_id=10831,
        month=month,
        pollutant="co",
        sensor_id=sensor,
        unit=unit,
        n=10,
        median=median,
        p99=median * 2,
    )


def test_audit_units_detects_label_switch_and_reports_both_medians() -> None:
    months = [
        MonthAudit(location_id=10831, month="2025-12", stats=(_stat("2025-12", UGM3, 1790),)),
        MonthAudit(location_id=10831, month="2026-01", stats=(_stat("2026-01", "ppb", 0.63),)),
        MonthAudit(location_id=10831, month="2026-02", stats=(_stat("2026-02", "ppb", 0.7),)),
    ]

    [switch] = find_switches(months)

    assert switch.pollutant == "co"
    assert (switch.before_month, switch.after_month) == ("2025-12", "2026-01")
    assert switch.before == {UGM3: 1790}
    assert switch.after == {"ppb": 0.63}


def test_audit_units_switch_skips_missing_months() -> None:
    months = [
        MonthAudit(location_id=10831, month="2025-11", stats=(_stat("2025-11", UGM3, 1500),)),
        MonthAudit(location_id=10831, month="2025-12", missing=True),
        MonthAudit(location_id=10831, month="2026-01", stats=(_stat("2026-01", UGM3, 1600),)),
    ]

    assert find_switches(months) == []


def test_audit_units_render_lists_runs_switches_and_missing_months() -> None:
    months = [
        MonthAudit(location_id=10831, month="2025-12", stats=(_stat("2025-12", UGM3, 1790),)),
        MonthAudit(location_id=10831, month="2026-01", stats=(_stat("2026-01", "ppb", 0.63),)),
        MonthAudit(location_id=10831, month="2026-02", missing=True),
    ]

    text = render({10831: "Rohini, Delhi - DPCC"}, {10831: months})

    assert "## 10831 Rohini, Delhi - DPCC" in text
    assert "| co | 1 | ppb | 2026-01 | 2026-01 | 1 | 0.63 |" in text
    assert "| co | 2025-12 → 2026-01 |" in text
    assert "Missing months: 2026-02" in text


@respx.mock
def test_audit_units_daily_mode_labels_each_day(client: ArchiveClient) -> None:
    _mock(date(2026, 12, 7), _file(date(2026, 12, 7), [(1, "co", "ppb", 1.05)]))
    _mock(date(2026, 12, 8), _file(date(2026, 12, 8), [(1, "co", UGM3, 1185)]))

    days = audit_days(client, 10831, [date(2026, 12, 7), date(2026, 12, 8)])

    assert [d.month for d in days] == ["2026-12-07", "2026-12-08"]
    [switch] = find_switches(days)
    assert switch.before == {"ppb": 1.05}
    assert switch.after == {UGM3: 1185}
