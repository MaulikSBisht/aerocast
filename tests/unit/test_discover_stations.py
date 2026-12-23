"""Tier 1 tests for the station discovery script. All HTTP is mocked with respx."""

from __future__ import annotations

import gzip
import json
import math
import os
import subprocess
import sys
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from discover_stations import (
    CandidateReport,
    SlotCandidates,
    clean_name,
    evaluate,
    haversine_km,
    load_slots,
    name_matches,
    rank,
    render,
)

from aerocast.data.openaq import ArchiveClient, archive_key

BASE_URL = "https://archive.test"
TODAY = date(2026, 12, 17)
END = date(2026, 12, 13)
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
CANDIDATES = SCRIPTS / "station_candidates.json"

# The real release's dataset_info.json "station_order" (model-v1.0.0). Listed
# literally because the artifact is downloaded, never committed.
STATION_ORDER = [
    "anand_vihar",
    "bawana",
    "chandni_chowk",
    "dwarka_sector8",
    "indirapuram",
    "lodhi_road",
    "loni",
    "rohini",
    "sector1_noida",
    "wazirpur",
]


@pytest.fixture
def http() -> Iterator[httpx.Client]:
    with httpx.Client() as client:
        yield client


def _slot() -> SlotCandidates:
    return SlotCandidates(
        slot="anand_vihar",
        latitude=28.6469,
        longitude=77.3160,
        training_id=8472,
        name_candidates=(235,),
    )


def _day_file(location_id: int, day: date, name: str, lat: float, parameters: list[str]) -> bytes:
    header = "location_id,sensors_id,location,datetime,lat,lon,parameter,units,value"
    rows = [
        f'{location_id},1,"{name}",{day.isoformat()}T01:00:00+05:30,{lat},77.316,{p},x,1.0'
        for p in parameters
    ]
    return gzip.compress("\n".join([header, *rows, ""]).encode("utf-8"))


def _mock_location(
    location_id: int, days: list[date], name: str, lat: float, parameters: list[str]
) -> None:
    def listing(request: httpx.Request) -> httpx.Response:
        prefix = request.url.params["prefix"]
        keys = "".join(
            f"<Contents><Key>{archive_key(location_id, day)}</Key></Contents>"
            for day in days
            if archive_key(location_id, day).startswith(prefix)
        )
        body = (
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"{keys}<IsTruncated>false</IsTruncated></ListBucketResult>"
        )
        return httpx.Response(200, content=body.encode("utf-8"))

    respx.get(f"{BASE_URL}/", params__contains={"list-type": "2"}).mock(side_effect=listing)
    for day in days:
        respx.get(f"{BASE_URL}/{archive_key(location_id, day)}").respond(
            200, content=_day_file(location_id, day, name, lat, parameters)
        )


def _evaluate(http: httpx.Client, location_id: int = 235, role: str = "name") -> CandidateReport:
    client = ArchiveClient(http, base_url=BASE_URL)
    return evaluate(_slot(), location_id, role, client, TODAY, lag_days=4)


def _report(location_id: int, distance_km: float | None, name_match: bool) -> CandidateReport:
    return CandidateReport(
        slot="anand_vihar",
        location_id=location_id,
        role="name",
        archive_name="x",
        latitude=None,
        longitude=None,
        distance_km=distance_km,
        name_match=name_match,
        pollutants=(),
        days_available=0,
        days_expected=61,
    )


def test_haversine_km_matches_known_distance() -> None:
    """One degree of latitude on a 6371 km sphere is 6371 * pi / 180 = 111.195 km."""
    assert haversine_km(28.0, 77.0, 29.0, 77.0) == pytest.approx(6371 * math.pi / 180)
    assert haversine_km(28.0, 77.0, 28.0, 77.0) == 0.0


@pytest.mark.parametrize(
    ("slot", "archive_name", "expected"),
    [
        ("anand_vihar", "Anand Vihar, New Delhi - DPCC", True),
        ("dwarka_sector8", "Dwarka-Sector 8, Delhi - DPCC", True),
        ("sector1_noida", "Sector-1, Noida - UPPCB", True),
        ("lodhi_road", "LODHI ROAD, New Delhi - IMD", True),
        ("anand_vihar", "Bawana, Delhi - DPCC", False),
        ("loni", "Colony Road, Delhi", False),
        ("dwarka_sector8", "Sector 8, Noida", False),
    ],
)
def test_name_matches_normalises_case_punctuation_and_spacing(
    slot: str, archive_name: str, expected: bool
) -> None:
    assert name_matches(slot, archive_name) is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Anand Vihar, New Delhi - DPCC-3379575", "Anand Vihar, New Delhi - DPCC"),
        ("Bawana, Delhi - DPCC-8472", "Bawana, Delhi - DPCC"),
        ("Sector-1, Noida - UPPCB", "Sector-1, Noida - UPPCB"),
    ],
)
def test_clean_name_strips_the_sensor_node_suffix(raw: str, expected: str) -> None:
    assert clean_name(raw) == expected


def test_discover_ranks_candidates_by_name_and_distance() -> None:
    reports = [
        _report(1, 0.5, False),
        _report(2, 9.0, True),
        _report(3, None, False),
        _report(4, 1.0, True),
    ]

    assert [report.location_id for report in rank(reports)] == [4, 2, 1, 3]


@respx.mock
def test_discover_reports_pollutant_coverage_per_candidate(http: httpx.Client) -> None:
    days = [END, END - timedelta(days=1), END - timedelta(days=40)]
    _mock_location(
        235, days, "Anand Vihar, New Delhi - DPCC-3379575", 28.6468, ["so2", "pm25", "nox"]
    )

    report = _evaluate(http)

    assert report.pollutants == ("pm25", "so2")
    assert report.days_available == 3
    assert report.days_expected == 61
    assert report.archive_name == "Anand Vihar, New Delhi - DPCC"
    assert report.name_match is True
    assert report.distance_km == pytest.approx(0.011, abs=0.01)


@respx.mock
def test_discover_coverage_window_ends_lag_days_before_today(http: httpx.Client) -> None:
    # 61 days ending 2026-12-13 start on 2026-10-14.
    inside = [date(2026, 10, 14), END]
    outside = [date(2026, 10, 13), date(2026, 12, 14)]
    _mock_location(235, inside + outside, "Anand Vihar", 28.6469, ["pm25"])

    report = _evaluate(http)

    assert report.days_available == 2


@respx.mock
def test_discover_candidate_without_files_reports_no_name(http: httpx.Client) -> None:
    _mock_location(235, [], "unused", 0.0, [])

    report = _evaluate(http)

    assert report.archive_name is None
    assert report.distance_km is None
    assert report.name_match is False
    assert report.pollutants == ()
    assert report.days_available == 0


def test_candidates_file_covers_every_station_slot_once() -> None:
    slots = load_slots(CANDIDATES)

    assert [slot.slot for slot in slots] == STATION_ORDER
    assert [slot.training_id for slot in slots] == [
        8472,
        11603,
        6931,
        6924,
        8235,
        7005,
        8239,
        10831,
        6980,
        8915,
    ]
    for slot in slots:
        assert slot.name_candidates
        assert len(set(slot.name_candidates)) == len(slot.name_candidates)


def test_candidates_file_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"slots": [], "extra": 1}), encoding="utf-8")

    with pytest.raises(ValueError, match="extra"):
        load_slots(path)


def test_render_marks_training_and_name_correct_ids() -> None:
    training = _report(8472, 14.0, False).model_copy(update={"role": "training"})
    named = _report(235, 0.1, True)

    table = render([named, training])

    assert "| anand_vihar | 235 | name |" in table
    assert "| anand_vihar | 8472 | training |" in table
    assert "0/61" in table


def test_discover_script_runs_without_the_package_installed(tmp_path: Path) -> None:
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}

    result = subprocess.run(  # noqa: S603 - fixed argument list, no shell
        [sys.executable, str(SCRIPTS / "discover_stations.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--lag-days" in result.stdout
