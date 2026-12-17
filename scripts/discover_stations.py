"""Check each model station slot's candidate location IDs against the archive.

Reads ``station_candidates.json`` next to this file, looks every candidate up
in the public OpenAQ S3 archive and writes a markdown table to stdout. It
changes nothing.

Usage: ``python scripts/discover_stations.py``
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

# The package is not installed into the environment, so a direct run needs src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aerocast.data.openaq import IST, ArchiveClient

CANDIDATES_FILE = Path(__file__).with_name("station_candidates.json")
ARCHIVE_URL = "https://openaq-data-archive.s3.amazonaws.com"
# Days of files counted, ending at the newest day the lag allows.
COVERAGE_DAYS = 61
LAG_DAYS = 4
EARTH_RADIUS_KM = 6371.0


class SlotCandidates(BaseModel):
    """One model station slot and the location IDs that could feed it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot: str
    latitude: float
    longitude: float
    training_id: int
    name_candidates: tuple[int, ...]


class CandidateFile(BaseModel):
    """The layout of ``station_candidates.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    slots: tuple[SlotCandidates, ...]


class CandidateReport(BaseModel):
    """What the archive says about one candidate ID for one slot."""

    model_config = ConfigDict(frozen=True)

    slot: str
    location_id: int
    role: str
    archive_name: str | None
    latitude: float | None
    longitude: float | None
    distance_km: float | None
    name_match: bool
    pollutants: tuple[str, ...]
    days_available: int
    days_expected: int


def load_slots(path: Path) -> tuple[SlotCandidates, ...]:
    """Read the candidate file.

    Args:
        path: A JSON file shaped like ``station_candidates.json``.

    Returns:
        The slots, in model station order.

    Raises:
        ValueError: if the file does not match the expected layout.
    """
    try:
        return CandidateFile.model_validate_json(path.read_bytes()).slots
    except ValidationError as error:
        raise ValueError(f"invalid candidate file: {error}") from error


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance between two points in kilometres."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    half_chord = (
        math.sin((phi2 - phi1) / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(half_chord))


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def name_matches(slot: str, archive_name: str) -> bool:
    """Say whether an archive station name starts with the slot's name.

    Case, punctuation and spacing are ignored, so ``dwarka_sector8`` matches
    ``Dwarka-Sector 8, Delhi - DPCC``.
    """
    return _squash(archive_name).startswith(_squash(slot))


def clean_name(archive_name: str) -> str:
    """Strip the trailing ``-digits`` sensor-node suffix from an archive name."""
    return re.sub(r"-\d+$", "", archive_name.strip())


def evaluate(
    slot: SlotCandidates,
    location_id: int,
    role: str,
    client: ArchiveClient,
    today: date,
    *,
    lag_days: int = LAG_DAYS,
) -> CandidateReport:
    """Look one candidate up in the archive.

    Name, coordinates and pollutants come from its newest file in the window.

    Args:
        slot: The model slot the candidate is for.
        location_id: Candidate OpenAQ location ID.
        role: Why it is a candidate, for the report.
        client: Archive client.
        today: Today's date in IST.
        lag_days: Days the archive's publication trails today.

    Returns:
        The report. Metadata is None when the window holds no file.

    Raises:
        UpstreamError: if the archive cannot be read.
    """
    end = today - timedelta(days=lag_days)
    start = end - timedelta(days=COVERAGE_DAYS - 1)
    days = client.available_days(location_id, start, end)
    latest = client.fetch_day(location_id, max(days)) if days else None

    name = None if latest is None else clean_name(latest.name)
    return CandidateReport(
        slot=slot.slot,
        location_id=location_id,
        role=role,
        archive_name=name,
        latitude=None if latest is None else latest.lat,
        longitude=None if latest is None else latest.lon,
        distance_km=(
            None
            if latest is None
            else haversine_km(slot.latitude, slot.longitude, latest.lat, latest.lon)
        ),
        name_match=name is not None and name_matches(slot.slot, name),
        pollutants=(
            () if latest is None else tuple(sorted({r.parameter for r in latest.readings}))
        ),
        days_available=len(days),
        days_expected=COVERAGE_DAYS,
    )


def rank(reports: Sequence[CandidateReport]) -> list[CandidateReport]:
    """Order candidates: name matches first, then nearest, unknown distance last."""
    return sorted(
        reports,
        key=lambda r: (
            not r.name_match,
            math.inf if r.distance_km is None else r.distance_km,
        ),
    )


def candidate_roles(slot: SlotCandidates) -> dict[int, str]:
    """Map each candidate ID of a slot to ``training``, ``name`` or both."""
    roles = {slot.training_id: "training"}
    for location_id in slot.name_candidates:
        roles[location_id] = "training+name" if location_id == slot.training_id else "name"
    return roles


def render(reports: Sequence[CandidateReport]) -> str:
    """Render the reports as a markdown table, in the order given."""
    lines = [
        "| Slot | ID | Role | Archive name | Lat | Lon | km | Name match | Pollutants | Days |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        lat = "-" if r.latitude is None else f"{r.latitude:.6f}"
        lon = "-" if r.longitude is None else f"{r.longitude:.6f}"
        distance = "-" if r.distance_km is None else f"{r.distance_km:.2f}"
        lines.append(
            f"| {r.slot} | {r.location_id} | {r.role} | {r.archive_name or '-'} "
            f"| {lat} | {lon} | {distance} | {'yes' if r.name_match else 'no'} "
            f"| {', '.join(r.pollutants) or '-'} | {r.days_available}/{r.days_expected} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """Evaluate every candidate and write the table to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=ARCHIVE_URL)
    parser.add_argument("--lag-days", type=int, default=LAG_DAYS)
    args = parser.parse_args(argv)

    today = datetime.now(IST).date()
    reports: list[CandidateReport] = []
    with httpx.Client() as http:
        client = ArchiveClient(http, base_url=args.base_url)
        for slot in load_slots(CANDIDATES_FILE):
            reports.extend(
                rank(
                    [
                        evaluate(slot, location_id, role, client, today, lag_days=args.lag_days)
                        for location_id, role in candidate_roles(slot).items()
                    ]
                )
            )
    end = today - timedelta(days=args.lag_days)
    sys.stdout.write(f"Coverage: {COVERAGE_DAYS} days ending {end} (today {today} IST).\n\n")
    sys.stdout.write(render(reports))


if __name__ == "__main__":
    main()
