"""Tier 1 tests for the training fill table (PLAN.md R5, serving-fidelity.md §6b)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from aerocast.core.training_fill import (
    DEFAULT_PATH,
    FEATURES,
    TrainingFill,
    get_training_fill,
    load_training_fill,
)

SLOTS = (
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
)


@pytest.fixture(scope="module")
def committed() -> TrainingFill:
    return load_training_fill(DEFAULT_PATH)


def _days() -> list[str]:
    return [
        date.fromordinal(date(2024, 1, 1).toordinal() + n).strftime("%m-%d") for n in range(366)
    ]


def _write(tmp_path: Path, fill: dict[str, dict[str, dict[str, float]]]) -> Path:
    path = tmp_path / "fill.json"
    path.write_text(json.dumps({"source": "test", "fill": fill}), encoding="utf-8")
    return path


def _table(value: float = 1.0) -> dict[str, dict[str, dict[str, float]]]:
    return {slot: {f: dict.fromkeys(_days(), value) for f in FEATURES} for slot in SLOTS}


def test_training_fill_schema_has_ten_stations_seven_features_366_days(
    committed: TrainingFill,
) -> None:
    assert committed.slots == SLOTS
    assert FEATURES == ("pm25", "pm10", "no2", "so2", "o3", "co", "aqi")
    for slot in SLOTS:
        for feature in FEATURES:
            for day in _days():
                assert math.isfinite(committed.lookup(slot, feature, day))


def test_training_fill_lookup_by_calendar_day(tmp_path: Path) -> None:
    table = _table()
    table["rohini"]["pm25"]["03-01"] = 81.5
    fill = load_training_fill(_write(tmp_path, table))

    assert fill.value("rohini", "pm25", date(2026, 3, 1)) == 81.5
    assert fill.value("rohini", "pm25", date(2031, 3, 1)) == 81.5
    assert fill.value("rohini", "pm25", date(2026, 2, 28)) == 1.0


def test_training_fill_feb29_uses_2024_value(tmp_path: Path) -> None:
    table = _table()
    table["wazirpur"]["co"]["02-29"] = 1.7
    fill = load_training_fill(_write(tmp_path, table))

    assert fill.value("wazirpur", "co", date(2028, 2, 29)) == 1.7


def test_training_fill_committed_values_match_extract_spot_checks(
    committed: TrainingFill,
) -> None:
    # Extract printed 2026-12-20: wazirpur CO min 0.8827, max 2.558; bawana CO median 0.
    wazirpur_co = [committed.lookup("wazirpur", "co", d) for d in _days()]
    assert min(wazirpur_co) == pytest.approx(0.8827, abs=1e-4)
    assert max(wazirpur_co) == pytest.approx(2.558, abs=1e-3)
    assert sorted(committed.lookup("bawana", "co", d) for d in _days())[183] == 0.0


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda t: t.pop("loni"), id="missing-slot"),
        pytest.param(lambda t: t.__setitem__("vasundhra", t["loni"]), id="extra-slot"),
        pytest.param(lambda t: t["loni"].pop("o3"), id="missing-feature"),
        pytest.param(lambda t: t["loni"]["o3"].pop("02-29"), id="missing-day"),
        pytest.param(lambda t: t["loni"]["o3"].__setitem__("02-30", 1.0), id="bad-day"),
        pytest.param(lambda t: t["loni"]["o3"].__setitem__("05-05", float("nan")), id="nan"),
        pytest.param(lambda t: t["loni"]["o3"].__setitem__("05-05", -1.0), id="negative"),
    ],
)
def test_training_fill_malformed_table_raises(
    tmp_path: Path, mutate: Callable[[dict[str, dict[str, dict[str, float]]]], object]
) -> None:
    table = _table()
    mutate(table)

    with pytest.raises(ValidationError):
        load_training_fill(_write(tmp_path, table))


def test_training_fill_unknown_slot_raises_key_error(committed: TrainingFill) -> None:
    with pytest.raises(KeyError):
        committed.value("vasundhra", "pm25", date(2026, 1, 1))


def test_get_training_fill_is_loaded_once() -> None:
    assert get_training_fill() is get_training_fill()
    assert get_training_fill().slots == SLOTS
