"""Tier 1 tests for the known limitations /model-info lists (spec §15, PLAN.md R7)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from aerocast.core.known_limitations import (
    DEFAULT_PATH,
    get_known_limitations,
    load_known_limitations,
)

SPEC = Path(__file__).resolve().parents[2] / "docs" / "specs" / "2026-09-13-aerocast-design.md"


def _spec_titles() -> list[str]:
    text = SPEC.read_text(encoding="utf-8")
    section = text.split("## 15. Known limitations", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"^- \*\*(.+?)\.\*\*", section, flags=re.MULTILINE)


def test_known_limitations_mirror_spec_section_15_in_order() -> None:
    titles = [item.title for item in load_known_limitations()]

    assert titles == _spec_titles()
    assert len(titles) == 6


def test_known_limitations_have_unique_snake_case_codes_and_text() -> None:
    items = load_known_limitations()
    codes = [item.code for item in items]

    assert len(set(codes)) == len(codes)
    assert all(re.fullmatch(r"[a-z][a-z0-9_]*", code) for code in codes)
    assert all(item.text.strip() for item in items)


def test_known_limitations_reject_unknown_fields(tmp_path: Path) -> None:
    raw = json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))
    raw["limitations"][0]["severity"] = "high"
    path = tmp_path / "known_limitations.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_known_limitations(path)


def test_get_known_limitations_is_loaded_once() -> None:
    assert get_known_limitations() is get_known_limitations()
