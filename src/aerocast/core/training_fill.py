"""The seasonal fill the v1 model was trained on, per station, feature and calendar day.

Training (``preprocess.py``) filled long gaps with the mean of the same calendar
day ±7 days over all other training years, falling back to the series mean. It
had no data in 2023 or 2024, so its 2024 values are that rule applied to every
training year: exactly the value it gives any later date. ``training_fill.json``
holds those 2024 values, extracted from the research repo's
``processed/features_matrix.csv`` on 2026-12-20. They reproduce all 2,100 inputs
of the parity fixture's first test window (2024-02-26 to 2024-03-26).

See ``docs/specs/serving-fidelity.md`` §5 and §6b for how serving uses it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

FEATURES: tuple[str, ...] = ("pm25", "pm10", "no2", "so2", "o3", "co", "aqi")
SLOTS: tuple[str, ...] = (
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
DEFAULT_PATH = Path(__file__).with_name("training_fill.json")

# Every calendar day, keyed as in the file: 2024 is a leap year, so 02-29 is included.
_CALENDAR_DAYS: tuple[str, ...] = tuple(
    (date(2024, 1, 1) + timedelta(days=n)).strftime("%m-%d") for n in range(366)
)


class _TrainingFillFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    fill: dict[str, dict[str, dict[str, float]]]

    @model_validator(mode="after")
    def _complete_and_plausible(self) -> Self:
        if tuple(self.fill) != SLOTS:
            raise ValueError(f"slots must be {SLOTS} in order, got {tuple(self.fill)}")
        for slot, features in self.fill.items():
            if tuple(features) != FEATURES:
                raise ValueError(f"{slot}: features must be {FEATURES}, got {tuple(features)}")
            for feature, days in features.items():
                if tuple(days) != _CALENDAR_DAYS:
                    raise ValueError(f"{slot}/{feature}: needs all 366 calendar days in order")
                bad = [d for d, v in days.items() if not math.isfinite(v) or v < 0]
                if bad:
                    raise ValueError(f"{slot}/{feature}: non-finite or negative on {bad[:3]}")
        return self


@dataclass(frozen=True)
class TrainingFill:
    """Read-only lookup of training's fill values."""

    source: str
    _values: Mapping[str, Mapping[str, Mapping[str, float]]]

    @property
    def slots(self) -> tuple[str, ...]:
        """Station slots in model order."""
        return tuple(self._values)

    def lookup(self, slot: str, feature: str, month_day: str) -> float:
        """Return the fill value for a ``MM-DD`` calendar day.

        Raises:
            KeyError: unknown slot, feature or calendar day.
        """
        return self._values[slot][feature][month_day]

    def value(self, slot: str, feature: str, day: date) -> float:
        """Return the fill value for the calendar day of ``day``, in any year.

        Args:
            slot: Station slot name, e.g. ``"rohini"``.
            feature: One of ``FEATURES``, in model units.
            day: The date to fill; only its month and day are used.

        Raises:
            KeyError: unknown slot or feature.
        """
        return self.lookup(slot, feature, day.strftime("%m-%d"))


def load_training_fill(path: Path = DEFAULT_PATH) -> TrainingFill:
    """Load and validate the training fill table.

    Args:
        path: JSON file with ``source`` and ``fill[slot][feature][MM-DD]``.

    Returns:
        The table, checked for 10 slots, 7 features and 366 finite,
        non-negative values each.

    Raises:
        pydantic.ValidationError: the file is malformed or incomplete.
        OSError: the file cannot be read.
    """
    parsed = _TrainingFillFile.model_validate_json(path.read_bytes())
    return TrainingFill(source=parsed.source, _values=parsed.fill)


@lru_cache(maxsize=1)
def get_training_fill() -> TrainingFill:
    """Return the committed table, loaded once per process.

    Raises:
        pydantic.ValidationError: the packaged file is malformed.
    """
    return load_training_fill()
