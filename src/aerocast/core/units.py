"""Resolve archive readings into the units the model was trained in.

The model expects CO in mg/m3 and every other pollutant in ug/m3. The archive's
unit labels can't be taken at face value: from 2025-02 it labels CO, NO2 and
SO2 as ``ppb``, but every station switched back to ``ug/m3`` on 2026-12-08 with
no step in the values, which shows CO ``ppb`` values are mg/m3 and NO2/SO2
``ppb`` values are ug/m3. The evidence is in ``docs/data/unit_rules.md``.

Each (pollutant, label) pair has one rule and a magnitude band for the raw
value. A reading that matches no rule, or falls outside its rule's band, is
unresolved: it is dropped, never guessed, because a silently wrong scale still
produces a confident forecast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

RuleId = Literal[
    "pm_ugm3", "gas_ugm3", "gas_ppb_mislabel", "co_ugm3", "co_ppb_mislabel", "unresolved"
]

_MICRO_SIGN = "\u00b5"
_GREEK_MU = "\u03bc"
_UGM3 = f"{_MICRO_SIGN}g/m\u00b3"


@dataclass(frozen=True)
class _Rule:
    rule_id: RuleId
    low: float
    high: float
    divisor: float


# (pollutant, label) -> rule. Bands are inclusive, on the raw value.
# See docs/data/unit_rules.md for the evidence behind each row.
_RULES: dict[tuple[str, str], _Rule] = {
    ("pm25", _UGM3): _Rule("pm_ugm3", 0.0, 2000.0, 1.0),
    ("pm10", _UGM3): _Rule("pm_ugm3", 0.0, 2000.0, 1.0),
    ("no2", _UGM3): _Rule("gas_ugm3", 0.0, 1000.0, 1.0),
    ("so2", _UGM3): _Rule("gas_ugm3", 0.0, 1000.0, 1.0),
    ("o3", _UGM3): _Rule("gas_ugm3", 0.0, 1000.0, 1.0),
    ("no2", "ppb"): _Rule("gas_ppb_mislabel", 0.0, 1000.0, 1.0),
    ("so2", "ppb"): _Rule("gas_ppb_mislabel", 0.0, 1000.0, 1.0),
    ("co", _UGM3): _Rule("co_ugm3", 10.0, 60_000.0, 1000.0),
    # Zero kept: training's CO bound is 0-50 inclusive (checked in PLAN.md 4.4c).
    ("co", "ppb"): _Rule("co_ppb_mislabel", 0.0, 60.0, 1.0),
}


@dataclass(frozen=True)
class Resolved:
    """A reading in model units, or ``None`` when no rule accepts it."""

    value: float | None
    rule_id: RuleId


UNRESOLVED = Resolved(None, "unresolved")


def resolve(pollutant: str, value: float, label: str) -> Resolved:
    """Express one archive reading in the model's unit for that pollutant.

    Args:
        pollutant: One of pm25, pm10, no2, so2, o3, co.
        value: The value as the archive reports it.
        label: The archive's unit label for that reading.

    Returns:
        The value in mg/m3 for CO and ug/m3 otherwise, with the ID of the rule
        that applied; or ``UNRESOLVED`` when the label is unknown for the
        pollutant or the value is outside the rule's band. Never raises.
    """
    rule = _RULES.get((pollutant, label.strip().replace(_GREEK_MU, _MICRO_SIGN)))
    if rule is None or not math.isfinite(value) or not rule.low <= value <= rule.high:
        return UNRESOLVED
    return Resolved(value / rule.divisor, rule.rule_id)
