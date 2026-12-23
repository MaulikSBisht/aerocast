"""Tier 1 tests for unit resolution, against the evidence in docs/data/unit_rules.md.

The archive's ``ppb`` label on CO, NO2 and SO2 (2025-02 to 2026-12-07) is wrong:
every station switched back to ``µg/m³`` on 2026-12-08 with no step in the
values. CO ``ppb`` values are mg/m³; NO2 and SO2 ``ppb`` values are µg/m³.
"""

from __future__ import annotations

import pytest

from aerocast.core.units import Resolved, resolve

UGM3 = "\u00b5g/m\u00b3"


@pytest.mark.parametrize("pollutant", ["pm25", "pm10"])
def test_units_particulates_ugm3_pass_through(pollutant: str) -> None:
    assert resolve(pollutant, 41.5, UGM3) == Resolved(41.5, "pm_ugm3")


@pytest.mark.parametrize("pollutant", ["no2", "so2", "o3"])
def test_units_gases_ugm3_pass_through(pollutant: str) -> None:
    assert resolve(pollutant, 41.5, UGM3) == Resolved(41.5, "gas_ugm3")


def test_units_greek_mu_is_treated_as_micro_sign() -> None:
    assert resolve("pm25", 41.5, "\u03bcg/m\u00b3") == Resolved(41.5, "pm_ugm3")


def test_units_co_ugm3_divided_by_1000() -> None:
    # Rohini 2026-12-08: CO median 1,185 ug/m3.
    assert resolve("co", 1185.0, UGM3) == Resolved(pytest.approx(1.185), "co_ugm3")


def test_units_co_ppb_label_small_values_are_mgm3() -> None:
    # Rohini 2026-12-07, the day before the switch: CO median 1.05 under "ppb".
    assert resolve("co", 1.05, "ppb") == Resolved(1.05, "co_ppb_mislabel")


@pytest.mark.parametrize("pollutant", ["no2", "so2"])
def test_units_no2_ppb_rule_matches_archive_evidence(pollutant: str) -> None:
    # Sector-1 NO2: 92.2 "ppb" on 2026-12-07, 95.7 ug/m3 on 2026-12-08. A true
    # ppb conversion would have given about 173, so the value is kept as is.
    assert resolve(pollutant, 92.2, "ppb") == Resolved(92.2, "gas_ppb_mislabel")


@pytest.mark.parametrize(
    ("pollutant", "value", "label"),
    [
        ("co", 1185.0, "ppb"),  # ug/m3-sized value under the mislabelled ppb rule
        ("co", 0.5, UGM3),  # mg/m3-sized value under the ug/m3 label
        ("co", 0.0, UGM3),
        ("pm25", -3.0, UGM3),  # negative sentinel
        ("pm10", 2500.0, UGM3),
        ("no2", 1500.0, UGM3),
        ("o3", 10.0, "ppb"),  # O3 has never been labelled ppb
        ("pm25", 10.0, "ppb"),
        ("no2", 10.0, "ppm"),
        ("no2", 10.0, ""),
        ("temperature", 20.0, "c"),
        ("no2", float("nan"), UGM3),
    ],
)
def test_units_value_outside_every_band_is_unresolved(
    pollutant: str, value: float, label: str
) -> None:
    assert resolve(pollutant, value, label) == Resolved(None, "unresolved")


def test_units_band_edges_are_inclusive() -> None:
    assert resolve("co", 10.0, UGM3).rule_id == "co_ugm3"
    assert resolve("co", 60_000.0, UGM3).rule_id == "co_ugm3"
    assert resolve("co", 0.0, "ppb").rule_id == "co_ppb_mislabel"
    assert resolve("co", 60.0, "ppb").rule_id == "co_ppb_mislabel"
    assert resolve("pm10", 2000.0, UGM3).rule_id == "pm_ugm3"
    assert resolve("so2", 0.0, "ppb").rule_id == "gas_ppb_mislabel"


def test_units_co_ppb_zero_is_kept_as_training_did() -> None:
    # Training's CO bound is 0-50 inclusive, so it kept zero readings. Checked on
    # 2025-02-19 to 28 (PLAN.md 4.4c): dropping them moved daily CO up to 68%.
    assert resolve("co", 0.0, "ppb") == Resolved(0.0, "co_ppb_mislabel")


def test_units_co_ppb_negative_is_unresolved() -> None:
    assert resolve("co", -1.22, "ppb") == Resolved(None, "unresolved")


def test_units_mixed_labels_within_one_day_resolved_per_reading() -> None:
    # A day that straddles a label switch keeps every reading on its own rule.
    readings = [("co", 1.1, "ppb"), ("co", 1240.0, UGM3), ("co", 1240.0, "ppb")]

    resolved = [resolve(pollutant, value, label) for pollutant, value, label in readings]

    assert [r.rule_id for r in resolved] == ["co_ppb_mislabel", "co_ugm3", "unresolved"]
    assert resolved[0].value == pytest.approx(1.1)
    assert resolved[1].value == pytest.approx(1.24)
    assert resolved[2].value is None
