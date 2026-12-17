"""Tier 1 tests for unit conversion into the units the model was trained in.

Gas factors at 25 degC and 1 atm: ug/m3 = ppb * molar_mass / 24.45.
"""

from __future__ import annotations

import pytest

from aerocast.api.errors import ValidationFailedError
from aerocast.core.units import to_model_units

UGM3 = "\u00b5g/m\u00b3"


@pytest.mark.parametrize("parameter", ["pm25", "pm10", "no2", "so2", "o3"])
def test_units_ugm3_passes_through(parameter: str) -> None:
    assert to_model_units(parameter, 41.5, UGM3) == 41.5


def test_units_greek_mu_is_treated_as_micro_sign() -> None:
    assert to_model_units("pm25", 41.5, "\u03bcg/m\u00b3") == 41.5


def test_units_co_ugm3_to_mgm3() -> None:
    assert to_model_units("co", 2300.0, UGM3) == pytest.approx(2.3)


@pytest.mark.parametrize(
    ("parameter", "expected"),
    [
        ("no2", 10 * 46.0055 / 24.45),
        ("so2", 10 * 64.066 / 24.45),
        ("o3", 10 * 47.998 / 24.45),
    ],
)
def test_units_ppb_to_ugm3_uses_25c_factors(parameter: str, expected: float) -> None:
    assert to_model_units(parameter, 10.0, "ppb") == pytest.approx(expected)


def test_units_ppm_co_to_mgm3() -> None:
    assert to_model_units("co", 2.0, "ppm") == pytest.approx(2.0 * 28.01 / 24.45)


def test_units_ppb_co_to_mgm3() -> None:
    assert to_model_units("co", 2000.0, "ppb") == pytest.approx(2.0 * 28.01 / 24.45)


@pytest.mark.parametrize(
    ("parameter", "unit"),
    [("pm25", "ppb"), ("no2", "mg"), ("temperature", UGM3), ("no2", "")],
)
def test_units_unknown_unit_raises(parameter: str, unit: str) -> None:
    with pytest.raises(ValidationFailedError):
        to_model_units(parameter, 1.0, unit)
