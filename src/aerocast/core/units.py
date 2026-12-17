"""Convert archive measurements into the units the model was trained in.

The model expects CO in mg/m3 and every other pollutant in ug/m3. Gas
conversions use the molar volume at 25 degC and 1 atm (24.45 L/mol).
An unrecognised unit raises: a silently wrong scale would still produce a
confident forecast.
"""

from __future__ import annotations

from aerocast.api.errors import ValidationFailedError

_MOLAR_VOLUME_L = 24.45
_MOLAR_MASS = {"no2": 46.0055, "so2": 64.066, "o3": 47.998, "co": 28.01}
_PARTICULATES = frozenset({"pm25", "pm10"})
_GREEK_MU = "\u03bc"
_MICRO_SIGN = "\u00b5"
_UGM3 = f"{_MICRO_SIGN}g/m\u00b3"
# Factor from a mixing-ratio unit to ppb.
_TO_PPB = {"ppb": 1.0, "ppm": 1000.0}


def to_model_units(parameter: str, value: float, unit: str) -> float:
    """Express one measurement in the model's unit for that pollutant.

    Args:
        parameter: One of pm25, pm10, no2, so2, o3, co.
        value: The measured value.
        unit: ug/m3, or ppb/ppm for gases.

    Returns:
        mg/m3 for CO, ug/m3 for everything else.

    Raises:
        ValidationFailedError: if the unit is unknown for the pollutant.
    """
    if parameter in _PARTICULATES or parameter in _MOLAR_MASS:
        if unit.replace(_GREEK_MU, _MICRO_SIGN) == _UGM3:
            return value / 1000.0 if parameter == "co" else value
        if unit in _TO_PPB and parameter in _MOLAR_MASS:
            ugm3 = value * _TO_PPB[unit] * _MOLAR_MASS[parameter] / _MOLAR_VOLUME_L
            return ugm3 / 1000.0 if parameter == "co" else ugm3

    raise ValidationFailedError(
        "unsupported unit for pollutant", detail={"parameter": parameter, "unit": unit}
    )
