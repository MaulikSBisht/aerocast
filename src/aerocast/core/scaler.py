"""The min-max scaler published with the model (``scaler.json``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from aerocast.api.errors import ModelLoadError

SCALER_FILE = "scaler.json"


@dataclass(frozen=True)
class Scaler:
    """Min-max scaler published with the model.

    The upstream design note describes this as mean/std, but the artifact is
    min-max and ``dataset_info.json`` states the output is inverted with
    ``aqi_min``/``aqi_max``. The artifact is what the weights were trained
    against, so it wins.
    """

    feat_min: npt.NDArray[np.float32]
    feat_max: npt.NDArray[np.float32]
    aqi_min: float
    aqi_max: float
    features: tuple[str, ...]
    aqi_idx: int


def _require(raw: dict[str, Any], key: str) -> Any:
    """Fetch a required key, naming the file when it is absent."""
    if key not in raw:
        raise ModelLoadError(f"{SCALER_FILE} is missing required key {key!r}")
    return raw[key]


def build_scaler(raw: dict[str, Any], *, n_features: int) -> Scaler:
    """Validate and build the scaler from ``scaler.json``'s contents.

    Args:
        raw: The parsed file.
        n_features: Feature channels the model has.

    Returns:
        The scaler.

    Raises:
        ModelLoadError: if a key is missing or a length disagrees with the model.
    """
    feat_min = np.asarray(_require(raw, "feat_min"), dtype=np.float32)
    feat_max = np.asarray(_require(raw, "feat_max"), dtype=np.float32)
    features = tuple(str(name) for name in _require(raw, "features"))
    aqi_idx = int(_require(raw, "aqi_idx"))
    aqi_min = float(_require(raw, "aqi_min"))
    aqi_max = float(_require(raw, "aqi_max"))

    for name, array in (("feat_min", feat_min), ("feat_max", feat_max)):
        if array.shape != (n_features,):
            raise ModelLoadError(
                f"scaler {name} has {array.shape[0]} entries but the model has "
                f"{n_features} feature channels"
            )
    if len(features) != n_features:
        raise ModelLoadError(
            f"scaler lists {len(features)} feature names but the model has "
            f"{n_features} feature channels"
        )
    if not 0 <= aqi_idx < n_features:
        raise ModelLoadError(f"scaler aqi_idx {aqi_idx} is outside 0..{n_features - 1}")
    if aqi_max <= aqi_min:
        raise ModelLoadError(f"scaler aqi_max {aqi_max} must exceed aqi_min {aqi_min}")
    if bool(np.any(feat_max <= feat_min)):
        raise ModelLoadError("scaler feat_max must exceed feat_min for every feature")

    return Scaler(
        feat_min=feat_min,
        feat_max=feat_max,
        aqi_min=aqi_min,
        aqi_max=aqi_max,
        features=features,
        aqi_idx=aqi_idx,
    )
