"""The drift baseline shipped with the model: ``baseline_stats.json`` (PLAN.md 6.3).

Per-feature mean, population standard deviation and histogram of the training
split, in the min-max normalised input space, plus the artifact's own
``drift_check`` thresholds. The thresholds are read from the file rather than
hard-coded, so a new model version brings its own (decision D3).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from aerocast.api.errors import ModelLoadError

BASELINE_FILE = "baseline_stats.json"


@dataclass(frozen=True)
class FeatureBaseline:
    """One feature's training distribution."""

    feature: str
    mean: float
    std: float
    bin_edges: tuple[float, ...]
    frequencies: tuple[float, ...]


@dataclass(frozen=True)
class DriftBaseline:
    """Every feature's training distribution and the drift thresholds."""

    per_feature: tuple[FeatureBaseline, ...]
    z_max: float
    psi_max: float


def _feature(entry: dict[str, Any]) -> FeatureBaseline:
    """Parse and check one ``per_feature`` entry."""
    name = str(entry["feature"])
    histogram = entry["histogram"]
    edges = tuple(float(edge) for edge in histogram["bin_edges"])
    shares = tuple(float(share) for share in histogram["frequencies"])
    std = float(entry["std"])
    if len(edges) != len(shares) + 1 or any(b <= a for a, b in pairwise(edges)):
        raise ModelLoadError(f"{BASELINE_FILE}: {name} histogram has malformed bin edges")
    if any(share < 0 for share in shares) or sum(shares) <= 0:
        raise ModelLoadError(f"{BASELINE_FILE}: {name} histogram has invalid frequencies")
    if not math.isfinite(std) or std <= 0:
        raise ModelLoadError(f"{BASELINE_FILE}: {name} std must be positive, got {std}")
    return FeatureBaseline(
        feature=name, mean=float(entry["mean"]), std=std, bin_edges=edges, frequencies=shares
    )


def load_baseline(path: Path, *, feature_order: Sequence[str]) -> DriftBaseline:
    """Load and check the drift baseline.

    Args:
        path: The ``baseline_stats.json`` file.
        feature_order: The scaler's feature order, which the baseline must match.

    Returns:
        The parsed baseline.

    Raises:
        ModelLoadError: the file is unreadable, lacks ``drift_check``, lists
            features in another order, or has a malformed feature entry.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelLoadError(f"could not read {BASELINE_FILE}: {exc}") from exc

    if "drift_check" not in raw:
        raise ModelLoadError(f"{BASELINE_FILE} has no drift_check thresholds")
    try:
        per_feature = tuple(_feature(entry) for entry in raw["per_feature"])
        z_max = float(raw["drift_check"]["single_window"]["warn_above"])
        psi_max = float(raw["drift_check"]["aggregate"]["warn_above"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelLoadError(f"{BASELINE_FILE} is missing a field: {exc}") from exc

    names = tuple(entry.feature for entry in per_feature)
    if names != tuple(feature_order) or tuple(raw.get("features", ())) != names:
        raise ModelLoadError(
            f"{BASELINE_FILE} feature order {list(names)} does not match the scaler's "
            f"{list(feature_order)}"
        )
    return DriftBaseline(per_feature=per_feature, z_max=z_max, psi_max=psi_max)
