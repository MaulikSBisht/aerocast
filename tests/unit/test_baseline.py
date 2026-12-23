"""Loading the drift baseline from ``baseline_stats.json`` (PLAN.md 6.3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from aerocast.core.baseline import load_baseline
from aerocast.core.registry import ModelLoadError, load_registry, read_pinned_version

ROOT = Path(__file__).resolve().parents[2]
DUMMY = ROOT / "tests" / "fixtures" / "dummy_model" / "baseline_stats.json"
REAL = ROOT / "models" / "baseline_stats.json"
FEATURES = ("pm25", "pm10", "no2", "so2", "o3", "co", "aqi")


def _write(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "baseline_stats.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _dummy() -> dict[str, Any]:
    return json.loads(DUMMY.read_text(encoding="utf-8"))


def test_load_baseline_reads_thresholds_and_features() -> None:
    baseline = load_baseline(DUMMY, feature_order=FEATURES)

    assert baseline.z_max == 3.0
    assert baseline.psi_max == 0.25
    assert tuple(f.feature for f in baseline.per_feature) == FEATURES
    assert len(baseline.per_feature[0].bin_edges) == 11


def test_registry_loads_baseline_and_rejects_feature_order_mismatch(tmp_path: Path) -> None:
    bundle = DUMMY.parent
    registry = load_registry(bundle, version=read_pinned_version(bundle / "manifest.json"))
    assert tuple(f.feature for f in registry.baseline.per_feature) == registry.scaler.features

    data = _dummy()
    data["features"] = list(reversed(data["features"]))
    data["per_feature"] = list(reversed(data["per_feature"]))
    with pytest.raises(ModelLoadError, match="feature order"):
        load_baseline(_write(tmp_path, data), feature_order=FEATURES)


def test_registry_rejects_baseline_without_drift_check(tmp_path: Path) -> None:
    data = _dummy()
    del data["drift_check"]

    with pytest.raises(ModelLoadError, match="drift_check"):
        load_baseline(_write(tmp_path, data), feature_order=FEATURES)


def test_baseline_rejects_malformed_histogram(tmp_path: Path) -> None:
    data = _dummy()
    data["per_feature"][2]["histogram"]["bin_edges"] = [0.0, 1.0]

    with pytest.raises(ModelLoadError, match="no2"):
        load_baseline(_write(tmp_path, data), feature_order=FEATURES)


def test_baseline_rejects_non_positive_std(tmp_path: Path) -> None:
    data = _dummy()
    data["per_feature"][0]["std"] = 0.0

    with pytest.raises(ModelLoadError, match="pm25"):
        load_baseline(_write(tmp_path, data), feature_order=FEATURES)


def _shape(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _shape(item) for key, item in value.items() if key != "note"}
    if isinstance(value, list):
        return [_shape(value[0])] if value and isinstance(value[0], dict) else "list"
    return type(value).__name__


@pytest.mark.skipif(not REAL.is_file(), reason="the real release is not downloaded here")
def test_dummy_and_real_baseline_share_schema() -> None:
    real = json.loads(REAL.read_text(encoding="utf-8"))
    dummy = _dummy()

    # The keys the loader reads; the real file also records training counts
    # (n_windows, n_observations_per_feature) a dummy does not have.
    assert {"features", "per_feature", "drift_check"} <= set(dummy) & set(real)
    assert _shape(dummy["per_feature"]) == _shape(real["per_feature"])
    assert _shape(dummy["drift_check"]) == _shape(real["drift_check"])
