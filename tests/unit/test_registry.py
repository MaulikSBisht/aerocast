"""Tier 1 unit tests for the model registry.

These load the committed dummy bundle from disk. No network, no database.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from aerocast.api.errors import ModelLoadError
from aerocast.core.registry import ModelRegistry, load_registry, read_pinned_version

FIXTURE_BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return load_registry(FIXTURE_BUNDLE, version="dummy-1.0.0")


@pytest.fixture
def bundle_copy(tmp_path: Path) -> Path:
    destination = tmp_path / "models"
    shutil.copytree(FIXTURE_BUNDLE, destination)
    return destination


def test_load_registry_reports_the_supplied_version(registry: ModelRegistry) -> None:
    assert registry.metadata.version == "dummy-1.0.0"


def test_load_registry_reports_the_sha256_of_the_served_model(registry: ModelRegistry) -> None:
    expected = hashlib.sha256((FIXTURE_BUNDLE / "aqi_model.onnx").read_bytes()).hexdigest()

    assert registry.metadata.checksum == expected


def test_load_registry_reports_the_opset_from_dataset_info(registry: ModelRegistry) -> None:
    assert registry.metadata.opset == 17


def test_load_registry_exposes_the_input_schema(registry: ModelRegistry) -> None:
    schema = registry.metadata.input_schema

    assert schema.input_names == ("x", "A0")
    assert schema.input_shape_x == (1, 30, 10, 7)
    assert schema.input_shape_a0 == (10, 10)
    assert schema.output_shape == (1, 7, 10)


def test_load_registry_exposes_the_dataset_dimensions(registry: ModelRegistry) -> None:
    metadata = registry.metadata

    assert metadata.n_stations == 10
    assert metadata.n_features == 7
    assert metadata.window == 30
    assert metadata.horizon == 7
    assert len(metadata.station_order) == 10


def test_load_registry_loads_the_adjacency_with_the_declared_shape(
    registry: ModelRegistry,
) -> None:
    assert registry.adjacency.shape == (10, 10)
    assert registry.adjacency.dtype == np.float32


def test_load_registry_loads_the_min_max_scaler(registry: ModelRegistry) -> None:
    scaler = registry.scaler

    assert scaler.feat_min.shape == (7,)
    assert scaler.feat_max.shape == (7,)
    assert scaler.aqi_idx == 6
    assert scaler.features[-1] == "aqi"
    assert scaler.aqi_max > scaler.aqi_min


def test_registry_session_runs_the_model(registry: ModelRegistry) -> None:
    window = np.zeros((1, 30, 10, 7), dtype=np.float32)

    output = registry.session.run(["aqi"], {"x": window, "A0": registry.adjacency})[0]

    assert output.shape == (1, 7, 10)


def test_load_registry_raises_when_the_directory_is_missing(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="not a directory"):
        load_registry(tmp_path / "absent", version="v1")


def test_load_registry_raises_when_an_artifact_is_missing(bundle_copy: Path) -> None:
    (bundle_copy / "scaler.json").unlink()

    with pytest.raises(ModelLoadError, match=re.escape("scaler.json")):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_the_model_file_is_corrupt(bundle_copy: Path) -> None:
    (bundle_copy / "aqi_model.onnx").write_bytes(b"not an onnx model")

    with pytest.raises(ModelLoadError, match="ONNX"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_the_scaler_is_malformed(bundle_copy: Path) -> None:
    (bundle_copy / "scaler.json").write_text(json.dumps({"feat_min": [1.0]}), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="scaler"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_the_adjacency_shape_disagrees_with_dataset_info(
    bundle_copy: Path,
) -> None:
    # A 9x9 adjacency against a 10-station model is a silently wrong forecast
    # if it is not caught at load time.
    np.save(bundle_copy / "A0_static.npy", np.eye(9, dtype=np.float32))

    with pytest.raises(ModelLoadError, match="adjacency"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_the_scaler_length_disagrees_with_n_features(
    bundle_copy: Path,
) -> None:
    scaler = json.loads((bundle_copy / "scaler.json").read_text(encoding="utf-8"))
    scaler["feat_min"] = scaler["feat_min"][:3]
    scaler["feat_max"] = scaler["feat_max"][:3]
    (bundle_copy / "scaler.json").write_text(json.dumps(scaler), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="feature"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_the_model_signature_disagrees_with_dataset_info(
    bundle_copy: Path,
) -> None:
    info = json.loads((bundle_copy / "dataset_info.json").read_text(encoding="utf-8"))
    info["bundle"]["input_shape_x"] = [1, 60, 10, 7]
    info["window"] = 60
    (bundle_copy / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="signature"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_dataset_info_is_not_json(bundle_copy: Path) -> None:
    (bundle_copy / "dataset_info.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(ModelLoadError, match="could not read"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_dataset_info_is_not_an_object(bundle_copy: Path) -> None:
    (bundle_copy / "dataset_info.json").write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ModelLoadError, match="JSON object"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_a_required_key_is_absent(bundle_copy: Path) -> None:
    info = json.loads((bundle_copy / "dataset_info.json").read_text(encoding="utf-8"))
    del info["n_stations"]
    (bundle_copy / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="n_stations"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_station_order_length_disagrees(bundle_copy: Path) -> None:
    info = json.loads((bundle_copy / "dataset_info.json").read_text(encoding="utf-8"))
    info["station_order"] = info["station_order"][:4]
    (bundle_copy / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="stations"):
        load_registry(bundle_copy, version="v1")


def _rewrite_scaler(bundle: Path, **changes: object) -> None:
    scaler = json.loads((bundle / "scaler.json").read_text(encoding="utf-8"))
    scaler.update(changes)
    (bundle / "scaler.json").write_text(json.dumps(scaler), encoding="utf-8")


def test_load_registry_raises_when_aqi_idx_is_out_of_range(bundle_copy: Path) -> None:
    _rewrite_scaler(bundle_copy, aqi_idx=99)

    with pytest.raises(ModelLoadError, match="aqi_idx"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_aqi_max_does_not_exceed_aqi_min(bundle_copy: Path) -> None:
    _rewrite_scaler(bundle_copy, aqi_min=500.0, aqi_max=500.0)

    with pytest.raises(ModelLoadError, match="aqi_max"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_a_feature_range_is_degenerate(bundle_copy: Path) -> None:
    # A zero-width range makes normalisation divide by zero.
    scaler = json.loads((bundle_copy / "scaler.json").read_text(encoding="utf-8"))
    scaler["feat_max"][0] = scaler["feat_min"][0]
    _rewrite_scaler(bundle_copy, feat_max=scaler["feat_max"])

    with pytest.raises(ModelLoadError, match="feat_max"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_the_scaler_names_too_few_features(bundle_copy: Path) -> None:
    _rewrite_scaler(bundle_copy, features=["pm25", "pm10"])

    with pytest.raises(ModelLoadError, match="feature names"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_an_input_name_is_unknown(bundle_copy: Path) -> None:
    info = json.loads((bundle_copy / "dataset_info.json").read_text(encoding="utf-8"))
    info["bundle"]["input_names"] = ["not_x", "A0"]
    (bundle_copy / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="no input named"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_the_output_name_is_unknown(bundle_copy: Path) -> None:
    info = json.loads((bundle_copy / "dataset_info.json").read_text(encoding="utf-8"))
    info["bundle"]["output_names"] = ["not_aqi"]
    (bundle_copy / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="no output named"):
        load_registry(bundle_copy, version="v1")


def test_load_registry_raises_when_the_output_shape_disagrees(bundle_copy: Path) -> None:
    info = json.loads((bundle_copy / "dataset_info.json").read_text(encoding="utf-8"))
    info["bundle"]["output_shape"] = [1, 14, 10]
    (bundle_copy / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="output"):
        load_registry(bundle_copy, version="v1")


def test_read_pinned_version_returns_the_manifest_version() -> None:
    assert read_pinned_version(FIXTURE_BUNDLE / "manifest.json") == "dummy-1.0.0"


def test_read_pinned_version_raises_when_the_manifest_is_absent(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="manifest not found"):
        read_pinned_version(tmp_path / "manifest.json")
