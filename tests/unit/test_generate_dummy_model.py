"""Tier 1 unit tests for the dummy-model generator.

CI has no access to the real release at test time, so the served path is
exercised against a randomly initialised stand-in with the same signature.
The generator must be deterministic, or the committed fixture drifts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from generate_dummy_model import ARTIFACT_NAMES, DUMMY_VERSION, MANIFEST_NAME, build_bundle


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    destination = tmp_path_factory.mktemp("bundle")
    build_bundle(destination, seed=7)
    return destination


def test_build_bundle_writes_every_artifact_the_real_release_has(bundle: Path) -> None:
    assert {path.name for path in bundle.iterdir()} == {*ARTIFACT_NAMES, MANIFEST_NAME}


def test_build_bundle_writes_a_self_describing_manifest(bundle: Path) -> None:
    manifest = json.loads((bundle / MANIFEST_NAME).read_text(encoding="utf-8"))

    assert manifest["model_version"] == DUMMY_VERSION
    assert set(manifest["artifacts"]) == set(ARTIFACT_NAMES)


def test_build_bundle_manifest_checksums_match_the_written_files(bundle: Path) -> None:
    import hashlib

    manifest = json.loads((bundle / MANIFEST_NAME).read_text(encoding="utf-8"))

    for name, expected in manifest["artifacts"].items():
        assert hashlib.sha256((bundle / name).read_bytes()).hexdigest() == expected, name


def test_build_bundle_is_deterministic_for_a_given_seed(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    build_bundle(first, seed=7)
    build_bundle(second, seed=7)

    for name in (*ARTIFACT_NAMES, MANIFEST_NAME):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_build_bundle_differs_between_seeds(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    build_bundle(first, seed=1)
    build_bundle(second, seed=2)

    assert (first / "aqi_model.onnx").read_bytes() != (second / "aqi_model.onnx").read_bytes()


def test_dummy_model_has_the_real_input_and_output_signature(bundle: Path) -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(bundle / "aqi_model.onnx"), providers=["CPUExecutionProvider"]
    )

    assert [(i.name, i.shape) for i in session.get_inputs()] == [
        ("x", [1, 30, 10, 7]),
        ("A0", [10, 10]),
    ]
    assert [(o.name, o.shape) for o in session.get_outputs()] == [("aqi", [1, 7, 10])]


def test_dummy_model_output_is_in_normalised_range(bundle: Path) -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(bundle / "aqi_model.onnx"), providers=["CPUExecutionProvider"]
    )
    fixture = np.load(bundle / "parity_fixture.npz")

    output = session.run(["aqi"], {"x": fixture["x"], "A0": fixture["A0"]})[0]

    assert output.shape == (1, 7, 10)
    assert float(output.min()) >= 0.0
    assert float(output.max()) <= 1.0


def test_dummy_parity_fixture_reproduces_through_onnxruntime(bundle: Path) -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(bundle / "aqi_model.onnx"), providers=["CPUExecutionProvider"]
    )
    fixture = np.load(bundle / "parity_fixture.npz")

    output = session.run(["aqi"], {"x": fixture["x"], "A0": fixture["A0"]})[0]

    assert np.allclose(output, fixture["y_ref"], atol=1e-4)


def test_dummy_scaler_matches_the_real_scaler_schema(bundle: Path) -> None:
    scaler = json.loads((bundle / "scaler.json").read_text(encoding="utf-8"))

    assert set(scaler) == {"feat_min", "feat_max", "aqi_min", "aqi_max", "features", "aqi_idx"}
    assert len(scaler["feat_min"]) == 7
    assert len(scaler["feat_max"]) == 7
    assert scaler["aqi_idx"] == 6


def test_dummy_dataset_info_matches_the_real_schema(bundle: Path) -> None:
    info = json.loads((bundle / "dataset_info.json").read_text(encoding="utf-8"))

    assert info["n_stations"] == 10
    assert info["n_features"] == 7
    assert info["window"] == 30
    assert info["horizon"] == 7
    assert len(info["station_order"]) == 10
    assert info["bundle"]["onnx_opset"] == 17


def test_dummy_adjacency_has_the_real_shape_and_dtype(bundle: Path) -> None:
    adjacency = np.load(bundle / "A0_static.npy")

    assert adjacency.shape == (10, 10)
    assert adjacency.dtype == np.float32


def test_dummy_baseline_stats_has_one_entry_per_feature(bundle: Path) -> None:
    stats = json.loads((bundle / "baseline_stats.json").read_text(encoding="utf-8"))

    assert len(stats["per_feature"]) == 7
    assert stats["per_feature"][0]["histogram"]["n_bins"] == 10
