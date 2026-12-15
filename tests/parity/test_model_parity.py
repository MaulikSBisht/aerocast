"""Tier 3: model parity.

Asserts the served ONNX output reproduces the reference stored alongside the
weights, within ``atol=1e-4``. This is the test that catches a bad export, a
wrong adjacency or a mismatched scaler.

By default it runs against the committed dummy bundle, which is what CI has.
Set ``AEROCAST_PARITY_BUNDLE`` to a fetched release directory to run the same
assertions against the real artifact, as the separate CI job does.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from aerocast.core.inference import denormalize_aqi, run_inference
from aerocast.core.registry import ModelRegistry, load_registry, read_pinned_version

pytestmark = pytest.mark.parity

DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"
BUNDLE = Path(os.environ.get("AEROCAST_PARITY_BUNDLE", str(DEFAULT_BUNDLE)))

PARITY_ATOL = 1e-4


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return load_registry(BUNDLE, version=read_pinned_version(BUNDLE / "manifest.json"))


@pytest.fixture(scope="module")
def fixture() -> dict[str, np.ndarray]:
    with np.load(BUNDLE / "parity_fixture.npz") as archive:
        return {name: archive[name] for name in archive.files}


def test_parity_fixture_has_the_model_input_shape(
    fixture: dict[str, np.ndarray], registry: ModelRegistry
) -> None:
    schema = registry.metadata.input_schema

    assert fixture["x"].shape == schema.input_shape_x
    assert fixture["A0"].shape == schema.input_shape_a0
    assert fixture["y_ref"].shape == schema.output_shape


def test_served_model_reproduces_the_reference_output(
    fixture: dict[str, np.ndarray], registry: ModelRegistry
) -> None:
    schema = registry.metadata.input_schema

    output = registry.session.run(
        list(schema.output_names),
        {schema.input_names[0]: fixture["x"], schema.input_names[1]: fixture["A0"]},
    )[0]

    assert np.allclose(output, fixture["y_ref"], atol=PARITY_ATOL), (
        f"max abs difference {float(np.abs(output - fixture['y_ref']).max())} "
        f"exceeds atol={PARITY_ATOL}"
    )


def test_bundled_adjacency_matches_the_fixture_adjacency(
    fixture: dict[str, np.ndarray], registry: ModelRegistry
) -> None:
    # The fixture carries the adjacency it was generated with. If the bundled
    # A0 has drifted from it, every forecast is subtly wrong.
    assert np.allclose(registry.adjacency, fixture["A0"], atol=PARITY_ATOL)


def test_inference_path_reproduces_the_reference(
    fixture: dict[str, np.ndarray], registry: ModelRegistry
) -> None:
    # Parity through the code that actually serves, not just the raw session:
    # this covers denormalisation and the output reshape as well as the graph.
    expected = denormalize_aqi(fixture["y_ref"][0], registry.scaler)

    result = run_inference(registry, fixture["x"])

    assert np.allclose(result.predictions, expected, atol=PARITY_ATOL)


def test_denormalized_predictions_are_within_the_published_aqi_range(
    fixture: dict[str, np.ndarray], registry: ModelRegistry
) -> None:
    result = run_inference(registry, fixture["x"])

    assert float(result.predictions.min()) >= 0.0
    assert float(result.predictions.max()) <= registry.scaler.aqi_max


def test_every_predicted_value_receives_a_band(
    fixture: dict[str, np.ndarray], registry: ModelRegistry
) -> None:
    result = run_inference(registry, fixture["x"])

    points = [point for station in result.stations for point in station.points]
    assert len(points) == registry.metadata.horizon * registry.metadata.n_stations
    assert all(point.aqi_band for point in points)


def test_model_checksum_matches_the_pinned_manifest(registry: ModelRegistry) -> None:
    # Guards against serving a model that is not the one the manifest pins.
    import json

    manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))

    assert registry.metadata.checksum == manifest["artifacts"]["aqi_model.onnx"]
