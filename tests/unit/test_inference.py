"""Tier 1 unit tests for inference and denormalisation.

Runs the committed dummy model. No network, no database.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aerocast.api.errors import ValidationFailedError
from aerocast.core.inference import denormalize_aqi, run_inference
from aerocast.core.registry import ModelRegistry, load_registry

FIXTURE_BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return load_registry(FIXTURE_BUNDLE, version="dummy-1.0.0")


@pytest.fixture
def window() -> np.ndarray:
    rng = np.random.default_rng(3)
    return rng.uniform(0.0, 1.0, size=(1, 30, 10, 7)).astype(np.float32)


# --------------------------------------------------------------------------
# denormalisation
# --------------------------------------------------------------------------


def test_denormalize_maps_zero_to_the_training_minimum(registry: ModelRegistry) -> None:
    result = denormalize_aqi(np.zeros((1, 7, 10), dtype=np.float32), registry.scaler)

    assert float(result.min()) == pytest.approx(registry.scaler.aqi_min)


def test_denormalize_maps_one_to_the_training_maximum(registry: ModelRegistry) -> None:
    result = denormalize_aqi(np.ones((1, 7, 10), dtype=np.float32), registry.scaler)

    assert float(result.max()) == pytest.approx(registry.scaler.aqi_max)


def test_denormalize_is_linear_between_the_bounds(registry: ModelRegistry) -> None:
    scaler = registry.scaler
    midpoint = (scaler.aqi_min + scaler.aqi_max) / 2.0

    result = denormalize_aqi(np.full((1, 7, 10), 0.5, dtype=np.float32), scaler)

    assert float(result.mean()) == pytest.approx(midpoint, rel=1e-5)


def test_denormalize_never_returns_a_negative_aqi(registry: ModelRegistry) -> None:
    # AQI has no negative range, and a negative value has no CPCB band.
    result = denormalize_aqi(np.full((1, 7, 10), -2.0, dtype=np.float32), registry.scaler)

    assert float(result.min()) >= 0.0


# --------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------


def test_run_inference_returns_one_row_per_horizon_day_and_station(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    result = run_inference(registry, window)

    assert result.predictions.shape == (7, 10)


def test_run_inference_labels_every_station_in_model_order(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    result = run_inference(registry, window)

    assert [station.station_id for station in result.stations] == list(range(10))
    assert [station.station_name for station in result.stations] == list(
        registry.metadata.station_order
    )


def test_run_inference_returns_a_point_per_horizon_day(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    result = run_inference(registry, window)

    first = result.stations[0]
    assert [point.horizon_day for point in first.points] == [1, 2, 3, 4, 5, 6, 7]


def test_run_inference_assigns_a_cpcb_band_to_every_point(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    result = run_inference(registry, window)

    bands = {point.aqi_band for station in result.stations for point in station.points}
    assert bands
    assert all(isinstance(band, str) and band for band in bands)


def test_run_inference_values_are_in_the_scaler_range(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    result = run_inference(registry, window)

    assert float(result.predictions.min()) >= 0.0
    assert float(result.predictions.max()) <= registry.scaler.aqi_max


def test_run_inference_reports_a_positive_duration(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    result = run_inference(registry, window)

    assert result.inference_ms > 0.0


def test_run_inference_is_deterministic_for_the_same_input(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    first = run_inference(registry, window)
    second = run_inference(registry, window)

    assert np.array_equal(first.predictions, second.predictions)


def test_run_inference_uses_the_adjacency(registry: ModelRegistry, window: np.ndarray) -> None:
    # A silently ignored adjacency would make a wrong A0 undetectable.
    baseline = run_inference(registry, window)
    altered = run_inference(registry, window, adjacency=registry.adjacency * 0.1)

    assert not np.allclose(baseline.predictions, altered.predictions)


def test_run_inference_rejects_a_wrongly_shaped_window(registry: ModelRegistry) -> None:
    with pytest.raises(ValidationFailedError, match="shape"):
        run_inference(registry, np.zeros((1, 10, 10, 7), dtype=np.float32))


def test_run_inference_rejects_a_non_finite_window(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    window[0, 0, 0, 0] = np.nan

    with pytest.raises(ValidationFailedError, match="finite"):
        run_inference(registry, window)


def test_run_inference_rejects_a_wrongly_shaped_adjacency(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    with pytest.raises(ValidationFailedError, match="adjacency"):
        run_inference(registry, window, adjacency=np.eye(5, dtype=np.float32))


def test_run_inference_rejects_a_non_finite_adjacency(
    registry: ModelRegistry, window: np.ndarray
) -> None:
    broken = registry.adjacency.copy()
    broken[0, 0] = np.nan

    with pytest.raises(ValidationFailedError, match="finite"):
        run_inference(registry, window, adjacency=broken)
