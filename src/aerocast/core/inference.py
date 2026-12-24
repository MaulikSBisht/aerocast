"""Run the model and turn its output into labelled, banded AQI values.

The graph emits min-max normalised AQI, which is inverted here with the
``aqi_min``/``aqi_max`` published alongside the weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import numpy.typing as npt

from aerocast.api.errors import ValidationFailedError
from aerocast.core.aqi import band_for
from aerocast.core.registry import ModelRegistry
from aerocast.core.scaler import Scaler
from aerocast.monitor.logging import get_logger
from aerocast.monitor.metrics import INFERENCE_DURATION

_logger = get_logger(__name__)


@dataclass(frozen=True)
class ForecastPoint:
    """One predicted day for one station."""

    horizon_day: int
    predicted_aqi: float
    aqi_band: str


@dataclass(frozen=True)
class StationForecast:
    """A station's full horizon."""

    station_id: int
    station_name: str
    points: tuple[ForecastPoint, ...]


@dataclass(frozen=True)
class InferenceResult:
    """A complete forecast: the raw grid, labelled stations, and timing."""

    predictions: npt.NDArray[np.float32]
    stations: tuple[StationForecast, ...]
    inference_ms: float


def denormalize_aqi(
    normalized: npt.NDArray[np.floating], scaler: Scaler
) -> npt.NDArray[np.float32]:
    """Invert the min-max normalisation the model was trained with.

    Args:
        normalized: Model output in normalised units.
        scaler: The scaler published with the model.

    Returns:
        AQI values, floored at zero because AQI has no negative range and a
        negative value has no CPCB band.
    """
    span = scaler.aqi_max - scaler.aqi_min
    values = normalized.astype(np.float32) * span + scaler.aqi_min
    floored: npt.NDArray[np.float32] = np.maximum(values, 0.0).astype(np.float32)
    return floored


def _validate_window(
    window: npt.NDArray[np.floating], registry: ModelRegistry
) -> npt.NDArray[np.float32]:
    """Check the window against the graph's declared input.

    Raises:
        ValidationFailedError: if the shape is wrong or a value is not finite.
    """
    expected = registry.metadata.input_schema.input_shape_x
    if window.shape != expected:
        raise ValidationFailedError(
            f"window has shape {tuple(window.shape)}, expected {expected}",
            detail={"expected_shape": list(expected), "actual_shape": list(window.shape)},
        )
    if not bool(np.isfinite(window).all()):
        offender = int(np.argmin(np.isfinite(window)))
        index = np.unravel_index(offender, window.shape)
        raise ValidationFailedError(
            "window contains a value that is not finite",
            detail={"first_non_finite_index": [int(axis) for axis in index]},
        )
    return window.astype(np.float32)


def _validate_adjacency(
    adjacency: npt.NDArray[np.floating], registry: ModelRegistry
) -> npt.NDArray[np.float32]:
    """Check the adjacency against the graph's declared input.

    Raises:
        ValidationFailedError: if the shape is wrong or a value is not finite.
    """
    expected = registry.metadata.input_schema.input_shape_a0
    if adjacency.shape != expected:
        raise ValidationFailedError(
            f"adjacency has shape {tuple(adjacency.shape)}, expected {expected}",
            detail={"expected_shape": list(expected), "actual_shape": list(adjacency.shape)},
        )
    if not bool(np.isfinite(adjacency).all()):
        raise ValidationFailedError("adjacency contains a value that is not finite")
    return adjacency.astype(np.float32)


def run_inference(
    registry: ModelRegistry,
    window: npt.NDArray[np.floating],
    *,
    adjacency: npt.NDArray[np.floating] | None = None,
) -> InferenceResult:
    """Run the model over a normalised window.

    Args:
        registry: The loaded model bundle.
        window: Normalised window shaped as the graph's ``x`` input.
        adjacency: Override the bundled adjacency. Defaults to the bundled one.

    Returns:
        The denormalised forecast, labelled per station and banded.

    Raises:
        ValidationFailedError: if the window or adjacency is the wrong shape,
            or contains a value that is not finite.
    """
    schema = registry.metadata.input_schema
    checked_window = _validate_window(window, registry)
    checked_adjacency = _validate_adjacency(
        registry.adjacency if adjacency is None else adjacency, registry
    )

    started = perf_counter()
    outputs = registry.session.run(
        list(schema.output_names),
        {schema.input_names[0]: checked_window, schema.input_names[1]: checked_adjacency},
    )
    elapsed = perf_counter() - started
    INFERENCE_DURATION.observe(elapsed)
    inference_ms = elapsed * 1000.0

    # (1, horizon, stations) -> (horizon, stations)
    predictions = denormalize_aqi(np.asarray(outputs[0])[0], registry.scaler)

    stations = tuple(
        StationForecast(
            station_id=station_index,
            station_name=registry.metadata.station_order[station_index],
            points=tuple(
                ForecastPoint(
                    horizon_day=day_index + 1,
                    predicted_aqi=float(predictions[day_index, station_index]),
                    aqi_band=band_for(float(predictions[day_index, station_index])).label,
                )
                for day_index in range(predictions.shape[0])
            ),
        )
        for station_index in range(predictions.shape[1])
    )

    _logger.info(
        "inference_completed",
        inference_ms=round(inference_ms, 3),
        stations=len(stations),
        horizon=int(predictions.shape[0]),
    )
    return InferenceResult(predictions=predictions, stations=stations, inference_ms=inference_ms)
