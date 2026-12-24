"""Load and cache the served model bundle.

The bundle is the set of files published by the research repo's release:
the ONNX graph, the static adjacency, the min-max scaler, and the dataset
metadata. Everything is read once at startup.

Loading is strict. An adjacency or scaler that disagrees with the graph does
not raise at inference time, it silently produces a confident wrong forecast,
so every cross-check happens here instead.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from aerocast.api.errors import ModelLoadError
from aerocast.config import get_settings
from aerocast.core.baseline import BASELINE_FILE, DriftBaseline, load_baseline
from aerocast.core.scaler import SCALER_FILE, Scaler, build_scaler
from aerocast.monitor.logging import get_logger

_logger = get_logger(__name__)

MODEL_FILE = "aqi_model.onnx"
ADJACENCY_FILE = "A0_static.npy"
DATASET_INFO_FILE = "dataset_info.json"
MANIFEST_FILE = "manifest.json"

REQUIRED_FILES: tuple[str, ...] = (
    MODEL_FILE,
    ADJACENCY_FILE,
    SCALER_FILE,
    DATASET_INFO_FILE,
    BASELINE_FILE,
)


@dataclass(frozen=True)
class InputSchema:
    """The graph's declared input and output signature."""

    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    input_shape_x: tuple[int, ...]
    input_shape_a0: tuple[int, ...]
    output_shape: tuple[int, ...]


@dataclass(frozen=True)
class ModelMetadata:
    """Everything ``/model-info`` reports."""

    version: str
    checksum: str
    opset: int
    n_stations: int
    n_features: int
    window: int
    horizon: int
    station_order: tuple[str, ...]
    input_schema: InputSchema
    published_metrics: dict[str, float]


@dataclass(frozen=True)
class ModelRegistry:
    """The loaded bundle: session, adjacency, scaler, metadata and drift baseline."""

    session: ort.InferenceSession
    adjacency: npt.NDArray[np.float32]
    scaler: Scaler
    metadata: ModelMetadata
    baseline: DriftBaseline


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object, failing with a load error rather than a decode error."""
    try:
        parsed: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadError(f"could not read {path.name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelLoadError(f"{path.name} must contain a JSON object")
    return parsed


def _require(mapping: dict[str, Any], key: str, source: str) -> Any:
    """Fetch a required key, naming the file when it is absent."""
    if key not in mapping:
        raise ModelLoadError(f"{source} is missing required key {key!r}")
    return mapping[key]


def _build_session(path: Path) -> ort.InferenceSession:
    """Open the ONNX session, or fail with a load error."""
    try:
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as exc:  # onnxruntime raises bare RuntimeError subclasses
        raise ModelLoadError(f"could not load the ONNX model {path.name}: {exc}") from exc


def _check_signature(session: ort.InferenceSession, schema: InputSchema) -> None:
    """Confirm the graph matches the signature dataset_info declares.

    Raises:
        ModelLoadError: if names or static shapes disagree.
    """
    actual_inputs = {item.name: tuple(item.shape) for item in session.get_inputs()}
    actual_outputs = {item.name: tuple(item.shape) for item in session.get_outputs()}

    expected = {
        schema.input_names[0]: schema.input_shape_x,
        schema.input_names[1]: schema.input_shape_a0,
    }
    for name, shape in expected.items():
        if name not in actual_inputs:
            raise ModelLoadError(f"model signature has no input named {name!r}")
        if actual_inputs[name] != shape:
            raise ModelLoadError(
                f"model signature for input {name!r} is {actual_inputs[name]}, "
                f"but dataset_info declares {shape}"
            )

    output_name = schema.output_names[0]
    if output_name not in actual_outputs:
        raise ModelLoadError(f"model signature has no output named {output_name!r}")
    if actual_outputs[output_name] != schema.output_shape:
        raise ModelLoadError(
            f"model signature for output {output_name!r} is {actual_outputs[output_name]}, "
            f"but dataset_info declares {schema.output_shape}"
        )


def load_registry(model_dir: Path, *, version: str) -> ModelRegistry:
    """Load a model bundle from a directory.

    Args:
        model_dir: Directory holding the release artifacts.
        version: Model version to report, taken from the pinned manifest.

    Returns:
        The loaded registry.

    Raises:
        ModelLoadError: if the directory or any artifact is missing, unreadable,
            or inconsistent with the graph.
    """
    if not model_dir.is_dir():
        raise ModelLoadError(f"model directory is not a directory: {model_dir}")

    for name in REQUIRED_FILES:
        if not (model_dir / name).is_file():
            raise ModelLoadError(f"model bundle is missing {name} in {model_dir}")

    info = _read_json(model_dir / DATASET_INFO_FILE)
    bundle = _require(info, "bundle", DATASET_INFO_FILE)

    n_stations = int(_require(info, "n_stations", DATASET_INFO_FILE))
    n_features = int(_require(info, "n_features", DATASET_INFO_FILE))
    window = int(_require(info, "window", DATASET_INFO_FILE))
    horizon = int(_require(info, "horizon", DATASET_INFO_FILE))
    station_order = tuple(str(name) for name in _require(info, "station_order", DATASET_INFO_FILE))

    if len(station_order) != n_stations:
        raise ModelLoadError(
            f"dataset_info lists {len(station_order)} stations but declares n_stations={n_stations}"
        )

    schema = InputSchema(
        input_names=tuple(str(name) for name in bundle["input_names"]),
        output_names=tuple(str(name) for name in bundle["output_names"]),
        input_shape_x=tuple(int(dim) for dim in bundle["input_shape_x"]),
        input_shape_a0=tuple(int(dim) for dim in bundle["input_shape_A0"]),
        output_shape=tuple(int(dim) for dim in bundle["output_shape"]),
    )

    model_path = model_dir / MODEL_FILE
    model_bytes = model_path.read_bytes()
    session = _build_session(model_path)
    _check_signature(session, schema)

    try:
        adjacency = np.load(model_dir / ADJACENCY_FILE).astype(np.float32)
    except (OSError, ValueError) as exc:
        raise ModelLoadError(f"could not read {ADJACENCY_FILE}: {exc}") from exc

    if adjacency.shape != (n_stations, n_stations):
        raise ModelLoadError(
            f"adjacency has shape {adjacency.shape} but the model expects "
            f"({n_stations}, {n_stations})"
        )

    scaler = build_scaler(_read_json(model_dir / SCALER_FILE), n_features=n_features)
    baseline = load_baseline(model_dir / BASELINE_FILE, feature_order=scaler.features)

    published_metrics = {
        key: float(value)
        for key, value in bundle.items()
        if key.startswith("val_") and isinstance(value, (int, float))
    }

    metadata = ModelMetadata(
        version=version,
        checksum=hashlib.sha256(model_bytes).hexdigest(),
        opset=int(bundle["onnx_opset"]),
        n_stations=n_stations,
        n_features=n_features,
        window=window,
        horizon=horizon,
        station_order=station_order,
        input_schema=schema,
        published_metrics=published_metrics,
    )

    _logger.info(
        "model_loaded",
        version=metadata.version,
        checksum=metadata.checksum[:16],
        opset=metadata.opset,
        stations=n_stations,
        window=window,
        horizon=horizon,
    )
    return ModelRegistry(
        session=session,
        adjacency=adjacency,
        scaler=scaler,
        metadata=metadata,
        baseline=baseline,
    )


def read_pinned_version(manifest_path: Path) -> str:
    """Read the pinned model version from the committed manifest.

    Args:
        manifest_path: Path to ``models/manifest.json``.

    Returns:
        The pinned ``model_version``.

    Raises:
        ModelLoadError: if the manifest is missing or has no version.
    """
    if not manifest_path.is_file():
        raise ModelLoadError(f"manifest not found: {manifest_path}")
    return str(_require(_read_json(manifest_path), "model_version", MANIFEST_FILE))


@lru_cache(maxsize=1)
def get_registry() -> ModelRegistry:
    """Return the process-wide registry, loaded on first call.

    Returns:
        The cached registry.

    Raises:
        ModelLoadError: if the bundle cannot be loaded.
    """
    model_dir = get_settings().model_dir
    return load_registry(model_dir, version=read_pinned_version(model_dir / MANIFEST_FILE))


def model_is_loaded() -> bool:
    """Report whether the model bundle can be served, for the readiness probe.

    Args:
        None.

    Returns:
        ``True`` if the bundle loads. A load failure is reported rather than
        raised, so readiness can answer 503 instead of the process falling over.
    """
    try:
        get_registry()
    except ModelLoadError as exc:
        _logger.warning("model_not_loaded", error=str(exc))
        return False
    return True
