"""Generate the dummy model bundle used by CI.

CI never has the real release at test time, so tier 3 runs against a randomly
initialised stand-in with the same input and output signature. The bundle
mirrors the real release file for file, so the registry, feature builder and
inference path can be pointed at either one.

This repo never imports torch, so the graph is built directly with the ONNX
helper API rather than exported from a framework.

Usage:
    python scripts/generate_dummy_model.py [--output DIR] [--seed N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "tests" / "fixtures" / "dummy_model"
DEFAULT_SEED = 20260913
DUMMY_VERSION = "dummy-1.0.0"
MANIFEST_NAME = "manifest.json"

N_STATIONS = 10
N_FEATURES = 7
WINDOW = 30
HORIZON = 7
OPSET = 17
IR_VERSION = 10
AQI_IDX = 6

FEATURES: tuple[str, ...] = ("pm25", "pm10", "no2", "so2", "o3", "co", "aqi")

# Names mirror the real release exactly.
ARTIFACT_NAMES: tuple[str, ...] = (
    "aqi_model.onnx",
    "A0_static.npy",
    "scaler.json",
    "dataset_info.json",
    "baseline_stats.json",
    "parity_fixture.npz",
)

STATION_ORDER: tuple[str, ...] = tuple(f"dummy_station_{index:02d}" for index in range(N_STATIONS))


def _build_graph(rng: np.random.Generator) -> onnx.ModelProto:
    """Build a small random graph with the real signature.

    The shape contract is what matters: ``x`` (1, 30, 10, 7) and ``A0``
    (10, 10) in, ``aqi`` (1, 7, 10) out. Both inputs genuinely affect the
    output, so a wrong adjacency changes the result rather than being ignored.
    A final Sigmoid keeps the output in the normalised range the real model
    emits, so denormalisation is exercised realistically.

    Args:
        rng: Seeded generator for the weights.

    Returns:
        The model proto.
    """
    weight = rng.standard_normal((N_FEATURES, N_FEATURES)).astype(np.float32)
    bias = rng.standard_normal((HORIZON, N_STATIONS)).astype(np.float32)

    nodes = [
        # Collapse the 30-day window: (1, 30, 10, 7) -> (1, 10, 7)
        helper.make_node("ReduceMean", ["x"], ["pooled"], axes=[1], keepdims=0),
        # Mix the features: (1, 10, 7) @ (7, 7) -> (1, 10, 7)
        helper.make_node("MatMul", ["pooled", "W"], ["mixed"]),
        # Reorder to the model output axes: (1, 7, 10)
        helper.make_node("Transpose", ["mixed"], ["swapped"], perm=[0, 2, 1]),
        helper.make_node("Add", ["swapped", "B"], ["biased"]),
        # Fold in the adjacency so A0 is not a dead input.
        helper.make_node("ReduceMean", ["A0"], ["adjacency_mean"], axes=[0, 1], keepdims=0),
        helper.make_node("Add", ["biased", "adjacency_mean"], ["logits"]),
        helper.make_node("Sigmoid", ["logits"], ["aqi"]),
    ]

    graph = helper.make_graph(
        nodes,
        name="dummy_aqi_model",
        inputs=[
            helper.make_tensor_value_info(
                "x", TensorProto.FLOAT, [1, WINDOW, N_STATIONS, N_FEATURES]
            ),
            helper.make_tensor_value_info("A0", TensorProto.FLOAT, [N_STATIONS, N_STATIONS]),
        ],
        outputs=[helper.make_tensor_value_info("aqi", TensorProto.FLOAT, [1, HORIZON, N_STATIONS])],
        initializer=[
            numpy_helper.from_array(weight, name="W"),
            numpy_helper.from_array(bias, name="B"),
        ],
    )

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        # Pinned rather than taken from the installed onnx build, so the
        # serialised bytes stay reproducible across environments.
        producer_name="aerocast-dummy-model",
        producer_version="1",
    )
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model)
    return model


def _scaler() -> dict[str, Any]:
    """Build a scaler with the real min-max schema and plausible ranges."""
    return {
        "feat_min": [0.0] * N_FEATURES,
        "feat_max": [500.0, 800.0, 300.0, 150.0, 200.0, 50.0, 500.0],
        "aqi_min": 0.0,
        "aqi_max": 500.0,
        "features": list(FEATURES),
        "aqi_idx": AQI_IDX,
    }


def _dataset_info() -> dict[str, Any]:
    """Build dataset info with the real schema."""
    return {
        "n_stations": N_STATIONS,
        "n_features": N_FEATURES,
        "window": WINDOW,
        "horizon": HORIZON,
        "station_order": list(STATION_ORDER),
        "aqi_idx": AQI_IDX,
        "bundle": {
            "onnx_opset": OPSET,
            "input_names": ["x", "A0"],
            "output_names": ["aqi"],
            "input_shape_x": [1, WINDOW, N_STATIONS, N_FEATURES],
            "input_shape_A0": [N_STATIONS, N_STATIONS],
            "output_shape": [1, HORIZON, N_STATIONS],
            "output_meaning": (
                "min-max normalised AQI; invert with aqi_min/aqi_max from scaler.json"
            ),
        },
    }


def _baseline_stats(rng: np.random.Generator) -> dict[str, Any]:
    """Build drift baseline statistics with the real schema."""
    per_feature = []
    for name in FEATURES:
        # Each bin's count halves from the one below, so the distribution sits
        # low with a small spread like real pollutant baselines (normalised
        # pm25: mean 0.16, std 0.13). A uniform-looking baseline would leave a
        # shifted feature, clipped to [0, 1], no room to reach z > 3.
        counts = rng.integers(low=10, high=1000, size=10) * 2 ** np.arange(9, -1, -1)
        total = int(counts.sum())
        shares = counts / total
        # Mean and population std of the histogram itself (uniform within each
        # bin), so a sample drawn from it does not look drifted from them.
        edges = np.linspace(0.0, 1.0, 11)
        centres, widths = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
        mean = float(np.sum(shares * centres))
        std = float(np.sqrt(np.sum(shares * ((centres - mean) ** 2 + widths**2 / 12))))
        per_feature.append(
            {
                "feature": name,
                "mean": mean,
                "std": std,
                "min": 0.0,
                "max": 1.0,
                "p01": 0.01,
                "p50": 0.18,
                "p99": 0.75,
                "histogram": {
                    "n_bins": 10,
                    "bin_edges": [round(edge / 10, 1) for edge in range(11)],
                    "counts": [int(count) for count in counts],
                    "frequencies": [float(count) / total for count in counts],
                },
                "raw_scale": {"mean": 100.0, "std": 80.0, "min": 0.0, "max": 500.0},
            }
        )

    return {
        "split": "dummy",
        "domain": "min-max normalised model input space (see scaler.json)",
        "source": "generated by scripts/generate_dummy_model.py",
        "features": list(FEATURES),
        "per_feature": per_feature,
        # The real artifact's schema and thresholds; the notes are the dummy's.
        "drift_check": {
            "single_window": {
                "metric": "population-sigma z of the window mean: abs(window.mean() - mean) / std",
                "warn_above": 3.0,
                "note": "Dummy: the real artifact's threshold, for the schema and tests.",
            },
            "aggregate": {
                "metric": "population stability index against histogram.frequencies, "
                "clipping to bin_edges",
                "warn_above": 0.25,
                "min_observations": 20000,
                "note": "Dummy: the real artifact's threshold, for the schema and tests.",
            },
        },
    }


def build_bundle(destination: Path, *, seed: int = DEFAULT_SEED) -> Path:
    """Write a complete dummy model bundle.

    Args:
        destination: Directory to write into. Created if absent.
        seed: Seed for every random value, so the bundle is reproducible.

    Returns:
        The destination directory.
    """
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    model = _build_graph(rng)
    (destination / "aqi_model.onnx").write_bytes(model.SerializeToString())

    # Positive everywhere, like the real trained adjacency.
    adjacency = rng.uniform(low=0.01, high=1.0, size=(N_STATIONS, N_STATIONS)).astype(np.float32)
    np.save(destination / "A0_static.npy", adjacency)

    # LF on every platform: the manifest hashes these bytes, and git stores LF.
    (destination / "scaler.json").write_text(
        json.dumps(_scaler(), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (destination / "dataset_info.json").write_text(
        json.dumps(_dataset_info(), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (destination / "baseline_stats.json").write_text(
        json.dumps(_baseline_stats(rng), indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # The reference output is this model's own, so the parity test detects a
    # changed graph, a changed adjacency, or a broken runtime.
    window = rng.uniform(low=0.0, high=1.0, size=(1, WINDOW, N_STATIONS, N_FEATURES)).astype(
        np.float32
    )
    session = ort.InferenceSession(
        str(destination / "aqi_model.onnx"), providers=["CPUExecutionProvider"]
    )
    reference = session.run(["aqi"], {"x": window, "A0": adjacency})[0]
    np.savez(
        destination / "parity_fixture.npz",
        x=window,
        A0=adjacency,
        y_ref=reference,
        test_index=np.array(0, dtype=np.int64),
    )

    # The registry reads the pinned version from manifest.json, so the bundle
    # must describe itself the same way a fetched release does.
    manifest = {
        "model_version": DUMMY_VERSION,
        "release_tag": f"model-v{DUMMY_VERSION}",
        "source_repo": "generated by scripts/generate_dummy_model.py",
        "base_url": "https://example.invalid/dummy",
        "opset": OPSET,
        "artifacts": {
            name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
            for name in ARTIFACT_NAMES
        },
    }
    (destination / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    return destination


def main(argv: list[str] | None = None) -> int:
    """Build the bundle from the command line.

    Args:
        argv: Arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Generate the dummy model bundle.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    destination = build_bundle(args.output, seed=args.seed)
    print(f"wrote dummy model bundle to {destination}")
    for name in ARTIFACT_NAMES:
        print(f"  {name}  {(destination / name).stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
