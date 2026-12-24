"""Synthetic observations for the drift tests, drawn from a model's own baseline."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from aerocast.core.registry import ModelRegistry
from aerocast.data.repositories import ObservationRecord, upsert_observations

END = date(2026, 12, 18)
N_STATIONS = 10


def sample_baseline(
    registry: ModelRegistry, feature: str, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw normalised values from a feature's baseline histogram (uniform in each bin)."""
    entry = next(f for f in registry.baseline.per_feature if f.feature == feature)
    edges = np.asarray(entry.bin_edges)
    shares = np.asarray(entry.frequencies) / np.sum(entry.frequencies)
    bins = rng.choice(len(shares), size=size, p=shares)
    return rng.uniform(edges[bins], edges[bins + 1])


def observe_from_baseline(
    engine: Engine,
    registry: ModelRegistry,
    *,
    days: int,
    seed: int = 7,
    shift: dict[str, float] | None = None,
    missing: frozenset[str] = frozenset(),
) -> None:
    """Store ``days`` days ending on ``END`` for every station.

    Values are drawn in the normalised space, shifted by ``shift`` (normalised
    units), and de-normalised with the scaler, as ingest would have stored raw
    readings. Features in ``missing`` are stored as null.
    """
    rng = np.random.default_rng(seed)
    scaler = registry.scaler
    size = days * N_STATIONS
    raw: dict[str, np.ndarray] = {}
    for index, feature in enumerate(scaler.features):
        values = sample_baseline(registry, feature, size, rng) + (shift or {}).get(feature, 0.0)
        low, high = float(scaler.feat_min[index]), float(scaler.feat_max[index])
        raw[feature] = low + values * (high - low)
    records = [
        ObservationRecord(
            station_id=row // days,
            obs_date=END - timedelta(days=days - 1 - row % days),
            **{
                feature: None if feature in missing else float(raw[feature][row])
                for feature in scaler.features
            },
        )
        for row in range(size)
    ]
    with Session(engine) as session:
        upsert_observations(session, records)
        session.commit()
