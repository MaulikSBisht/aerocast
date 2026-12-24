"""The nightly drift check (PLAN.md 6.5): observations against the training baseline.

Windows end on the latest observed date, so the archive's publication lag
never counts as empty days. Each feature pools every station's observed values
(nulls are gaps and are skipped), normalised with the model's scaler and
clipped to [0, 1] as the model would see them, over 30 and 7 days for z and 365
days for PSI. The verdicts (``monitor.drift_decision``) are stored one row per
feature, and the gauges are set once the rows are committed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np
import numpy.typing as npt
from sqlalchemy.orm import Session

from aerocast.api.errors import InsufficientDataError
from aerocast.core.registry import ModelRegistry
from aerocast.data.repositories import (
    DriftRecord,
    insert_drift_results,
    latest_observation_date,
    list_observations_between,
)
from aerocast.db.models import Observation
from aerocast.db.session import session_scope
from aerocast.monitor.drift_decision import (
    PSI_WINDOW_DAYS,
    Z_SHORT_WINDOW_DAYS,
    Z_WINDOW_DAYS,
    FeatureDrift,
    evaluate_feature,
    psi_min_observations,
)
from aerocast.monitor.logging import get_logger
from aerocast.monitor.metrics import record_drift

_logger = get_logger(__name__)


@dataclass(frozen=True)
class DriftOutcome:
    """One drift check: when it ran, against which model, and every feature's verdict."""

    run_at: datetime
    model_version: str
    window_end: date
    results: tuple[FeatureDrift, ...]


def _normalised(
    rows: Sequence[Observation], feature: str, *, low: float, high: float, since: date
) -> npt.NDArray[np.float64]:
    """Observed values of one feature from ``since`` on, min-max scaled and clipped."""
    values = [
        value
        for row in rows
        if row.obs_date >= since and (value := getattr(row, feature)) is not None
    ]
    scaled = (np.asarray(values, dtype=np.float64) - low) / (high - low)
    return np.clip(scaled, 0.0, 1.0)


def run_drift(session: Session, registry: ModelRegistry) -> DriftOutcome:
    """Compare recent observations with the model's baseline and store the verdicts.

    Args:
        session: An open session; the caller commits.
        registry: The loaded model, with its scaler and drift baseline.

    Returns:
        Every feature's verdict, in the model's feature order.

    Raises:
        InsufficientDataError: no observations are stored; no rows are written.
    """
    window_end = latest_observation_date(session)
    if window_end is None:
        raise InsufficientDataError("no observations are stored; ingest before checking drift")

    def since(days: int) -> date:
        return window_end - timedelta(days=days - 1)

    rows = list_observations_between(session, since(PSI_WINDOW_DAYS), window_end)
    scaler, baseline = registry.scaler, registry.baseline
    min_observations = psi_min_observations(registry.metadata.n_stations)

    results: list[FeatureDrift] = []
    for index, feature in enumerate(baseline.per_feature):
        bounds = {"low": float(scaler.feat_min[index]), "high": float(scaler.feat_max[index])}
        name = feature.feature
        results.append(
            evaluate_feature(
                feature,
                recent_30d=_normalised(rows, name, since=since(Z_WINDOW_DAYS), **bounds),
                recent_7d=_normalised(rows, name, since=since(Z_SHORT_WINDOW_DAYS), **bounds),
                psi_window=_normalised(rows, name, since=since(PSI_WINDOW_DAYS), **bounds),
                z_max=baseline.z_max,
                psi_max=baseline.psi_max,
                psi_min_observations=min_observations,
            )
        )

    run_at = datetime.now(UTC)
    insert_drift_results(
        session,
        model_version=registry.metadata.version,
        run_at=run_at,
        records=[
            DriftRecord(
                feature=result.feature,
                psi=result.psi,
                ks_stat=result.ks_stat,
                ks_pvalue=result.ks_pvalue,
                breached=result.breached,
                z_30d=result.z_30d,
                z_7d=result.z_7d,
                n_observations=result.n_observations,
                psi_observations=result.psi_observations,
                reason=result.reason,
            )
            for result in results
        ],
    )
    _logger.info(
        "drift_run_saved",
        window_end=window_end.isoformat(),
        breached=[result.feature for result in results if result.breached],
    )
    return DriftOutcome(
        run_at=run_at,
        model_version=registry.metadata.version,
        window_end=window_end,
        results=tuple(results),
    )


def drift_now(registry: ModelRegistry) -> DriftOutcome:
    """Run the drift check in its own transaction, then publish the gauges.

    Args:
        registry: The loaded model.

    Returns:
        The stored outcome.

    Raises:
        InsufficientDataError: no observations are stored.
    """
    with session_scope() as session:
        outcome = run_drift(session, registry)
    # Published only after the transaction commits.
    for result in outcome.results:
        record_drift(result.feature, psi=result.psi, z=result.z_30d, breached=result.breached)
    return outcome
