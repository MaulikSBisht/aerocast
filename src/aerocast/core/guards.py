"""The input guard (PLAN.md R6, D11): refuse a window that looks wrongly scaled.

Gap counts catch missing data; these checks catch present data in the wrong
units, such as F1's CO read a thousandfold too small, which the model would
otherwise turn into a confident forecast. Thresholds and their reasoning are in
``docs/specs/serving-fidelity.md`` §9.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from statistics import fmean

from aerocast.api.errors import InputOutOfRangeError
from aerocast.core.features import NormalizedWindow
from aerocast.core.training_fill import TrainingFill
from aerocast.core.window import AQI_INPUTS, OBSERVED_CO_SLOT
from aerocast.db.models import Observation

# Observed mean over training's seasonal mean for the same days. Unit errors
# are factors of about 1000; real departures from the season stay well inside.
SCALE_RATIO_BAND: tuple[float, float] = (0.1, 10.0)
# Largest share of one feature's window values that normalisation may clip.
MAX_CLIPPED_SHARE = 0.10


def check_scale(
    rows: Sequence[Observation],
    *,
    window_start: date,
    window_end: date,
    slots: Sequence[str],
    fill: TrainingFill,
) -> None:
    """Compare each station-feature's observed level with training's season.

    Covers pm25, pm10, no2, so2 and o3 at every station, and CO at the one
    station whose observed CO the model reads. Only observed days count; a
    station-feature with none is left to the gap check.

    Args:
        rows: Observations; those outside the window are ignored.
        window_start: First day of the window.
        window_end: Last day of the window.
        slots: Station slot names in model order.
        fill: Training's fill table, the seasonal reference.

    Raises:
        InputOutOfRangeError: a ratio falls outside ``SCALE_RATIO_BAND``. The
            detail names the station, feature, both means and the ratio.
    """
    low, high = SCALE_RATIO_BAND
    for station, slot in enumerate(slots):
        station_rows = [
            row
            for row in rows
            if row.station_id == station and window_start <= row.obs_date <= window_end
        ]
        features = (*AQI_INPUTS, "co") if slot == OBSERVED_CO_SLOT else AQI_INPUTS
        for feature in features:
            observed = [
                (row.obs_date, value)
                for row in station_rows
                if (value := getattr(row, feature)) is not None
            ]
            if not observed:
                continue
            reference = fmean(fill.value(slot, feature, day) for day, _ in observed)
            if reference <= 0.0:
                continue
            observed_mean = fmean(value for _, value in observed)
            ratio = observed_mean / reference
            if not low <= ratio <= high:
                raise InputOutOfRangeError(
                    f"{feature} at station {station} ({slot}) averages {observed_mean:.4g}, "
                    f"{ratio:.3g} times training's {reference:.4g} for the same days; "
                    "a unit or scale error is likely",
                    detail={
                        "station_id": station,
                        "station": slot,
                        "feature": feature,
                        "observed_mean": observed_mean,
                        "training_mean": reference,
                        "ratio": ratio,
                        "allowed_ratio": [low, high],
                        "observed_days": len(observed),
                    },
                )


def check_clipping(normalized: NormalizedWindow) -> None:
    """Refuse a window where normalisation clipped too much of one feature.

    Args:
        normalized: The normalised window, with clip counts per feature.

    Raises:
        InputOutOfRangeError: a feature's clipped share exceeds
            ``MAX_CLIPPED_SHARE``.
    """
    per_feature = normalized.array[..., 0].size
    for feature, clipped in normalized.clipped_by_feature.items():
        share = clipped / per_feature
        if share > MAX_CLIPPED_SHARE:
            raise InputOutOfRangeError(
                f"{share:.1%} of {feature} values fall outside the training range, "
                f"more than {MAX_CLIPPED_SHARE:.0%}",
                detail={
                    "feature": feature,
                    "clipped": clipped,
                    "share": share,
                    "max_share": MAX_CLIPPED_SHARE,
                },
            )
