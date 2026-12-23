"""Assemble and normalise the model's input window.

Turns stored observations into the ``(1, 30, 10, 7)`` array the graph expects,
in the min-max space the weights were trained in.

The gap rules are deliberately strict. A window that is quietly padded with
zeros, nulls or stale values still produces a confident forecast, and nothing
downstream can tell it apart from a good one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import numpy.typing as npt

from aerocast.api.errors import InsufficientDataError, ValidationFailedError
from aerocast.core.registry import Scaler
from aerocast.db.models import Observation
from aerocast.monitor.logging import get_logger

_logger = get_logger(__name__)

# Spec: refuse to predict when more than 3 of the 30 days are imputed.
MAX_IMPUTED_DAYS = 3

# Physically plausible bounds per feature, in the raw units a caller supplies
# to /predict. These are wider than the training range on purpose: their job is
# to reject transposed axes, wrong units and parsing errors, not to second-guess
# an unusual but real reading. Values inside these bounds but outside the
# training range are clipped by normalize_window and reported.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "pm25": (0.0, 1000.0),
    "pm10": (0.0, 2000.0),
    "no2": (0.0, 500.0),
    "so2": (0.0, 500.0),
    "o3": (0.0, 500.0),
    "co": (0.0, 100.0),
    "aqi": (0.0, 500.0),
}


@dataclass(frozen=True)
class NormalizedWindow:
    """A normalised window and how much of it had to be clipped."""

    array: npt.NDArray[np.float32]
    clipped: int
    clipped_by_feature: dict[str, int] = field(default_factory=dict)


def window_bounds(window_end: date, *, window: int) -> tuple[date, date]:
    """Return the inclusive date bounds of a window ending on a given day.

    Args:
        window_end: Last day of the window.
        window: Number of days in the window.

    Returns:
        ``(start, end)``, both inclusive.

    Raises:
        ValueError: if the window length is not positive.
    """
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    return window_end - timedelta(days=window - 1), window_end


def assemble_window(
    rows: Sequence[Observation],
    *,
    window_end: date,
    window: int,
    n_stations: int,
    feature_order: Sequence[str],
) -> npt.NDArray[np.float32]:
    """Build the raw ``(1, window, stations, features)`` array.

    Rows outside the window are ignored, so a caller may pass a wider query.

    Args:
        rows: Observations covering at least the window.
        window_end: Last day of the window.
        window: Number of days in the window.
        n_stations: Number of stations the model expects.
        feature_order: Feature channel order, from the scaler.

    Returns:
        The raw, un-normalised window.

    Raises:
        InsufficientDataError: if a station-day is absent, a measurement is
            null, or a row names a station outside the model's range.
    """
    start, end = window_bounds(window_end, window=window)
    n_features = len(feature_order)

    array = np.zeros((1, window, n_stations, n_features), dtype=np.float32)
    seen = np.zeros((window, n_stations), dtype=bool)

    for row in rows:
        if not start <= row.obs_date <= end:
            continue
        if not 0 <= row.station_id < n_stations:
            raise InsufficientDataError(
                f"observation names station {row.station_id}, but the model has "
                f"{n_stations} stations",
                detail={"station_id": row.station_id, "n_stations": n_stations},
            )

        day_index = (row.obs_date - start).days
        for feature_index, feature in enumerate(feature_order):
            value = getattr(row, feature)
            if value is None:
                raise InsufficientDataError(
                    f"observation for station {row.station_id} on {row.obs_date} "
                    f"has no {feature} value",
                    detail={
                        "station_id": row.station_id,
                        "date": row.obs_date.isoformat(),
                        "feature": feature,
                    },
                )
            array[0, day_index, row.station_id, feature_index] = value
        seen[day_index, row.station_id] = True

    if not bool(seen.all()):
        missing = int((~seen).sum())
        day_offsets, stations = np.nonzero(~seen)
        first = (start + timedelta(days=int(day_offsets[0])), int(stations[0]))
        raise InsufficientDataError(
            f"{missing} station-days are missing from the window "
            f"{start.isoformat()}..{end.isoformat()}",
            detail={
                "missing_station_days": missing,
                "window_start": start.isoformat(),
                "window_end": end.isoformat(),
                "first_missing_date": first[0].isoformat(),
                "first_missing_station": first[1],
            },
        )

    return array


def validate_raw_window(
    window: npt.NDArray[np.floating],
    *,
    feature_order: Sequence[str],
    ranges: Mapping[str, tuple[float, float]] = PLAUSIBLE_RANGES,
) -> None:
    """Check a caller-supplied window before it reaches the model.

    Scans in window order, so the reported offender is the first one a reader
    would find.

    Args:
        window: Raw window shaped ``(1, days, stations, features)``.
        feature_order: Feature channel order, from the scaler.
        ranges: Plausible ``(low, high)`` bounds per feature.

    Raises:
        ValidationFailedError: if the window is not 4-D with one channel per
            feature, or a value is not finite or falls outside its feature's
            plausible range. The error names the offending index.
    """
    if window.ndim != 4 or window.shape[3] != len(feature_order):
        raise ValidationFailedError(
            f"window must be [day][station][feature] with {len(feature_order)} features",
            detail={"expected_features": len(feature_order), "shape": list(window.shape)},
        )
    if not bool(np.isfinite(window).all()):
        offender = int(np.argmin(np.isfinite(window)))
        _, day_axis, station_axis, feature_axis = np.unravel_index(offender, window.shape)
        raise ValidationFailedError(
            "window contains a value that is not finite",
            detail={
                "day": int(day_axis),
                "station": int(station_axis),
                "feature": feature_order[int(feature_axis)],
            },
        )

    for feature_index, feature in enumerate(feature_order):
        low, high = ranges[feature]
        channel = window[0, :, :, feature_index]
        outside = (channel < low) | (channel > high)
        if not bool(outside.any()):
            continue
        first = np.argwhere(outside)[0]
        day, station = int(first[0]), int(first[1])
        value = float(channel[day, station])
        raise ValidationFailedError(
            f"{feature} value {value} at day {day}, station {station} is outside "
            f"the plausible range [{low}, {high}]",
            detail={
                "day": day,
                "station": station,
                "feature": feature,
                "value": value,
                "plausible_range": [low, high],
            },
        )


def check_gaps(
    counts: Mapping[int, int],
    *,
    max_imputed_days: int = MAX_IMPUTED_DAYS,
    window: int,
    station_labels: Mapping[int, str] | None = None,
    last_observed: Mapping[int, date | None] | None = None,
) -> None:
    """Refuse a window with too many imputed days.

    Applied per station: each station's series is its own input channel, so a
    single badly covered station is enough to spoil the forecast (D14).

    Args:
        counts: Imputed-day count per station.
        max_imputed_days: Largest acceptable count.
        window: Window length, reported in the error.
        station_labels: Readable name per station, used to name offenders.
        last_observed: Latest observed day per station, reported for offenders.

    Raises:
        InsufficientDataError: if any station exceeds the threshold.
    """
    offenders = {station: count for station, count in counts.items() if count > max_imputed_days}
    if not offenders:
        return

    labels = station_labels or {}
    seen = last_observed or {}
    stations = [
        {
            "station_id": station,
            "station": labels.get(station, str(station)),
            "imputed_days": count,
            "last_observed": None if (day := seen.get(station)) is None else day.isoformat(),
        }
        for station, count in sorted(offenders.items())
    ]
    named = "; ".join(
        f"station {item['station_id']} {item['station']}: {item['imputed_days']} imputed days, "
        f"last observed {item['last_observed'] or 'never'}"
        for item in stations
    )
    raise InsufficientDataError(
        f"{len(offenders)} station(s) have more than {max_imputed_days} imputed days "
        f"in the {window}-day window ({named})",
        detail={
            "max_imputed_days": max_imputed_days,
            "window": window,
            "imputed_by_station": {str(k): v for k, v in sorted(offenders.items())},
            "stations": stations,
        },
    )


def normalize_window(raw: npt.NDArray[np.floating], scaler: Scaler) -> NormalizedWindow:
    """Min-max normalise a raw window into the model's input space.

    Values outside the training range are clipped to it. Clipping is reported
    rather than silent: it means the input is outside anything the weights
    were fitted on, so the forecast deserves less trust.

    Args:
        raw: Raw window shaped ``(1, window, stations, features)``.
        scaler: The scaler published with the model.

    Returns:
        The normalised window, the number of clipped values, and that number
        per feature.

    Raises:
        ValueError: if the feature axis does not match the scaler.
    """
    n_features = scaler.feat_min.shape[0]
    if raw.ndim != 4 or raw.shape[-1] != n_features:
        raise ValueError(
            f"window has shape {raw.shape}, expected a 4-D array with {n_features} feature channels"
        )

    span = (scaler.feat_max - scaler.feat_min).astype(np.float32)
    scaled = (raw.astype(np.float32) - scaler.feat_min) / span

    outside = (scaled < 0.0) | (scaled > 1.0)
    clipped = int(np.count_nonzero(outside))
    per_feature = np.count_nonzero(outside.reshape(-1, n_features), axis=0)
    clipped_by_feature = {
        feature: int(count) for feature, count in zip(scaler.features, per_feature, strict=True)
    }
    if clipped:
        _logger.warning(
            "window_values_clipped",
            clipped=clipped,
            total=int(scaled.size),
        )

    return NormalizedWindow(
        array=np.clip(scaled, 0.0, 1.0).astype(np.float32),
        clipped=clipped,
        clipped_by_feature=clipped_by_feature,
    )
