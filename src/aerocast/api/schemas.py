"""Pydantic request and response models. No bare dict crosses an API boundary."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Liveness payload. Reports process facts only, never dependency state."""

    model_config = ConfigDict(frozen=True)

    status: str = Field(description="Always 'ok'; a failing process cannot answer.")
    service: str = Field(description="Service name.")
    version: str = Field(description="Deployed application version.")
    environment: str = Field(description="Deployment environment name.")


class InputSchemaResponse(BaseModel):
    """The graph's declared input and output signature."""

    model_config = ConfigDict(frozen=True)

    input_names: list[str]
    output_names: list[str]
    input_shape_x: list[int]
    input_shape_A0: list[int]
    output_shape: list[int]


class KnownLimitationResponse(BaseModel):
    """One limitation of the served model."""

    code: str
    title: str
    text: str


class ModelInfoResponse(BaseModel):
    """Everything a caller needs to know about the served model."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    version: str
    checksum: str
    opset: int
    window: int
    horizon: int
    n_stations: int
    n_features: int
    station_order: list[str]
    input_schema: InputSchemaResponse
    published_metrics: dict[str, float]
    known_limitations: list[KnownLimitationResponse] = Field(
        description="What this model cannot be trusted for (spec §15)."
    )


class ForecastPointResponse(BaseModel):
    """One predicted day for one station."""

    model_config = ConfigDict(frozen=True)

    horizon_day: int = Field(ge=1, description="Days ahead, starting at 1.")
    predicted_aqi: float
    aqi_band: str


class StationForecastResponse(BaseModel):
    """One station's full horizon."""

    model_config = ConfigDict(frozen=True)

    station_id: int
    station_name: str
    points: list[ForecastPointResponse]


class PredictRequest(BaseModel):
    """A caller-supplied observation window, in raw physical units.

    The exact dimensions are checked against the loaded model rather than
    hard-coded here, so the contract follows the artifact.
    """

    model_config = ConfigDict(frozen=True)

    window: list[list[list[float]]] = Field(
        description="Nested window indexed [day][station][feature], in raw units."
    )

    @field_validator("window")
    @classmethod
    def _must_be_rectangular(cls, value: list[list[list[float]]]) -> list[list[list[float]]]:
        """Reject a ragged window before it reaches numpy.

        A ragged nested list cannot become an array, and the resulting error
        is far less clear than this one.
        """
        if not value:
            raise ValueError("window is empty")
        station_counts = {len(day) for day in value}
        if len(station_counts) != 1:
            raise ValueError("every day must list the same number of stations")
        feature_counts = {len(station) for day in value for station in day}
        if len(feature_counts) != 1:
            raise ValueError("every station must list the same number of features")
        return value


class PredictResponse(BaseModel):
    """The forecast produced from a caller-supplied window."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_version: str
    inference_ms: float
    clipped_values: int = Field(
        description="Values clipped to the training range during normalisation."
    )
    stations: list[StationForecastResponse]


class ReadyResponse(BaseModel):
    """Readiness, plus the state of each dependency it checked."""

    model_config = ConfigDict(frozen=True)

    status: str = Field(description="'ready' or 'not_ready'.")
    checks: dict[str, bool]


class IngestRequest(BaseModel):
    """Body of ``POST /internal/ingest``; both dates are optional (spec §5)."""

    model_config = ConfigDict(extra="forbid")

    start_date: date | None = None
    end_date: date | None = None


class StationDayResponse(BaseModel):
    """A station-day the archive has no file for."""

    station_id: int
    day: date


class IngestResponse(BaseModel):
    """What one ingest wrote and what it could not find."""

    start_date: date
    end_date: date
    rows_upserted: int
    days_without_file: list[StationDayResponse]
    unresolved_readings: dict[str, int] = Field(
        description="Readings no unit rule accepted, by pollutant; they are left out."
    )


class ForecastRunResponse(BaseModel):
    """A forecast run the job saved (``POST /internal/forecast``)."""

    run_id: str
    status: str
    model_version: str
    window_start: date
    window_end: date
    target_dates: list[date]
    inference_ms: float | None
    imputed_days: dict[str, int] = Field(
        description="Days filled by gap fill per station id, out of the window's 30."
    )
    clipped_values: int


class FeatureDriftResponse(BaseModel):
    """One feature's drift verdict and the statistics behind it."""

    feature: str
    z_30d: float | None = Field(description="Population-sigma z of the 30-day mean.")
    z_7d: float | None = Field(description="Population-sigma z of the 7-day mean.")
    psi: float | None = Field(description="PSI over the 365-day window.")
    psi_counted: bool = Field(description="Whether the PSI window had the volume to count.")
    n_observations: int = Field(description="Observed values in the 30-day window.")
    psi_observations: int = Field(description="Observed values in the 365-day window.")
    ks_stat: float | None = Field(description="One-sample KS statistic; information only.")
    ks_pvalue: float | None
    breached: bool
    reason: str = Field(description="Every check and its outcome, in words.")


class DriftRunResponse(BaseModel):
    """A drift check the job saved (``POST /internal/drift``)."""

    run_at: datetime
    model_version: str
    window_end: date = Field(description="The latest observed date the windows end on.")
    results: list[FeatureDriftResponse]


class StationSourceResponse(BaseModel):
    """A model slot and the archive station whose data really feeds it (D8)."""

    id: int
    slot: str
    source_name: str
    source_location_id: int
    latitude: float
    longitude: float


class ForecastItemResponse(BaseModel):
    """One station's predicted AQI for one target date."""

    station: StationSourceResponse
    target_date: date
    lead_days: int = Field(description="Target date minus today in IST; negative is past.")
    predicted_aqi: float
    aqi_band: str
    imputed_inputs: int | None = Field(
        description="Days of this station's 30-day input window that were filled in."
    )
    co_source: Literal["observed", "training_fill"]


class ForecastResponse(BaseModel):
    """The latest successful forecast run (``GET /forecast``)."""

    run_id: str
    generated_at: datetime
    model_version: str
    window_start: date
    data_through: date = Field(description="Last day of observed data in the input window.")
    aqi_method: Literal["cpcb_style_daily_mean"]
    items: list[ForecastItemResponse]


class HistoryItemResponse(BaseModel):
    """One run's prediction for a station and date, next to the observed AQI."""

    run_id: str
    generated_at: datetime
    model_version: str
    data_through: date
    station: StationSourceResponse
    target_date: date
    lead_days_at_generation: int
    predicted_aqi: float
    aqi_band: str
    observed_aqi: float | None


class ForecastHistoryResponse(BaseModel):
    """Past predictions for a target date range (``GET /forecast/history``)."""

    start_date: date
    end_date: date
    aqi_method: Literal["cpcb_style_daily_mean"]
    items: list[HistoryItemResponse]
