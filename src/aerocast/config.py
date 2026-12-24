"""Application settings, read from the environment only.

Secrets never have defaults: a missing required variable raises at construction
time so the process fails fast at startup rather than midway through a request.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, HttpUrl, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"]
Environment = Literal["development", "staging", "production"]


class Settings(BaseSettings):
    """Runtime configuration sourced from environment variables.

    Raises:
        pydantic.ValidationError: if a required variable is missing or a value
            falls outside its permitted set.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        # `model_release_tag` would otherwise collide with pydantic's reserved
        # `model_` namespace and emit a warning.
        protected_namespaces=(),
    )

    database_url: SecretStr
    redis_url: SecretStr
    internal_token: SecretStr
    model_release_tag: str

    log_level: LogLevel = "INFO"
    environment: Environment = "development"

    service_name: Annotated[str, Field(min_length=1)] = "aerocast"

    # Directory holding the downloaded release artifacts. Not a secret, so it
    # has a default; scripts/fetch_model.py writes here and the registry reads
    # from here. Relative paths resolve against the process working directory,
    # which is /app in the container.
    model_dir: Path = Path("models")

    # HTTPS endpoint of the public OpenAQ archive. Not a secret: the bucket
    # takes no credentials.
    openaq_archive_url: HttpUrl = HttpUrl("https://openaq-data-archive.s3.amazonaws.com")

    # The archive publishes about 72 h late (spec §5 "Data freshness"); a
    # default ingest ends this many days before today in IST.
    ingest_lag_days: int = Field(default=4, ge=0)

    # Widest date range one ingest request may cover, in days.
    ingest_max_days: int = Field(default=92, ge=1)

    # /predict requests one client IP may make per minute (a config default,
    # not a measured capacity).
    predict_rate_limit_per_minute: int = Field(default=60, ge=1)

    # Header carrying the real client IP behind a proxy (``Fly-Client-IP`` on
    # Fly.io). Unset, the socket peer is used and the header is ignored, so a
    # client cannot pick its own rate-limit key.
    client_ip_header: str | None = None

    @field_validator("database_url", mode="before")
    @classmethod
    def _use_psycopg_driver(cls, value: object) -> object:
        """Point a provider's bare Postgres URL at psycopg 3 (``psycopg_url``)."""
        return psycopg_url(value) if isinstance(value, str) else value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        """Accept ``debug`` as readily as ``DEBUG`` from the environment."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("environment", mode="before")
    @classmethod
    def _normalize_environment(cls, value: object) -> object:
        """Accept ``Production`` as readily as ``production``."""
        if isinstance(value, str):
            return value.strip().lower()
        return value


def psycopg_url(url: str) -> str:
    """Point a bare ``postgresql://`` or ``postgres://`` URL at psycopg 3.

    Managed Postgres providers hand out the bare scheme, which SQLAlchemy maps
    to psycopg2, a driver this service does not install. The rest of the URL,
    query string included (``sslmode=require``), is kept; any other URL is
    returned unchanged.

    Args:
        url: A database URL.

    Returns:
        The URL with the ``postgresql+psycopg`` scheme if it was bare Postgres.
    """
    scheme, separator, rest = url.partition("://")
    if separator and scheme in {"postgresql", "postgres"}:
        return f"postgresql+psycopg://{rest}"
    return url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance.

    Cached so the environment is read once. Call ``get_settings.cache_clear()``
    in tests that need to re-read a patched environment.

    Raises:
        pydantic.ValidationError: if a required variable is missing.
    """
    return Settings()
