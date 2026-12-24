"""Tier 1 unit tests for aerocast.config."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from aerocast.config import Settings, get_settings, psycopg_url

REQUIRED_ENV = {
    "DATABASE_URL": "postgresql+psycopg://user:pw@localhost:5432/aerocast",
    "REDIS_URL": "redis://localhost:6379/0",
    "INTERNAL_TOKEN": "test-internal-token",
    "MODEL_RELEASE_TAG": "model-v1.0.0",
}


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> None:
    get_settings.cache_clear()


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remove every aerocast variable so no developer .env leaks into a test."""
    optional = (
        "LOG_LEVEL",
        "ENVIRONMENT",
        "MODEL_DIR",
        "OPENAQ_API_KEY",
        "OPENAQ_ARCHIVE_URL",
        "INGEST_LAG_DAYS",
        "INGEST_MAX_DAYS",
    )
    for key in (*REQUIRED_ENV, *optional):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_settings_all_required_vars_present_loads_values(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    settings = Settings(_env_file=None)

    assert settings.database_url.get_secret_value() == REQUIRED_ENV["DATABASE_URL"]
    assert settings.redis_url.get_secret_value() == REQUIRED_ENV["REDIS_URL"]
    assert settings.internal_token.get_secret_value() == REQUIRED_ENV["INTERNAL_TOKEN"]
    assert settings.model_release_tag == REQUIRED_ENV["MODEL_RELEASE_TAG"]


@pytest.mark.parametrize("missing", sorted(REQUIRED_ENV))
def test_settings_missing_required_var_raises_validation_error(
    clean_env: pytest.MonkeyPatch, missing: str
) -> None:
    for key, value in REQUIRED_ENV.items():
        if key != missing:
            clean_env.setenv(key, value)

    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None)

    assert missing.lower() in str(excinfo.value).lower()


def test_settings_log_level_defaults_to_info(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    assert Settings(_env_file=None).log_level == "INFO"


def test_settings_environment_defaults_to_development(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    assert Settings(_env_file=None).environment == "development"


def test_settings_lowercase_log_level_is_normalized_to_upper(
    clean_env: pytest.MonkeyPatch,
) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)
    clean_env.setenv("LOG_LEVEL", "debug")

    assert Settings(_env_file=None).log_level == "DEBUG"


def test_settings_invalid_log_level_raises_validation_error(
    clean_env: pytest.MonkeyPatch,
) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)
    clean_env.setenv("LOG_LEVEL", "CHATTY")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_invalid_environment_raises_validation_error(
    clean_env: pytest.MonkeyPatch,
) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)
    clean_env.setenv("ENVIRONMENT", "moon-base")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_secrets_are_not_exposed_in_repr(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    rendered = repr(Settings(_env_file=None))

    assert REQUIRED_ENV["INTERNAL_TOKEN"] not in rendered
    assert REQUIRED_ENV["DATABASE_URL"] not in rendered
    assert REQUIRED_ENV["REDIS_URL"] not in rendered


def test_get_settings_returns_same_cached_instance(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    assert get_settings() is get_settings()


def test_settings_non_string_log_level_is_passed_through_and_rejected(
    clean_env: pytest.MonkeyPatch,
) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    with pytest.raises(ValidationError):
        # type: ignore[arg-type] -- passing a wrong type is the point of this test
        Settings(_env_file=None, log_level=17)  # type: ignore[arg-type]


def test_settings_non_string_environment_is_passed_through_and_rejected(
    clean_env: pytest.MonkeyPatch,
) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    with pytest.raises(ValidationError):
        # type: ignore[arg-type] -- passing a wrong type is the point of this test
        Settings(_env_file=None, environment=17)  # type: ignore[arg-type]


def test_settings_model_dir_defaults_to_the_models_directory(
    clean_env: pytest.MonkeyPatch,
) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    assert Settings(_env_file=None).model_dir == Path("models")


def test_settings_model_dir_is_read_from_the_environment(
    clean_env: pytest.MonkeyPatch,
) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)
    clean_env.setenv("MODEL_DIR", "/srv/artifacts")

    assert Settings(_env_file=None).model_dir == Path("/srv/artifacts")


def test_settings_does_not_require_openaq_api_key(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    assert not hasattr(Settings(_env_file=None), "openaq_api_key")


def test_settings_archive_url_defaults_to_public_bucket(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    url = str(Settings(_env_file=None).openaq_archive_url)

    assert url.rstrip("/") == "https://openaq-data-archive.s3.amazonaws.com"


def test_settings_ingest_defaults_are_four_and_ninety_two(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    settings = Settings(_env_file=None)

    assert settings.ingest_lag_days == 4
    assert settings.ingest_max_days == 92


def test_settings_ingest_values_read_from_environment(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)
    clean_env.setenv("INGEST_LAG_DAYS", "3")
    clean_env.setenv("INGEST_MAX_DAYS", "40")

    settings = Settings(_env_file=None)

    assert (settings.ingest_lag_days, settings.ingest_max_days) == (3, 40)


@pytest.mark.parametrize(("key", "value"), [("INGEST_MAX_DAYS", "0"), ("INGEST_LAG_DAYS", "-1")])
def test_settings_rejects_out_of_range_ingest_values(
    clean_env: pytest.MonkeyPatch, key: str, value: str
) -> None:
    for required, setting in REQUIRED_ENV.items():
        clean_env.setenv(required, setting)
    clean_env.setenv(key, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("scheme", ["postgresql", "postgres"])
def test_settings_rewrites_plain_postgresql_url_to_psycopg(
    clean_env: pytest.MonkeyPatch, scheme: str
) -> None:
    """Neon hands out ``postgresql://``; SQLAlchemy would pick the absent psycopg2."""
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)
    clean_env.setenv("DATABASE_URL", f"{scheme}://user:pw@db.example:5432/aerocast")

    settings = Settings(_env_file=None)

    assert (
        settings.database_url.get_secret_value()
        == "postgresql+psycopg://user:pw@db.example:5432/aerocast"
    )


def test_settings_keeps_query_string_when_rewriting(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)
    clean_env.setenv("DATABASE_URL", "postgresql://user:pw@ep-x.neon.tech/aerocast?sslmode=require")

    settings = Settings(_env_file=None)

    assert settings.database_url.get_secret_value() == (
        "postgresql+psycopg://user:pw@ep-x.neon.tech/aerocast?sslmode=require"
    )


def test_settings_leaves_an_explicit_driver_alone(clean_env: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        clean_env.setenv(key, value)

    settings = Settings(_env_file=None)

    assert settings.database_url.get_secret_value() == REQUIRED_ENV["DATABASE_URL"]


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("postgresql://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgres://u:p@h/db?sslmode=require", "postgresql+psycopg://u:p@h/db?sslmode=require"),
        ("postgresql+psycopg://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("sqlite:///x.db", "sqlite:///x.db"),
    ],
)
def test_psycopg_url_rewrites_only_bare_postgres_schemes(given: str, expected: str) -> None:
    assert psycopg_url(given) == expected
