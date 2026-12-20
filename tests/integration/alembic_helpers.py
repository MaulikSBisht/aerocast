"""Shared Alembic wiring for tier 2 tests."""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config

REPO_ROOT = Path(__file__).resolve().parents[2]


def alembic_config(url: str) -> Config:
    """Build an Alembic config pointed at a specific database.

    Args:
        url: SQLAlchemy URL the migrations should run against.

    Returns:
        A config whose script location is this repo's ``alembic/`` directory.
    """
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    # ConfigParser treats '%' as interpolation, and a URL-encoded password can
    # legitimately contain one.
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config
