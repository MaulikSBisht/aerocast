"""Alembic environment.

The database URL is a secret, so it is never written into alembic.ini. It is
resolved, in order, from an ``-x url=`` argument, then the config set by a
caller such as the test suite, then ``DATABASE_URL`` via application settings.
A provider's bare ``postgresql://`` URL is pointed at psycopg 3 on every path.
"""

from __future__ import annotations

from alembic import context
from sqlalchemy import engine_from_config, pool

from aerocast.config import get_settings, psycopg_url
from aerocast.db.models import Base

config = context.config

target_metadata = Base.metadata


def _database_url() -> str:
    """Resolve the URL the migration should run against.

    Returns:
        A SQLAlchemy database URL.

    Raises:
        RuntimeError: if no URL can be resolved.
    """
    override = context.get_x_argument(as_dictionary=True).get("url")
    if override:
        return psycopg_url(str(override))

    configured = config.get_main_option("sqlalchemy.url")
    if configured:
        return psycopg_url(configured)

    settings = get_settings()
    url = settings.database_url.get_secret_value()
    if not url:
        raise RuntimeError("No database URL. Set DATABASE_URL, or pass -x url=... to alembic.")
    return url


def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting to a database."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live connection."""
    section = config.get_section(config.config_ini_section, {})
    # ConfigParser interpolation treats '%' specially, and a URL-encoded
    # password can contain one.
    section["sqlalchemy.url"] = _database_url().replace("%", "%%")

    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )
        with context.begin_transaction():
            context.run_migrations()

    connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
