"""FastAPI dependencies shared by the public and internal routers."""

from __future__ import annotations

from datetime import date

from aerocast.core.clock import today_ist


def today_ist_dependency() -> date:
    """Today's IST date, as a dependency tests can override."""
    return today_ist()
