"""Phase 7 acceptance: deploy configuration, smoke check, cron, backfill, alerts.

Written first, before 7.1, and confirmed failing; each test joins this file in
the subphase that makes it pass, so the suite stays green on every commit.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_phase7_fly_config_runs_migrations_and_checks_health() -> None:
    fly = tomllib.loads((ROOT / "fly.toml").read_text(encoding="utf-8"))

    assert fly["deploy"]["release_command"] == "alembic upgrade head"
    assert [check["path"] for check in fly["http_service"]["checks"]] == ["/health"]
