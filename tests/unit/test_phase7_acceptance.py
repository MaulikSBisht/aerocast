"""Phase 7 acceptance: deploy configuration, smoke check, cron, backfill, alerts.

Written first, before 7.1, and confirmed failing; each test joins this file in
the subphase that makes it pass, so the suite stays green on every commit.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import httpx
import respx
import smoke_check

ROOT = Path(__file__).resolve().parents[2]
URL = "https://aerocast.example"


def _manifest_version() -> str:
    manifest = json.loads((ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))
    return str(manifest["model_version"])


def _smoke(version: str) -> int:
    with respx.mock(base_url=URL, assert_all_called=False) as mock:
        mock.get("/ready").mock(return_value=httpx.Response(200, json={"status": "ready"}))
        mock.get("/model-info").mock(return_value=httpx.Response(200, json={"version": version}))
        return smoke_check.main(["--url", URL, "--timeout", "1", "--interval", "0"])


def test_phase7_smoke_check_passes_when_live_version_matches_manifest() -> None:
    assert _smoke(_manifest_version()) == 0


def test_phase7_smoke_check_fails_on_version_mismatch() -> None:
    assert _smoke("0.0.0-not-the-pinned-one") != 0


def test_phase7_fly_config_runs_migrations_and_checks_health() -> None:
    fly = tomllib.loads((ROOT / "fly.toml").read_text(encoding="utf-8"))

    assert fly["deploy"]["release_command"] == "alembic upgrade head"
    assert [check["path"] for check in fly["http_service"]["checks"]] == ["/health"]
