"""Phase 7 acceptance: deploy configuration, smoke check, cron, backfill, alerts.

Written first, before 7.1, and confirmed failing; each test joins this file in
the subphase that makes it pass, so the suite stays green on every commit.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Iterator
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import backfill
import httpx
import respx
import smoke_check
import yaml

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


def _run_lines(workflow: dict[str, Any]) -> Iterator[str]:
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            yield str(step.get("run", ""))


def test_phase7_daily_workflow_calls_ingest_forecast_drift_in_order() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "daily.yml").read_text("utf-8"))
    calls = [
        endpoint
        for line in _run_lines(workflow)
        for endpoint in ("/internal/ingest", "/internal/forecast", "/internal/drift")
        if endpoint in line
    ]

    assert calls == ["/internal/ingest", "/internal/forecast", "/internal/drift"]


def test_phase7_backfill_covers_a_year_in_short_chunks() -> None:
    end = date(2026, 12, 18)
    start = end - timedelta(days=364)

    spans = backfill.chunks(start, end, chunk_days=14)

    assert spans[0][0] == start and spans[-1][1] == end
    assert all((last - first).days + 1 <= 14 for first, last in spans)
    assert all(b[0] == a[1] + timedelta(days=1) for a, b in pairwise(spans))


def _exprs(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "expr" and isinstance(value, str):
                yield value
            yield from _exprs(value)
    elif isinstance(node, list):
        for item in node:
            yield from _exprs(item)


def test_phase7_drift_alert_excludes_co_under_v1() -> None:
    rules = yaml.safe_load((ROOT / "docs" / "grafana" / "alert-rules.yaml").read_text("utf-8"))
    drift = [expr for expr in _exprs(rules) if "aerocast_drift_breached" in expr]

    assert drift == ['min_over_time(aerocast_drift_breached{feature!="co"}[25h]) == 1']
