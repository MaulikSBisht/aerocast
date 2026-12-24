"""Structure of the deploy, daily and backfill workflows (PLAN.md 7.4, 7.5)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _load(name: str) -> dict[str, Any]:
    loaded: dict[Any, Any] = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # YAML 1.1 reads the bare key `on` as the boolean True.
    if True in loaded:
        loaded["on"] = loaded.pop(True)
    return loaded


def _steps(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def _index(steps: list[dict[str, Any]], fragment: str) -> int:
    matches = [i for i, step in enumerate(steps) if fragment in str(step.get("run", ""))]
    assert len(matches) == 1, f"expected one step running {fragment!r}, found {len(matches)}"
    return matches[0]


@pytest.fixture(scope="module")
def deploy() -> dict[str, Any]:
    return _load("deploy.yml")


def test_deploy_triggers_only_on_ci_success_on_main(deploy: dict[str, Any]) -> None:
    assert set(deploy["on"]) == {"workflow_run"}
    trigger = deploy["on"]["workflow_run"]
    assert (trigger["workflows"], trigger["types"], trigger["branches"]) == (
        ["ci"],
        ["completed"],
        ["main"],
    )
    (job,) = deploy["jobs"].values()
    assert "github.event.workflow_run.conclusion == 'success'" in job["if"]
    assert "github.event.workflow_run.event == 'push'" in job["if"]


def test_deploy_runs_smoke_check_after_flyctl_deploy(deploy: dict[str, Any]) -> None:
    steps = _steps(deploy)

    assert _index(steps, "flyctl deploy --remote-only") < _index(steps, "scripts/smoke_check.py")


def test_deploy_uses_secrets_not_literals(deploy: dict[str, Any]) -> None:
    steps = _steps(deploy)
    flyctl = steps[_index(steps, "flyctl deploy")]
    smoke = steps[_index(steps, "scripts/smoke_check.py")]

    # A reference to the GitHub secret, not a credential.
    assert flyctl["env"]["FLY_API_TOKEN"] == "${{ secrets.FLY_API_TOKEN }}"  # noqa: S105
    assert smoke["env"]["AEROCAST_URL"] == "${{ secrets.AEROCAST_URL }}"
    text = (WORKFLOWS / "deploy.yml").read_text(encoding="utf-8")
    assert "fly.dev" not in text
    assert not re.search(r"FlyV1 |fm[12]_[A-Za-z0-9]", text)


def test_deploy_checks_out_the_commit_ci_tested(deploy: dict[str, Any]) -> None:
    checkout = next(
        s for s in _steps(deploy) if str(s.get("uses", "")).startswith("actions/checkout")
    )

    assert checkout["with"]["ref"] == "${{ github.event.workflow_run.head_sha }}"


def test_deploy_never_cancels_a_running_deploy(deploy: dict[str, Any]) -> None:
    assert deploy["concurrency"] == {"group": "deploy", "cancel-in-progress": False}


def test_third_party_actions_are_pinned_to_a_commit(deploy: dict[str, Any]) -> None:
    for step in _steps(deploy):
        action = str(step.get("uses", ""))
        if action and not action.startswith("actions/"):
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", action), action


@pytest.fixture(scope="module")
def daily() -> dict[str, Any]:
    return _load("daily.yml")


def _calls(steps: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    return [(i, s) for i, s in enumerate(steps) if "/internal/" in str(s.get("run", ""))]


def test_daily_cron_is_0230_ist(daily: dict[str, Any]) -> None:
    """21:00 UTC is 02:30 IST (UTC+5:30)."""
    assert daily["on"]["schedule"] == [{"cron": "0 21 * * *"}]
    assert "workflow_dispatch" in daily["on"]


def test_daily_steps_ingest_forecast_drift_in_order(daily: dict[str, Any]) -> None:
    steps = _steps(daily)

    assert (
        _index(steps, "/internal/ingest")
        < _index(steps, "/internal/forecast")
        < _index(steps, "/internal/drift")
    )
    ingest = steps[_index(steps, "/internal/ingest")]
    assert " -d " not in str(ingest["run"]) and "--data" not in str(ingest["run"])


def test_daily_drift_runs_after_a_refused_forecast(daily: dict[str, Any]) -> None:
    steps = _steps(daily)
    forecast = steps[_index(steps, "/internal/forecast")]
    drift = steps[_index(steps, "/internal/drift")]

    assert forecast["continue-on-error"] is True
    assert "if" not in drift
    gate = next(s for s in steps if "steps.forecast.outcome" in str(s.get("if", "")))
    assert "steps.drift.outcome" in gate["if"]
    assert "exit 1" in gate["run"]
    assert steps.index(gate) > steps.index(drift)


def test_daily_uses_bearer_secret(daily: dict[str, Any]) -> None:
    (job,) = daily["jobs"].values()

    assert job["env"]["INTERNAL_TOKEN"] == "${{ secrets.INTERNAL_TOKEN }}"  # noqa: S105 - a secret reference
    assert job["env"]["AEROCAST_URL"] == "${{ secrets.AEROCAST_URL }}"
    for _, step in _calls(_steps(daily)):
        run = str(step["run"])
        assert "Authorization: Bearer $INTERNAL_TOKEN" in run
        assert "--fail-with-body" in run


def test_daily_failure_reuses_one_open_issue(daily: dict[str, Any]) -> None:
    report = next(s for s in _steps(daily) if s.get("if") == "failure()")
    run = str(report["run"])

    assert daily["permissions"]["issues"] == "write"
    assert "gh issue list" in run and "--label daily-failure" in run and "--state open" in run
    assert run.index("gh issue comment") < run.index("gh issue create")


def test_backfill_workflow_runs_the_script_from_dispatch_inputs() -> None:
    backfill = _load("backfill.yml")
    (job,) = backfill["jobs"].values()
    inputs = backfill["on"]["workflow_dispatch"]["inputs"]

    assert set(backfill["on"]) == {"workflow_dispatch"}
    assert {"days", "end", "chunk_days"} <= set(inputs)
    assert inputs["chunk_days"]["default"] == "14"
    assert job["env"]["INTERNAL_TOKEN"] == "${{ secrets.INTERNAL_TOKEN }}"  # noqa: S105 - a secret reference
    assert any("scripts/backfill.py" in str(step.get("run", "")) for step in job["steps"])
