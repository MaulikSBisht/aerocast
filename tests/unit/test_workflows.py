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
