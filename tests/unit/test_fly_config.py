"""``fly.toml`` matches the image and keeps secrets out of the repo (PLAN.md 7.1)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SECRET_NAMES = {"DATABASE_URL", "REDIS_URL", "INTERNAL_TOKEN"}


@pytest.fixture(scope="module")
def fly() -> dict[str, Any]:
    return tomllib.loads((ROOT / "fly.toml").read_text(encoding="utf-8"))


def test_fly_release_command_is_alembic_upgrade_head(fly: dict[str, Any]) -> None:
    assert fly["deploy"]["release_command"] == "alembic upgrade head"


def test_fly_internal_port_matches_dockerfile(fly: dict[str, Any]) -> None:
    exposed = re.search(r"^EXPOSE (\d+)$", (ROOT / "Dockerfile").read_text("utf-8"), re.M)

    assert exposed is not None
    assert fly["http_service"]["internal_port"] == int(exposed.group(1))


def test_fly_health_check_path_is_health(fly: dict[str, Any]) -> None:
    (check,) = fly["http_service"]["checks"]

    assert (check["method"], check["path"]) == ("GET", "/health")


def test_fly_env_contains_no_secret_names(fly: dict[str, Any]) -> None:
    assert not SECRET_NAMES & set(fly["env"])
    assert fly["env"]["MODEL_RELEASE_TAG"].startswith("model-v")


def test_fly_min_machines_running_is_one(fly: dict[str, Any]) -> None:
    service = fly["http_service"]

    assert service["min_machines_running"] == 1
    assert service["auto_stop_machines"] == "off"


def test_fly_metrics_block_scrapes_metrics_path(fly: dict[str, Any]) -> None:
    assert fly["metrics"] == {"port": fly["http_service"]["internal_port"], "path": "/metrics"}


def test_fly_trusts_the_fly_client_ip_header(fly: dict[str, Any]) -> None:
    assert fly["env"]["CLIENT_IP_HEADER"] == "Fly-Client-IP"


def test_fly_model_release_matches_manifest(fly: dict[str, Any]) -> None:
    manifest = (ROOT / "models" / "manifest.json").read_text(encoding="utf-8")

    assert f'"release_tag": "{fly["env"]["MODEL_RELEASE_TAG"]}"' in manifest
