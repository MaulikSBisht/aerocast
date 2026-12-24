"""Tier 4: the post-deploy smoke check (PLAN.md 7.3, spec section 9)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
import smoke_check

URL = "https://aerocast.example"


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "model_version": "1.0.0",
                "release_tag": "model-v1.0.0",
                "base_url": "https://example.invalid/releases",
                "artifacts": {"aqi_model.onnx": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    return path


def _argv(manifest: Path, timeout: str = "1") -> list[str]:
    return ["--url", URL, "--manifest", str(manifest), "--timeout", timeout, "--interval", "0"]


@respx.mock(base_url=URL)
def test_smoke_ready_retries_until_200(respx_mock: respx.MockRouter, manifest: Path) -> None:
    ready = respx_mock.get("/ready").mock(
        side_effect=[
            httpx.ConnectError("machine starting"),
            httpx.Response(503, json={"status": "not_ready"}),
            httpx.Response(200, json={"status": "ready"}),
        ]
    )
    respx_mock.get("/model-info").mock(return_value=httpx.Response(200, json={"version": "1.0.0"}))

    assert smoke_check.main(_argv(manifest, timeout="30")) == 0
    assert ready.call_count == 3


@respx.mock(base_url=URL, assert_all_called=False)
def test_smoke_ready_timeout_exits_nonzero(
    respx_mock: respx.MockRouter, manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    respx_mock.get("/ready").mock(return_value=httpx.Response(503, json={"status": "not_ready"}))
    info = respx_mock.get("/model-info")

    assert smoke_check.main(_argv(manifest, timeout="0")) == 1
    assert not info.called
    assert "/ready" in capsys.readouterr().err


@respx.mock(base_url=URL)
def test_smoke_version_mismatch_exits_nonzero(
    respx_mock: respx.MockRouter, manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    respx_mock.get("/ready").mock(return_value=httpx.Response(200, json={"status": "ready"}))
    respx_mock.get("/model-info").mock(return_value=httpx.Response(200, json={"version": "0.9.0"}))

    assert smoke_check.main(_argv(manifest)) == 1
    err = capsys.readouterr().err
    assert "0.9.0" in err and "1.0.0" in err


@respx.mock(base_url=URL)
def test_smoke_success_exits_zero(
    respx_mock: respx.MockRouter, manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    respx_mock.get("/ready").mock(return_value=httpx.Response(200, json={"status": "ready"}))
    respx_mock.get("/model-info").mock(return_value=httpx.Response(200, json={"version": "1.0.0"}))

    assert smoke_check.main(_argv(manifest)) == 0
    assert "1.0.0" in capsys.readouterr().out


@respx.mock(base_url=URL)
def test_smoke_model_info_error_exits_nonzero(respx_mock: respx.MockRouter, manifest: Path) -> None:
    respx_mock.get("/ready").mock(return_value=httpx.Response(200, json={"status": "ready"}))
    respx_mock.get("/model-info").mock(return_value=httpx.Response(500, text="boom"))

    assert smoke_check.main(_argv(manifest)) == 1


def test_smoke_unreadable_manifest_exits_two(tmp_path: Path) -> None:
    missing = tmp_path / "absent.json"

    assert smoke_check.main(["--url", URL, "--manifest", str(missing)]) == 2


def test_smoke_strips_trailing_slash_from_url(manifest: Path) -> None:
    with respx.mock(base_url=URL) as mock:
        mock.get("/ready").mock(return_value=httpx.Response(200, json={"status": "ready"}))
        mock.get("/model-info").mock(return_value=httpx.Response(200, json={"version": "1.0.0"}))
        argv = ["--url", URL + "/", "--manifest", str(manifest), "--interval", "0"]

        assert smoke_check.main(argv) == 0
