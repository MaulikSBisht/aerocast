"""Tier 1 unit tests for the model fetcher.

Every HTTP call is mocked with respx. The real release is never contacted.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import httpx
import pytest
import respx
from fetch_model import (
    ChecksumMismatchError,
    Manifest,
    fetch_bundle,
    load_manifest,
    main,
    sha256_of,
)

BASE_URL = "https://example.test/releases/download/model-v9.9.9"

PAYLOADS: dict[str, bytes] = {
    "aqi_model.onnx": b"pretend onnx bytes",
    "A0_static.npy": b"pretend adjacency",
    "scaler.json": b'{"feat_min": []}',
}


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _manifest_dict() -> dict[str, object]:
    return {
        "model_version": "9.9.9",
        "release_tag": "model-v9.9.9",
        "source_repo": "https://example.test/repo",
        "base_url": BASE_URL,
        "opset": 17,
        "artifacts": {name: _digest(payload) for name, payload in PAYLOADS.items()},
    }


@pytest.fixture
def manifest_path(tmp_path: Path) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(_manifest_dict()), encoding="utf-8")
    return path


def _mock_release(router: respx.MockRouter, payloads: dict[str, bytes] | None = None) -> None:
    for name, payload in (payloads or PAYLOADS).items():
        router.get(f"{BASE_URL}/{name}").mock(return_value=httpx.Response(200, content=payload))


# --------------------------------------------------------------------------
# manifest and hashing
# --------------------------------------------------------------------------


def test_load_manifest_reads_the_pinned_release(manifest_path: Path) -> None:
    manifest = load_manifest(manifest_path)

    assert manifest.model_version == "9.9.9"
    assert manifest.release_tag == "model-v9.9.9"
    assert set(manifest.artifacts) == set(PAYLOADS)


def test_load_manifest_raises_for_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "absent.json")


def test_load_manifest_rejects_a_manifest_with_no_artifacts(tmp_path: Path) -> None:
    body = _manifest_dict()
    body["artifacts"] = {}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(body), encoding="utf-8")

    with pytest.raises(ValueError, match="artifact"):
        load_manifest(path)


def test_sha256_of_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "blob"
    path.write_bytes(b"abc")

    assert sha256_of(path) == hashlib.sha256(b"abc").hexdigest()


# --------------------------------------------------------------------------
# fetching
# --------------------------------------------------------------------------


@respx.mock
def test_fetch_bundle_downloads_every_artifact(manifest_path: Path, tmp_path: Path) -> None:
    _mock_release(respx.mock)
    destination = tmp_path / "models"

    fetched = fetch_bundle(load_manifest(manifest_path), destination)

    assert set(fetched) == set(PAYLOADS)
    for name, payload in PAYLOADS.items():
        assert (destination / name).read_bytes() == payload


@respx.mock
def test_fetch_bundle_fails_hard_on_a_checksum_mismatch(
    manifest_path: Path, tmp_path: Path
) -> None:
    corrupted = dict(PAYLOADS)
    corrupted["scaler.json"] = b"tampered"
    _mock_release(respx.mock, corrupted)

    with pytest.raises(ChecksumMismatchError, match=re.escape("scaler.json")):
        fetch_bundle(load_manifest(manifest_path), tmp_path / "models")


@respx.mock
def test_fetch_bundle_does_not_leave_a_corrupt_artifact_on_disk(
    manifest_path: Path, tmp_path: Path
) -> None:
    # A half-written bad artifact would be loaded happily on the next start.
    corrupted = dict(PAYLOADS)
    corrupted["scaler.json"] = b"tampered"
    _mock_release(respx.mock, corrupted)
    destination = tmp_path / "models"

    with pytest.raises(ChecksumMismatchError):
        fetch_bundle(load_manifest(manifest_path), destination)

    assert not (destination / "scaler.json").exists()


@respx.mock
def test_fetch_bundle_skips_an_artifact_already_present_and_verified(
    manifest_path: Path, tmp_path: Path
) -> None:
    destination = tmp_path / "models"
    destination.mkdir()
    (destination / "scaler.json").write_bytes(PAYLOADS["scaler.json"])
    _mock_release(respx.mock)

    fetch_bundle(load_manifest(manifest_path), destination)

    requested = {call.request.url.path.rsplit("/", 1)[-1] for call in respx.mock.calls}
    assert "scaler.json" not in requested


@respx.mock
def test_fetch_bundle_redownloads_an_artifact_whose_checksum_drifted(
    manifest_path: Path, tmp_path: Path
) -> None:
    destination = tmp_path / "models"
    destination.mkdir()
    (destination / "scaler.json").write_bytes(b"stale content")
    _mock_release(respx.mock)

    fetch_bundle(load_manifest(manifest_path), destination)

    assert (destination / "scaler.json").read_bytes() == PAYLOADS["scaler.json"]


@respx.mock
def test_fetch_bundle_raises_on_an_http_error(manifest_path: Path, tmp_path: Path) -> None:
    respx.mock.get(f"{BASE_URL}/aqi_model.onnx").mock(return_value=httpx.Response(404))

    with pytest.raises(httpx.HTTPStatusError):
        fetch_bundle(load_manifest(manifest_path), tmp_path / "models")


@respx.mock
def test_fetch_bundle_writes_the_manifest_alongside_the_artifacts(
    manifest_path: Path, tmp_path: Path
) -> None:
    # The registry reads the pinned version from manifest.json in the model
    # directory, so a fetched bundle must be self-describing.
    _mock_release(respx.mock)
    destination = tmp_path / "models"

    fetch_bundle(load_manifest(manifest_path), destination)

    written = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert written["model_version"] == "9.9.9"


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------


@respx.mock
def test_main_returns_zero_on_success(manifest_path: Path, tmp_path: Path) -> None:
    _mock_release(respx.mock)

    exit_code = main(["--manifest", str(manifest_path), "--output", str(tmp_path / "models")])

    assert exit_code == 0


@respx.mock
def test_main_returns_non_zero_on_a_checksum_mismatch(manifest_path: Path, tmp_path: Path) -> None:
    corrupted = dict(PAYLOADS)
    corrupted["aqi_model.onnx"] = b"tampered"
    _mock_release(respx.mock, corrupted)

    exit_code = main(["--manifest", str(manifest_path), "--output", str(tmp_path / "models")])

    assert exit_code != 0


def test_manifest_artifact_url_joins_base_and_name() -> None:
    manifest = Manifest.model_validate(_manifest_dict())

    assert manifest.artifact_url("scaler.json") == f"{BASE_URL}/scaler.json"
