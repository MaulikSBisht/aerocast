"""Download the pinned model release and verify it.

The release named in ``models/manifest.json`` is fetched artifact by artifact
and checked against the SHA256 recorded there. A mismatch is fatal: serving a
model that is not the one the checksums describe is worse than not serving at
all, so nothing partial is left on disk.

Usage:
    python scripts/fetch_model.py [--manifest PATH] [--output DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "models" / "manifest.json"
DEFAULT_OUTPUT = REPO_ROOT / "models"

MANIFEST_FILE = "manifest.json"
TIMEOUT_SECONDS = 120.0
CHUNK_BYTES = 1 << 16


class ChecksumMismatchError(RuntimeError):
    """A downloaded artifact did not match its recorded SHA256."""


class Manifest(BaseModel):
    """The pinned release description committed at ``models/manifest.json``."""

    # `model_version` collides with pydantic's reserved `model_` namespace.
    model_config = ConfigDict(frozen=True, protected_namespaces=(), extra="allow")

    model_version: str = Field(min_length=1)
    release_tag: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    artifacts: dict[str, str]

    @field_validator("artifacts")
    @classmethod
    def _require_artifacts(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject a manifest that names no artifact to download."""
        if not value:
            raise ValueError("manifest lists no artifacts")
        return value

    def artifact_url(self, name: str) -> str:
        """Return the download URL for one artifact.

        Args:
            name: Artifact filename.

        Returns:
            The absolute URL.
        """
        return f"{self.base_url.rstrip('/')}/{name}"


def load_manifest(path: Path) -> Manifest:
    """Read and validate the manifest.

    Args:
        path: Path to ``manifest.json``.

    Returns:
        The parsed manifest.

    Raises:
        FileNotFoundError: if the manifest does not exist.
        ValueError: if the manifest is malformed or names no artifacts.
    """
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    return Manifest.model_validate(json.loads(path.read_text(encoding="utf-8")))


def sha256_of(path: Path) -> str:
    """Return the SHA256 of a file, read in chunks.

    Args:
        path: File to hash.

    Returns:
        The lowercase hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _download(client: httpx.Client, url: str, destination: Path) -> None:
    """Stream one artifact to disk.

    Raises:
        httpx.HTTPStatusError: if the server did not return success.
    """
    with client.stream("GET", url, timeout=TIMEOUT_SECONDS, follow_redirects=True) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_bytes(CHUNK_BYTES):
                handle.write(chunk)


def fetch_bundle(
    manifest: Manifest, destination: Path, *, client: httpx.Client | None = None
) -> list[str]:
    """Download and verify every artifact in the manifest.

    An artifact already present with the right checksum is left alone, so a
    rebuild or a retried job does not re-download the model.

    Args:
        manifest: The pinned release description.
        destination: Directory to write into. Created if absent.
        client: HTTP client to use. One is created when omitted.

    Returns:
        The artifact names that are present and verified.

    Raises:
        ChecksumMismatchError: if a downloaded artifact fails verification.
        httpx.HTTPStatusError: if a download returns a non-success status.
    """
    destination.mkdir(parents=True, exist_ok=True)
    owned_client = client is None
    http = client or httpx.Client()

    verified: list[str] = []
    try:
        for name, expected in manifest.artifacts.items():
            target = destination / name

            if target.is_file() and sha256_of(target) == expected:
                verified.append(name)
                continue

            # Download beside the target, so a failed verification never
            # leaves a plausible-looking bad artifact in place.
            staged = target.with_suffix(target.suffix + ".part")
            _download(http, manifest.artifact_url(name), staged)

            actual = sha256_of(staged)
            if actual != expected:
                staged.unlink(missing_ok=True)
                raise ChecksumMismatchError(f"{name}: expected sha256 {expected}, got {actual}")

            staged.replace(target)
            verified.append(name)
    finally:
        if owned_client:
            http.close()

    # The registry reads the pinned version from here, so the bundle must be
    # self-describing wherever it is copied to.
    (destination / MANIFEST_FILE).write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return verified


def main(argv: list[str] | None = None) -> int:
    """Fetch the pinned release from the command line.

    Args:
        argv: Arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` on success, ``1`` on a checksum mismatch, ``2`` on a transport
        or manifest error.
    """
    parser = argparse.ArgumentParser(description="Download and verify the pinned model release.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"fetching release {manifest.release_tag} into {args.output}")
    try:
        verified = fetch_bundle(manifest, args.output)
    except ChecksumMismatchError as error:
        print(f"CHECKSUM MISMATCH: {error}", file=sys.stderr)
        return 1
    except httpx.HTTPError as error:
        print(f"download failed: {error}", file=sys.stderr)
        return 2

    for name in verified:
        print(f"  verified {name}")
    print(f"{len(verified)} artifact(s) verified against {args.manifest.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
