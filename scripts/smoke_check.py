"""Tier 4 post-deploy smoke check (PLAN.md 7.3, spec section 9).

Polls ``/ready`` until the deployment answers 200, then requires the model it
serves (``/model-info`` ``version``) to be the one ``models/manifest.json``
pins. Any other outcome fails the deploy workflow.

Usage:
    python scripts/smoke_check.py --url URL [--manifest PATH] [--timeout 300]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx
from fetch_model import DEFAULT_MANIFEST, load_manifest

REQUEST_TIMEOUT_SECONDS = 10.0
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_INTERVAL_SECONDS = 5.0


class SmokeCheckError(RuntimeError):
    """The deployment is not ready in time or serves the wrong model."""


def wait_until_ready(client: httpx.Client, *, timeout: float, interval: float) -> None:
    """Poll ``/ready`` until it returns 200.

    A connection error or any other status counts as not ready yet. At least
    one attempt is made, even with a zero timeout.

    Args:
        client: A client whose base URL is the deployment.
        timeout: Seconds to keep trying.
        interval: Seconds between attempts.

    Raises:
        SmokeCheckError: ``/ready`` did not return 200 within ``timeout``.
    """
    deadline = time.monotonic() + timeout
    last = "no attempt"
    while True:
        try:
            response = client.get("/ready")
        except httpx.HTTPError as error:
            last = f"{type(error).__name__}: {error}"
        else:
            if response.status_code == httpx.codes.OK:
                return
            last = f"HTTP {response.status_code}: {response.text[:200]}"
        if time.monotonic() >= deadline:
            raise SmokeCheckError(f"/ready not 200 within {timeout:g} s (last: {last})")
        time.sleep(interval)


def served_version(client: httpx.Client) -> str:
    """Return the model version the deployment reports at ``/model-info``.

    Raises:
        SmokeCheckError: the request fails or the body has no version.
    """
    try:
        response = client.get("/model-info")
        response.raise_for_status()
        return str(response.json()["version"])
    except (httpx.HTTPError, ValueError, KeyError) as error:
        raise SmokeCheckError(f"/model-info failed: {error}") from error


def main(argv: list[str] | None = None) -> int:
    """Run the smoke check from the command line.

    Args:
        argv: Arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` when ready and serving the pinned model, ``1`` when not, ``2``
        when the manifest cannot be read.
    """
    parser = argparse.ArgumentParser(description="Check a deployment after release.")
    parser.add_argument("--url", required=True, help="the deployment's base URL")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_SECONDS)
    args = parser.parse_args(argv)

    try:
        expected = load_manifest(args.manifest).model_version
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    base_url = str(args.url).rstrip("/")
    try:
        with httpx.Client(base_url=base_url, timeout=REQUEST_TIMEOUT_SECONDS) as client:
            wait_until_ready(client, timeout=args.timeout, interval=args.interval)
            version = served_version(client)
    except SmokeCheckError as error:
        print(f"SMOKE CHECK FAILED: {error}", file=sys.stderr)
        return 1

    if version != expected:
        print(
            f"SMOKE CHECK FAILED: {base_url} serves model {version}, "
            f"but {args.manifest.name} pins {expected}",
            file=sys.stderr,
        )
        return 1
    print(f"smoke check passed: {base_url} is ready and serves model {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
