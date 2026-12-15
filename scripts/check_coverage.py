"""Enforce per-package coverage floors declared in pyproject.toml.

pytest-cov's ``--cov-fail-under`` is a single global number, which lets a
thoroughly tested package mask a thin one. The floors live in
``[tool.aerocast.coverage]`` and are enforced here, after pytest has written
``coverage.json``.

Usage:
    python scripts/check_coverage.py [--coverage-json PATH] [--pyproject PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


class CoverageGateError(RuntimeError):
    """The gate could not be evaluated: bad configuration or missing input."""


@dataclass(frozen=True)
class Gate:
    """A minimum coverage percentage required of one package."""

    package: str
    minimum: float


@dataclass(frozen=True)
class Summary:
    """Aggregated coverage for one package."""

    covered: int
    total: int

    @property
    def percent(self) -> float:
        """Percentage of measurable statements and branches that were covered.

        A package with nothing measurable counts as fully covered, matching
        how coverage.py reports an empty module.
        """
        if self.total == 0:
            return 100.0
        return self.covered / self.total * 100.0


@dataclass(frozen=True)
class Result:
    """The outcome of checking one gate."""

    gate: Gate
    summary: Summary | None

    @property
    def status(self) -> str:
        """``OK``, ``FAIL``, or ``ABSENT`` when the package has no files yet."""
        if self.summary is None:
            return "ABSENT"
        return "OK" if self.summary.percent >= self.gate.minimum else "FAIL"

    @property
    def failed(self) -> bool:
        """Whether this gate should fail the build."""
        return self.status == "FAIL"


def load_gates(pyproject: Path) -> list[Gate]:
    """Read the declared gates from ``[tool.aerocast.coverage]``.

    Args:
        pyproject: Path to ``pyproject.toml``.

    Returns:
        The declared gates, in file order.

    Raises:
        CoverageGateError: if the file or the table is missing, or an entry is
            malformed.
    """
    if not pyproject.is_file():
        raise CoverageGateError(f"pyproject not found: {pyproject}")

    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    table = config.get("tool", {}).get("aerocast", {}).get("coverage")
    if table is None or "gates" not in table:
        raise CoverageGateError(f"no [tool.aerocast.coverage] gates declared in {pyproject}")

    gates: list[Gate] = []
    for entry in table["gates"]:
        try:
            gates.append(Gate(package=str(entry["package"]), minimum=float(entry["minimum"])))
        except (KeyError, TypeError, ValueError) as exc:
            raise CoverageGateError(f"malformed coverage gate entry: {entry!r}") from exc
    return gates


def _normalize(path: str) -> str:
    """Render a coverage.json file key with forward slashes.

    coverage.py writes OS-native separators, so a gate declared with forward
    slashes would never match on Windows without this.
    """
    return path.replace("\\", "/")


def package_summary(files: Mapping[str, Any], package: str) -> Summary | None:
    """Aggregate coverage over every file belonging to one package.

    Args:
        files: The ``files`` mapping from ``coverage.json``.
        package: Package directory, with forward slashes, e.g.
            ``src/aerocast/data``.

    Returns:
        The aggregate, or ``None`` if the package contributed no files, which
        is the normal state of a package whose phase has not been built yet.
    """
    prefix = _normalize(package).rstrip("/") + "/"

    covered = 0
    total = 0
    matched = False
    for raw_path, entry in files.items():
        if not _normalize(raw_path).startswith(prefix):
            continue
        matched = True
        summary = entry["summary"]
        covered += summary["covered_lines"] + summary["covered_branches"]
        total += summary["num_statements"] + summary["num_branches"]

    return Summary(covered=covered, total=total) if matched else None


def evaluate(files: Mapping[str, Any], gates: Sequence[Gate]) -> list[Result]:
    """Check every gate against the coverage data.

    Args:
        files: The ``files`` mapping from ``coverage.json``.
        gates: The gates to enforce.

    Returns:
        One result per gate, in the order given.
    """
    return [Result(gate=gate, summary=package_summary(files, gate.package)) for gate in gates]


def format_report(results: Sequence[Result]) -> str:
    """Render the results as a fixed-width table.

    Args:
        results: The evaluated gates.

    Returns:
        The table, without a trailing newline.
    """
    width = max((len(result.gate.package) for result in results), default=20)
    lines = [f"{'package'.ljust(width)}  {'cover':>7}  {'min':>6}  status"]
    lines.append("-" * (width + 26))
    for result in results:
        actual = "-" if result.summary is None else f"{result.summary.percent:.1f}%"
        lines.append(
            f"{result.gate.package.ljust(width)}  {actual:>7}  "
            f"{result.gate.minimum:>5.0f}%  {result.status}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gate.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` if every gate is met, ``1`` otherwise.

    Raises:
        CoverageGateError: if the coverage report or configuration is missing.
    """
    parser = argparse.ArgumentParser(description="Enforce per-package coverage floors.")
    parser.add_argument(
        "--coverage-json",
        type=Path,
        default=REPO_ROOT / "coverage.json",
        help="Path to the coverage JSON report.",
    )
    parser.add_argument(
        "--pyproject",
        type=Path,
        default=REPO_ROOT / "pyproject.toml",
        help="Path to pyproject.toml holding the gate declarations.",
    )
    args = parser.parse_args(argv)

    coverage_path: Path = args.coverage_json
    if not coverage_path.is_file():
        raise CoverageGateError(
            f"coverage report not found: {coverage_path}. "
            "Run pytest with --cov-report=json:coverage.json first."
        )

    gates = load_gates(args.pyproject)
    files = json.loads(coverage_path.read_text(encoding="utf-8"))["files"]
    results = evaluate(files, gates)

    print(format_report(results))

    breached = [result for result in results if result.failed]
    if breached:
        print()
        for result in breached:
            assert result.summary is not None  # noqa: S101 -- FAIL implies a summary
            print(
                f"FAIL {result.gate.package}: {result.summary.percent:.1f}% "
                f"is below the required {result.gate.minimum:.0f}%"
            )
        return 1

    print("\nAll per-package coverage gates met.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CoverageGateError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
