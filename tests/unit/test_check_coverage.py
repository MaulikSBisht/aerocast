"""Tier 1 unit tests for the per-package coverage gate."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from check_coverage import (
    CoverageGateError,
    Gate,
    evaluate,
    load_gates,
    main,
    package_summary,
)


def _file_entry(
    *,
    covered_lines: int,
    num_statements: int,
    covered_branches: int = 0,
    num_branches: int = 0,
) -> dict[str, Any]:
    return {
        "summary": {
            "covered_lines": covered_lines,
            "num_statements": num_statements,
            "covered_branches": covered_branches,
            "num_branches": num_branches,
        }
    }


def _write_pyproject(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "pyproject.toml"
    path.write_text(body, encoding="utf-8")
    return path


def _write_coverage(tmp_path: Path, files: dict[str, Any]) -> Path:
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps({"files": files}), encoding="utf-8")
    return path


GATES_TOML = """
[tool.aerocast.coverage]
gates = [
    { package = "src/aerocast/core", minimum = 90 },
    { package = "src/aerocast/monitor", minimum = 100 },
]
"""


def test_load_gates_reads_every_declared_gate(tmp_path: Path) -> None:
    pyproject = _write_pyproject(tmp_path, GATES_TOML)

    assert load_gates(pyproject) == [
        Gate(package="src/aerocast/core", minimum=90.0),
        Gate(package="src/aerocast/monitor", minimum=100.0),
    ]


def test_load_gates_without_the_table_raises(tmp_path: Path) -> None:
    pyproject = _write_pyproject(tmp_path, "[tool.ruff]\nline-length = 100\n")

    with pytest.raises(CoverageGateError, match=re.escape("tool.aerocast.coverage")):
        load_gates(pyproject)


def test_package_summary_aggregates_statements_across_files() -> None:
    files = {
        "src/aerocast/data/repositories.py": _file_entry(covered_lines=8, num_statements=10),
        "src/aerocast/data/openaq.py": _file_entry(covered_lines=10, num_statements=10),
    }

    summary = package_summary(files, "src/aerocast/data")

    assert summary is not None
    assert summary.covered == 18
    assert summary.total == 20
    assert summary.percent == pytest.approx(90.0)


def test_package_summary_counts_branches_alongside_statements() -> None:
    files = {
        "src/aerocast/data/repositories.py": _file_entry(
            covered_lines=8, num_statements=10, covered_branches=1, num_branches=2
        )
    }

    summary = package_summary(files, "src/aerocast/data")

    assert summary is not None
    assert summary.covered == 9
    assert summary.total == 12
    assert summary.percent == pytest.approx(75.0)


def test_package_summary_normalizes_windows_path_separators() -> None:
    files = {"src\\aerocast\\data\\repositories.py": _file_entry(covered_lines=5, num_statements=5)}

    summary = package_summary(files, "src/aerocast/data")

    assert summary is not None
    assert summary.total == 5


def test_package_summary_returns_none_when_the_package_has_no_files() -> None:
    files = {"src/aerocast/api/routes.py": _file_entry(covered_lines=5, num_statements=5)}

    assert package_summary(files, "src/aerocast/core") is None


def test_package_summary_does_not_match_a_sibling_sharing_a_prefix() -> None:
    files = {"src/aerocast/database/models.py": _file_entry(covered_lines=5, num_statements=5)}

    assert package_summary(files, "src/aerocast/data") is None


def test_package_summary_of_a_package_with_no_statements_is_fully_covered() -> None:
    files = {"src/aerocast/core/__init__.py": _file_entry(covered_lines=0, num_statements=0)}

    summary = package_summary(files, "src/aerocast/core")

    assert summary is not None
    assert summary.percent == pytest.approx(100.0)


def test_evaluate_passes_a_package_that_meets_its_minimum() -> None:
    files = {"src/aerocast/data/repositories.py": _file_entry(covered_lines=9, num_statements=10)}

    results = evaluate(files, [Gate(package="src/aerocast/data", minimum=90.0)])

    assert [result.status for result in results] == ["OK"]
    assert results[0].failed is False


def test_evaluate_fails_a_package_below_its_minimum() -> None:
    files = {"src/aerocast/data/repositories.py": _file_entry(covered_lines=8, num_statements=10)}

    results = evaluate(files, [Gate(package="src/aerocast/data", minimum=90.0)])

    assert [result.status for result in results] == ["FAIL"]
    assert results[0].failed is True


def test_evaluate_reports_an_absent_package_without_failing() -> None:
    files = {"src/aerocast/api/routes.py": _file_entry(covered_lines=5, num_statements=5)}

    results = evaluate(files, [Gate(package="src/aerocast/core", minimum=90.0)])

    assert [result.status for result in results] == ["ABSENT"]
    assert results[0].failed is False


def test_main_returns_zero_when_every_gate_is_met(tmp_path: Path) -> None:
    pyproject = _write_pyproject(tmp_path, GATES_TOML)
    coverage = _write_coverage(
        tmp_path,
        {
            "src/aerocast/core/aqi.py": _file_entry(covered_lines=10, num_statements=10),
            "src/aerocast/monitor/logging.py": _file_entry(covered_lines=10, num_statements=10),
        },
    )

    assert main(["--coverage-json", str(coverage), "--pyproject", str(pyproject)]) == 0


def test_main_returns_one_when_a_gate_is_breached(tmp_path: Path) -> None:
    pyproject = _write_pyproject(tmp_path, GATES_TOML)
    coverage = _write_coverage(
        tmp_path,
        {
            "src/aerocast/core/aqi.py": _file_entry(covered_lines=1, num_statements=10),
            "src/aerocast/monitor/logging.py": _file_entry(covered_lines=10, num_statements=10),
        },
    )

    assert main(["--coverage-json", str(coverage), "--pyproject", str(pyproject)]) == 1


def test_main_reports_each_package_on_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pyproject = _write_pyproject(tmp_path, GATES_TOML)
    coverage = _write_coverage(
        tmp_path,
        {"src/aerocast/monitor/logging.py": _file_entry(covered_lines=10, num_statements=10)},
    )

    main(["--coverage-json", str(coverage), "--pyproject", str(pyproject)])

    output = capsys.readouterr().out
    assert "src/aerocast/monitor" in output
    assert "src/aerocast/core" in output


def test_main_raises_when_the_coverage_file_is_missing(tmp_path: Path) -> None:
    pyproject = _write_pyproject(tmp_path, GATES_TOML)

    with pytest.raises(CoverageGateError, match="coverage"):
        main(["--coverage-json", str(tmp_path / "absent.json"), "--pyproject", str(pyproject)])
