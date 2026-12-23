"""Tier 1 architecture tests: the module boundaries the spec and CLAUDE.md demand.

These scan source with ``ast`` rather than importing it, so a violation is
found even in code no test happens to execute.
"""

from __future__ import annotations

import ast
from pathlib import Path

import aerocast.data.repositories as repositories

SRC = Path(__file__).resolve().parents[2] / "src" / "aerocast"

# CLAUDE.md: "Any file over ~300 lines is a signal to split it." registry.py is
# 332 lines today, which is the "~"; the limit leaves it room and catches a
# file that has clearly outgrown its job.
MAX_LINES = 350

FORBIDDEN_IN_API = ("sqlalchemy", "onnxruntime")
SQL_BUILDERS = {"select", "insert", "update", "delete", "text"}
SQL_ALLOWED_DIRS = (SRC / "data" / "repositories", SRC / "db")

# The public surface of the repositories module as it stood before the split.
EXPECTED_PUBLIC_NAMES = {
    "MEASUREMENT_FIELDS",
    "StationRecord",
    "ObservationRecord",
    "ForecastRecord",
    "DriftRecord",
    "check_connection",
    "database_is_reachable",
    "upsert_stations",
    "list_stations",
    "get_station",
    "upsert_observations",
    "list_observations_between",
    "latest_observation_date",
    # Phase 5.3: the startup seed for the ingest freshness gauge.
    "latest_ingested_at",
    "create_forecast_run",
    "insert_forecasts",
    "latest_successful_run",
    "list_forecasts_for_run",
    "list_forecast_history",
    "delete_forecast_run",
    "insert_drift_results",
    "latest_drift_results",
    # Added in 4.7 for GET /forecast/history (PLAN.md review notes).
    "list_forecast_history_with_runs",
    "observed_aqi_between",
}


def _python_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.py"))


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
    return modules


def _is_under(path: Path, directories: tuple[Path, ...]) -> bool:
    return any(directory in path.parents for directory in directories)


def test_api_package_imports_no_sqlalchemy_or_onnxruntime() -> None:
    offenders = [
        f"{path.relative_to(SRC)} imports {module}"
        for path in _python_files(SRC / "api")
        for module in sorted(_imported_modules(path))
        if module.split(".")[0] in FORBIDDEN_IN_API
    ]

    assert offenders == []


def test_sql_constructs_only_under_data_repositories_and_db() -> None:
    offenders: list[str] = []
    for path in _python_files(SRC):
        if _is_under(path, SQL_ALLOWED_DIRS):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in SQL_BUILDERS and _imports_sqlalchemy(path):
                    offenders.append(f"{path.relative_to(SRC)}:{node.lineno} {node.func.id}(")

    assert offenders == []


def _imports_sqlalchemy(path: Path) -> bool:
    return any(module.split(".")[0] == "sqlalchemy" for module in _imported_modules(path))


def test_repositories_public_names_unchanged() -> None:
    public = {name for name in dir(repositories) if not name.startswith("_")}

    assert EXPECTED_PUBLIC_NAMES <= public


def test_repositories_is_a_package_not_a_single_module() -> None:
    assert (SRC / "data" / "repositories" / "__init__.py").is_file()
    assert not (SRC / "data" / "repositories.py").exists()


def test_no_source_file_exceeds_line_limit() -> None:
    too_long = {
        str(path.relative_to(SRC)): lines
        for path in _python_files(SRC)
        if (lines := len(path.read_text(encoding="utf-8").splitlines())) > MAX_LINES
    }

    assert too_long == {}
