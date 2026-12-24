"""The committed Grafana dashboard and alert rules match the metrics (PLAN.md 7.6)."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from aerocast.monitor.metrics import LABELS

GRAFANA = Path(__file__).resolve().parents[2] / "docs" / "grafana"
HISTOGRAMS = {"aerocast_http_request_duration_seconds", "aerocast_inference_duration_seconds"}
HISTOGRAM_SUFFIXES = ("_bucket", "_sum", "_count")
# Labels Fly's managed Prometheus adds to every scraped series.
FLY_LABELS = {"app", "region", "host", "instance"}
SELECTOR = re.compile(r"(aerocast_[a-z_]+)(?:\{([^}]*)\})?")


def _exprs(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "expr" and isinstance(value, str):
                yield value
            yield from _exprs(value)
    elif isinstance(node, list):
        for item in node:
            yield from _exprs(item)


def _family(name: str) -> str:
    for suffix in HISTOGRAM_SUFFIXES:
        base = name.removesuffix(suffix)
        if base != name and base in HISTOGRAMS:
            return base
    return name


def _check(expressions: list[str]) -> set[str]:
    """Assert every metric and label in the expressions exists; return the families."""
    assert expressions
    families: set[str] = set()
    for expr in expressions:
        for name, selector in SELECTOR.findall(expr):
            family = _family(name)
            assert family in LABELS, f"{name} in {expr!r} is not a defined metric"
            allowed = set(LABELS[family]) | FLY_LABELS | ({"le"} if family in HISTOGRAMS else set())
            for label in re.findall(r"(\w+)\s*(?:=~|!~|!=|=)", selector):
                assert label in allowed, f"{label!r} is not a label of {family}"
            families.add(family)
    return families


@pytest.fixture(scope="module")
def dashboard() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        (GRAFANA / "aerocast-dashboard.json").read_text(encoding="utf-8")
    )
    return loaded


@pytest.fixture(scope="module")
def rules() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(
        (GRAFANA / "alert-rules.yaml").read_text(encoding="utf-8")
    )
    return loaded


def test_dashboard_references_only_defined_metric_names(dashboard: dict[str, Any]) -> None:
    _check(list(_exprs(dashboard)))


def test_dashboard_shows_every_metric(dashboard: dict[str, Any]) -> None:
    assert _check(list(_exprs(dashboard))) == set(LABELS)


def test_dashboard_uses_an_importable_datasource_input(dashboard: dict[str, Any]) -> None:
    (source,) = dashboard["__inputs"]
    assert (source["name"], source["pluginId"]) == ("DS_PROMETHEUS", "prometheus")
    for panel in dashboard["panels"]:
        assert panel["datasource"] == {"type": "prometheus", "uid": "${DS_PROMETHEUS}"}


def test_alert_rules_reference_only_defined_metric_names(rules: dict[str, Any]) -> None:
    _check(list(_exprs(rules)))


def test_drift_alert_excludes_co_under_v1(rules: dict[str, Any]) -> None:
    """User decision 2026-12-24: v1's training CO makes CO breach every night."""
    (drift,) = [r for g in rules["groups"] for r in g["rules"] if "drift_breached" in r["expr"]]

    assert drift["expr"] == 'min_over_time(aerocast_drift_breached{feature!="co"}[25h]) == 1'
    assert "CO" in drift["annotations"]["description"]


def test_dead_man_alerts_fire_after_36_hours(rules: dict[str, Any]) -> None:
    exprs = {r["alert"]: r["expr"] for g in rules["groups"] for r in g["rules"]}

    for gauge in (
        "aerocast_ingestion_last_success_timestamp",
        "aerocast_forecast_last_success_timestamp",
    ):
        assert f"time() - {gauge} > 36 * 3600" in exprs.values()


def test_every_alert_has_a_summary_and_severity(rules: dict[str, Any]) -> None:
    for group in rules["groups"]:
        for rule in group["rules"]:
            assert rule["labels"]["severity"] in {"warning", "critical"}
            assert rule["annotations"]["summary"]
