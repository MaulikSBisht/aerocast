"""``scripts/backfill.py``: long ingests in short chunks, then forecast and drift (PLAN.md 7.5)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from itertools import pairwise

import backfill
import httpx
import pytest
import respx

URL = "https://aerocast.example"
TOKEN = "test-token"  # noqa: S105 - a fake bearer for mocked requests
END = date(2026, 12, 18)


def _client() -> httpx.Client:
    return httpx.Client(base_url=URL, headers={"Authorization": f"Bearer {TOKEN}"})


def _ingest_ok(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(
        200,
        json={
            "start_date": body["start_date"],
            "end_date": body["end_date"],
            "rows_upserted": 10,
            "days_without_file": [],
            "unresolved_readings": {},
        },
    )


def test_chunks_cover_range_exactly_once() -> None:
    start = END - timedelta(days=364)

    spans = backfill.chunks(start, END, chunk_days=14)

    assert spans[0][0] == start and spans[-1][1] == END
    assert all(b[0] == a[1] + timedelta(days=1) for a, b in pairwise(spans))
    assert sum((last - first).days + 1 for first, last in spans) == 365
    assert len(spans) == 27


def test_chunks_single_day() -> None:
    assert backfill.chunks(END, END, chunk_days=14) == [(END, END)]


def test_chunk_never_exceeds_ingest_max_days() -> None:
    with pytest.raises(ValueError, match="92"):
        backfill.chunks(END - timedelta(days=200), END, chunk_days=93)
    with pytest.raises(ValueError):
        backfill.chunks(END, END, chunk_days=0)
    with pytest.raises(ValueError):
        backfill.chunks(END, END - timedelta(days=1), chunk_days=14)


@respx.mock(base_url=URL)
def test_backfill_calls_ingest_then_forecast_then_drift(respx_mock: respx.MockRouter) -> None:
    order: list[str] = []
    respx_mock.post("/internal/ingest").mock(
        side_effect=lambda request: order.append("ingest") or _ingest_ok(request)
    )
    respx_mock.post("/internal/forecast").mock(
        side_effect=lambda _: order.append("forecast") or httpx.Response(201, json={"status": "ok"})
    )
    respx_mock.post("/internal/drift").mock(
        side_effect=lambda _: order.append("drift") or httpx.Response(200, json={"results": []})
    )

    with _client() as client:
        report = backfill.run_backfill(
            client, start=END - timedelta(days=29), end=END, chunk_days=14, pause=0
        )

    assert order == ["ingest", "ingest", "ingest", "forecast", "drift"]
    assert report.rows_upserted == 30
    assert report.forecast_status == 201
    assert report.ok


@respx.mock(base_url=URL)
def test_backfill_reports_refused_forecast_and_still_runs_drift(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("/internal/ingest").mock(side_effect=_ingest_ok)
    respx_mock.post("/internal/forecast").mock(
        return_value=httpx.Response(
            422, json={"error": {"code": "insufficient_data", "message": "slot 3 dark"}}
        )
    )
    drift = respx_mock.post("/internal/drift").mock(return_value=httpx.Response(200, json={}))

    with _client() as client:
        report = backfill.run_backfill(client, start=END, end=END, chunk_days=14, pause=0)

    assert drift.called
    assert report.forecast_status == 422
    assert "insufficient_data" in report.forecast_detail
    assert report.ok


@respx.mock(base_url=URL)
def test_backfill_retries_a_failed_chunk_once(respx_mock: respx.MockRouter) -> None:
    calls = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("proxy closed the request")
        return _ingest_ok(request)

    respx_mock.post("/internal/ingest").mock(side_effect=flaky)
    respx_mock.post("/internal/forecast").mock(return_value=httpx.Response(201, json={}))
    respx_mock.post("/internal/drift").mock(return_value=httpx.Response(200, json={}))

    with _client() as client:
        report = backfill.run_backfill(client, start=END, end=END, chunk_days=14, pause=0)

    assert calls["n"] == 2
    assert report.ok


@respx.mock(base_url=URL, assert_all_called=False)
def test_backfill_stops_when_a_chunk_fails_twice(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("/internal/ingest").mock(return_value=httpx.Response(502, text="upstream"))
    forecast = respx_mock.post("/internal/forecast")

    with _client() as client, pytest.raises(backfill.BackfillError, match="502"):
        backfill.run_backfill(client, start=END, end=END, chunk_days=14, pause=0)
    assert not forecast.called


@respx.mock(base_url=URL)
def test_backfill_drift_failure_is_not_ok(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("/internal/ingest").mock(side_effect=_ingest_ok)
    respx_mock.post("/internal/forecast").mock(return_value=httpx.Response(201, json={}))
    respx_mock.post("/internal/drift").mock(return_value=httpx.Response(500, text="boom"))

    with _client() as client:
        report = backfill.run_backfill(client, start=END, end=END, chunk_days=14, pause=0)

    assert not report.ok
    assert report.drift_status == 500


def test_main_requires_the_token_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERNAL_TOKEN", raising=False)

    assert backfill.main(["--url", URL, "--end", END.isoformat(), "--days", "1"]) == 2


@respx.mock(base_url=URL)
def test_main_sends_the_bearer_token_and_exits_zero(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INTERNAL_TOKEN", TOKEN)
    ingest = respx_mock.post("/internal/ingest").mock(side_effect=_ingest_ok)
    respx_mock.post("/internal/forecast").mock(return_value=httpx.Response(201, json={}))
    respx_mock.post("/internal/drift").mock(return_value=httpx.Response(200, json={}))

    argv = ["--url", URL, "--end", END.isoformat(), "--days", "20", "--pause", "0"]

    assert backfill.main(argv) == 0
    assert ingest.call_count == 2
    assert ingest.calls[0].request.headers["Authorization"] == f"Bearer {TOKEN}"
    first = json.loads(ingest.calls[0].request.content)
    assert first == {"start_date": "2026-11-29", "end_date": "2026-12-12"}


def test_default_end_is_the_lag_before_today_ist() -> None:
    assert backfill.default_end(today=date(2026, 12, 24), lag_days=4) == date(2026, 12, 20)
