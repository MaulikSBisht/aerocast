# Observability

How aerocast's metrics get to Grafana, what the dashboard shows and what each
alert means. Spec section 7 lists the metrics; `src/aerocast/monitor/metrics.py`
defines them.

## How metrics flow

```
aerocast machine  --(Fly scrapes /metrics every 15 s)-->  Fly managed Prometheus
                                                              |
Grafana Cloud  <--(Prometheus data source, read-only Fly token)--+
```

- `fly.toml`'s `[metrics]` block (`port = 8000`, `path = "/metrics"`) tells Fly
  to scrape the app. Nothing else in the app changes, and `/metrics` is not
  scraped from the public internet.
- Fly adds the labels `app`, `region`, `host` and `instance` to every series.
  Fly's documentation says it overwrites app labels with those names; aerocast
  uses none of them.
- Fly keeps about 15 days of metrics (Fly's documentation). The dashboard's
  default range is 7 days and the longest alert window is 25 hours, so this is
  enough. History beyond it lives in Postgres: `forecast_runs` and
  `drift_runs`.
- Fly's Prometheus has no alerting of its own, so alerts run in Grafana Cloud.

## Setting up Grafana Cloud

1. Create a read-only Fly token: `fly tokens create readonly`. It prints a
   value starting `FlyV1 `. Treat it as a secret: it goes into Grafana only,
   never into the repo.
2. Find the org slug with `fly orgs list`.
3. In Grafana Cloud, go to Connections, then Data sources, then Add Prometheus:
   - URL: `https://api.fly.io/prometheus/<org-slug>/`
   - Under HTTP headers, add `Authorization` with the full token value,
     `FlyV1 fm2_...`.
   - Save and test. The test should report that the data source is working.
4. Go to Dashboards, then New, then Import, and upload
   `docs/grafana/aerocast-dashboard.json`. When asked for "Fly Prometheus",
   pick the data source from step 3.
5. Create the alert rules from `docs/grafana/alert-rules.yaml`. In Alerting,
   then Alert rules, add one Grafana-managed rule per entry, using the same
   query, labels and annotations, with an evaluation interval of 5 minutes.
   The file is in Prometheus rule format, so `promtool` can check and test it
   (see below). Then connect a contact point (email is enough) to
   `severity=critical` and `severity=warning`.

## Dashboard panels

| Panel | Query (short form) | What it tells you |
|---|---|---|
| Request rate by route | `rate(aerocast_http_requests_total[5m])` by `path` | Traffic per route template. Unmatched paths share one label, so a scan cannot explode the series count. |
| Error rate (5xx share) | 5xx rate / all requests | The share of requests that failed on the server side. It shows 0 rather than "No data" when there are no 5xx. |
| Request latency (public routes) | p50, p95, p99 of `aerocast_http_request_duration_seconds`, excluding `/internal/*` | Latency users see. The nightly jobs run for minutes and are left out. |
| Inference latency | p50, p95 of `aerocast_inference_duration_seconds` | ONNX run time per call. |
| Cache hit ratio (/forecast) | hits / (hits + misses), past hour | Redis read-through on `/forecast`. Each forecast run's new `run_id` drops it to a miss once. |
| Hours since last success | `time() - aerocast_{ingestion,forecast}_last_success_timestamp` | The nightly jobs' heartbeat. Alerts fire above 36 h. |
| Forecast lead days | `aerocast_forecast_lead_days` | How many forecast days are still in the future. The archive's lag keeps this at 3 to 4 (spec section 5). |
| Served model | `aerocast_model_info` | Version and checksum being served. |
| Forecast refusals (last day) | `increase(aerocast_input_guard_failures_total[1d])` by `reason` | Runs refused before inference: `insufficient_data` (a dark or sparse station, D14) or `input_out_of_range`. |
| Unresolved archive units (last day) | `increase(aerocast_unit_unresolved_total[1d])` by `pollutant` | Archive readings dropped because no unit rule fits them. |
| Drift PSI by feature | `aerocast_drift_psi` | The year's PSI against the training histogram. It counts towards a breach only with 90% of the year observed (spec section 6). |
| Drift z (30-day) by feature | `aerocast_drift_z` | Population-σ z of the 30-day mean. A breach is above 3. |
| Drift breached by feature | `aerocast_drift_breached` | 1 when the last drift run breached. CO shows here even though the alert ignores it. |

The drift gauges are restored from the latest `drift_runs` rows at startup, so
a deploy does not blank them (PLAN.md 7.2).

## Alerts

| Alert | Fires when | Severity | First response |
|---|---|---|---|
| `AerocastDriftBreached` | A feature other than CO has `breached = 1` throughout 25 h, which means two consecutive nightly runs | warning | Read that feature's latest `drift_runs.reason`. See the drift section of `docs/runbook.md`. |
| `AerocastIngestStale` | No successful ingest for 36 h | critical | Look at the open `daily-failure` issue and the daily run's log. |
| `AerocastForecastStale` | No successful forecast for 36 h | critical | Check whether it is a refusal (D14) or an error. See the forecast section of `docs/runbook.md`. |
| `AerocastInputGuardRefusals` | A forecast was refused in the past day | warning | The failed run's `failure_detail` names the station or value. |
| `AerocastNotScraped` | No `aerocast_model_info` series for 15 min | critical | The machine is down, or the `[metrics]` block is wrong. Run `fly status`. |

**CO is left out of the drift alert while model v1 is served** (user decision,
2026-12-24). v1's training CO is mostly filled in (spec section 15), so live
CO breaches every night and the alert would mean nothing. CO drift is still
computed, stored, set on the gauges and shown on the dashboard. Remove the
`feature!="co"` filter when the v2 model is served.

## Checking the rules

```
cd docs/grafana
promtool check rules alert-rules.yaml
promtool test rules alert-rules.test.yaml
```

Without a local Prometheus install, run the same commands through Docker:
`docker run --rm -v "$PWD:/t" -w /t --entrypoint promtool prom/prometheus:latest test rules alert-rules.test.yaml`.

The test feeds in synthetic series and checks these cases:
- CO breaching throughout never fires.
- pm25 breached across two runs fires.
- A single breach that clears does not fire.
- The ingest dead-man rule is quiet at 35 h and fires at 37 h.

`tests/unit/test_observability_config.py` checks that every metric and label
the dashboard and rules use is defined in `metrics.LABELS`, and that the
dashboard shows every metric.

## Logs

structlog writes JSON lines to stdout, each carrying `request_id`, `path`,
`status` and `duration_ms`. `fly logs` streams them.
