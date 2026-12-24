# aerocast — Design Spec

**Date:** 2026-09-13
**Status:** Approved for implementation
**Amended:** 2026-12-17. The data source is the public OpenAQ S3 archive instead of the OpenAQ v3 API, because no API key is available. See §3, §5 "Data freshness", §8, §9 and §14.
**Amended:** 2026-12-17. `stations` gains `archive_name` and is seeded by a migration with the location IDs the training data came from. See §4 "Station mapping".
**Amended:** 2026-12-19. An audit found serving and training would disagree. Serving now copies training's preprocessing (`docs/specs/serving-fidelity.md`), an input guard refuses implausible windows, forecast responses name the true source station, and §15 lists the known limitations. See §5, §6 and §15.
**Owner:** Maulik Singh Bisht

---

## 1. Purpose

Take the published ST-GAT-Transformer-BiLSTM Delhi AQI forecasting model and run it as a deployed, monitored, continuously-operating inference service.

The research repo (`delhi-aqi-forecasting`) trains the model and produces artifacts. This repo consumes those artifacts and serves them. The two never share code or file paths.

### Success criteria

- Service is publicly reachable and stays up without manual intervention.
- Fresh observations are ingested daily; a new 7-day forecast is produced daily.
- README reports measured p50/p95 latency, throughput, image size, and a before/after inference optimization table with real numbers.
- CI blocks merge on lint, types, tests, and model-parity checks.
- Drift on incoming features is detected automatically and visible on a dashboard.

### Non-goals

- No training, retraining, or hyperparameter work in this repo.
- No user accounts, auth beyond a shared internal token, or multi-tenancy.
- No frontend beyond a minimal read-only page (optional, Phase 8).
- No Kubernetes. Single Fly.io machine.

---

## 2. Upstream artifact contract

Phase 0 runs in `delhi-aqi-forecasting`, not here. It produces a GitHub Release containing:

| Artifact | Description |
|---|---|
| `aqi_model.onnx` | Exported vectorized model, opset 17 |
| `A0_static.npy` | Static geographic adjacency, 10×10 float32 |
| `scaler.json` | Per-feature mean/std used at training time |
| `dataset_info.json` | `n_stations`, `n_features`, `window`, `horizon`, station ID→name map |
| `baseline_stats.json` | Per-feature training distribution: mean, std, and 10-bin histogram edges + counts, for drift comparison |
| `parity_fixture.npz` | One real input window and the reference PyTorch output, for the parity test |
| `SHA256SUMS` | Checksums for all of the above |

`aerocast` pins a release tag in `models/manifest.json` and downloads by URL at Docker build time, verifying checksums. Artifacts are never committed to this repo.

### Phase 0 tasks (upstream, done by hand)

1. Copy `checkpoints/best_model.pth`, `A0_static.npy`, `processed/dataset_info.json`, and the scaler out of the local working folder.
2. Vectorize `STGATTransformerBiLSTM.forward`:
   - Fold `W` into the batch dimension for the GAT, removing `for t in range(W)`.
   - Fold `N` into the batch dimension for the transformer encoder and BiLSTM decoder, removing `for n in range(N)`.
   - Batch the 4 GAT heads into a single grouped linear rather than a `ModuleList` loop.
3. Assert `torch.allclose(original(x, A0), vectorized(x, A0), atol=1e-5)` on at least 20 random inputs and on one real test window. Do not proceed until this passes.
4. Benchmark original vs vectorized on CPU, 100 runs, record mean and p95. These numbers go in the aerocast README.
5. Export to ONNX with static shapes `(1, 30, 10, 7)` and `(10, 10)`. Verify `onnxruntime` output matches PyTorch within `atol=1e-4`.
6. Generate `baseline_stats.json` from the training split.
7. Publish the release, record the tag.

> **Known issue to fix while in there:** `GATLayer.forward` masks with `A == 0`, but `A = alpha*A0 + (1-alpha)*sigmoid(Al)` is strictly positive everywhere, so the mask never fires. Either drop the dead mask or threshold `A0` before combining. Whichever you choose, the vectorized model must reproduce the *trained checkpoint's* behaviour, so keep the semantics identical to what was trained and just remove the dead code.

---

## 3. Architecture

```
GitHub Actions (cron, daily 02:30 IST)
   │
   ├─ POST /internal/ingest   → ingest the newest archived days (~72 h publication lag)
   ├─ POST /internal/forecast → run inference, store forecast
   └─ POST /internal/drift    → compare distributions, store result
                    │
                    ▼
      ┌──────────────────────────────────┐
      │  Fly.io machine (1 shared CPU)   │
      │  FastAPI + onnxruntime           │
      │                                  │
      │  api/       routes, schemas      │
      │  core/      registry, features,  │
      │             inference, aqi bands │
      │  data/      openaq client, repos │
      │  monitor/   drift, metrics, logs │
      │  db/        models, migrations   │
      └───┬────────────┬─────────────┬───┘
          │            │             │
     Neon Postgres  Upstash      Grafana Cloud
     (free tier)    Redis        (Prometheus
                    (free)        remote-write)
```

Managed free tiers rather than self-hosted sidecars, because a 256 MB Fly machine cannot hold Postgres, Redis, Prometheus and Grafana alongside the app. This also mirrors how small teams actually deploy.

### Module boundaries

| Module | Responsibility | Depends on |
|---|---|---|
| `core/registry.py` | Load and cache the ONNX session, adjacency, scaler, metadata. Expose `version`, `checksum`, `input_schema`. | onnxruntime, filesystem |
| `core/features.py` | Build a `(1, 30, 10, 7)` array from DB observations. Normalize with the training scaler. Raise on gaps. | repositories |
| `core/inference.py` | Take a normalized array, run the session, denormalize, return `(7, 10)` with station labels and AQI bands. | registry |
| `core/aqi.py` | CPCB AQI band mapping. Pure functions. | nothing |
| `data/openaq.py` | HTTPS client for the public OpenAQ S3 archive (`s3://openaq-data-archive`, no auth): fetch and parse one location-day CSV. Retries, throttling backoff, timeout. | httpx |
| `data/repositories.py` | All SQL. No SQL anywhere else. | SQLAlchemy |
| `monitor/drift.py` | PSI and KS against `baseline_stats.json`. Pure functions plus one orchestrator. | repositories |

Rule: `api/` never touches SQLAlchemy or onnxruntime directly. It calls `core/` and `data/`.

---

## 4. Data model

```sql
stations(
  id SMALLINT PK,                  -- 0..9, matches model station index
  openaq_location_id INT UNIQUE,
  name TEXT,                       -- the model's slot name
  archive_name TEXT NOT NULL,      -- what the archive calls that location
  latitude, longitude              -- of the location that feeds the slot
)

observations(
  station_id SMALLINT FK,
  obs_date DATE,
  pm25, pm10, no2, so2, o3, co, aqi  -- REAL, nullable; observed values only
  ingested_at TIMESTAMPTZ,
  PRIMARY KEY (station_id, obs_date)
)

Amended 2026-12-20 (migration 0003): `observations` stores observed daily values only, with `aqi` computed from them; missing values stay null. Gap filling (serving-fidelity.md §6) runs when the forecast window is built, so a late file can't leave a stale fill behind, and the more-than-3-of-30 rule counts the days filled there.

forecast_runs(
  id UUID PK,
  model_version TEXT,
  generated_at TIMESTAMPTZ,
  window_start DATE, window_end DATE,
  inference_ms REAL,
  status TEXT,         -- ok | failed
  failure_code TEXT,   -- set exactly when failed: insufficient_data | input_out_of_range
  failure_detail JSONB, -- the error detail; names the offending station
  imputed_days JSONB   -- imputed days per station id in the window
)

forecasts(
  run_id UUID FK,
  station_id SMALLINT FK,
  target_date DATE,
  predicted_aqi REAL,
  aqi_band TEXT,
  PRIMARY KEY (run_id, station_id, target_date)
)

drift_runs(
  id UUID PK, run_at TIMESTAMPTZ, model_version TEXT,
  feature TEXT, psi REAL NULL, ks_stat REAL NULL, ks_pvalue REAL NULL, breached BOOLEAN,
  z_30d REAL NULL, z_7d REAL NULL, n_observations INT NULL, psi_observations INT NULL,
  reason TEXT NULL
)
```

`drift_runs` gained the z-scores, observation counts and `reason` in migration `0005`, so each stored verdict says why it breached; a feature with no observations in the window keeps a row with null statistics. `reason` is null only on rows written before `0005`.

Migrations via Alembic. No hand-edited schema, ever. Index `observations(obs_date)` and `forecasts(target_date)`.

### Station mapping

A migration seeds the 10 rows. Each slot is fed the OpenAQ location ID its training data was downloaded from, even where that location isn't the station the slot is named after. The research repo's ID list is shifted, so this is true of slots 0 to 6. Serving the training IDs keeps the inputs consistent with what the weights learned. Fixing the shift needs retraining, which is outside this repo.

---

## 5. API

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/health` | none | Liveness. Returns 200 if the process is up. No dependency checks. |
| GET | `/ready` | none | Readiness. Checks model loaded, Postgres reachable, Redis reachable. 503 if any fail. |
| GET | `/model-info` | none | Version, SHA256, opset, input schema, training date, published metrics. |
| GET | `/forecast` | none | Latest stored forecast. Optional `?station=` and `?date=`. Redis-cached. |
| GET | `/forecast/history` | none | Past forecasts for a target date range, for comparing prediction vs actual. |
| POST | `/predict` | none | Caller supplies a full `(30, 10, 7)` window. Runs real inference. Rate-limited. |
| GET | `/metrics` | none | Prometheus exposition. |
| POST | `/internal/ingest` | bearer | Pull and upsert observations for a date range. |
| POST | `/internal/forecast` | bearer | Run daily inference, persist a `forecast_run`. |
| POST | `/internal/drift` | bearer | Run drift checks, persist results. |

### Contracts

All request and response bodies are Pydantic v2 models. `/predict` validates:
- exact shape `(30, 10, 7)`
- all values finite
- each feature within a configured plausible range, rejecting with 422 and naming the offending index

Errors use a single envelope: `{"error": {"code": str, "message": str, "detail": dict | null}}`. A `X-Request-ID` header is echoed on every response and included in every log line.

### Data freshness

Observations come from the public OpenAQ archive, which needs no key. It holds one gzipped CSV per location per local day at `records/csv.gz/locationid={id}/year={YYYY}/month={MM}/location-{id}-{YYYYMMDD}.csv.gz`. A day with no file (HTTP 404) means there's no data for that day. It isn't an error.

The archive is published late. Day D's file appears at about 00:00 IST on D+4, roughly 72 hours after the day ends. This was seen in the bucket's object timestamps on 2026-12-17. So when the daily cron runs on day T, the newest available day is T-4.

- `/internal/ingest` with no range given re-ingests the 7 days ending `today_ist - INGEST_LAG_DAYS` (default 4). That way a file that turns up late is picked up on a later run and replaces the earlier row. An `end_date` of today or later is rejected with 422, and so is a range wider than `INGEST_MAX_DAYS` (default 92).
- Ingest stores observed values only; a day without a file gets no row. Gaps are filled when the forecast window is built (`docs/specs/serving-fidelity.md` §6), never past the latest day that has real data.
- The forecast window ends on the latest day that a majority of stations have data for, so it's anchored on the data; one station publishing early can't pull it ahead, and one dark station can't hold it back (its gap grows until the run is refused, D14). Its 7 target dates run from T-3 to T+3, and they're always returned explicitly. The effective lead time is about 3 to 4 days ahead. Nothing is imputed to close the gap.

### Transparency

Every `/forecast` item names its true source: `station: {id, slot, source_name, source_location_id, latitude, longitude}`, plus `lead_days` (target date minus today in IST), `imputed_inputs` (filled days in its input window) and `co_source` (`observed` at Wazirpur, `training_fill` elsewhere). The response carries `data_through` (window end) and `aqi_method: "cpcb_style_daily_mean"`. `/forecast/history` returns one item per run, station and target date, with no dedupe, carrying `lead_days_at_generation` and `observed_aqi` (built from observed daily means only; null when the day has no observation), so live accuracy can be scored per lead day (D13). `/model-info` lists `known_limitations` from `src/aerocast/core/known_limitations.json`, which ships in the image; a test keeps its titles in step with §15.

### Caching

`GET /forecast` caches on key `forecast:{latest_run_id}:{station|all}:{date|all}` with a 6-hour TTL. It caches the stored read, not the response, so `lead_days` is computed per request. Cache is invalidated by the daily forecast job writing a new `run_id`, so stale reads are structurally impossible rather than TTL-dependent.

---

## 6. Drift detection

Nightly, per feature, every station's observed values (gaps skipped) are normalised with the model's scaler, clipped to [0, 1], and compared with `baseline_stats.json`. The windows end on the latest observed date, so the archive's lag never counts as empty days. As built (PLAN.md D3, D4, F7), replacing the original PSI > 0.2 and two-sample KS p < 0.01:

- **z-score** of the 30-day mean and of the 7-day mean, against the baseline mean, in units of the baseline's population standard deviation. Breach above the artifact's `drift_check.single_window.warn_above` (3.0).
- **PSI** against the 10-bin training histogram over 365 days. Breach above `drift_check.aggregate.warn_above` (0.25), but only when at least 90% of the window's station-days are observed (3285 for 10 stations). The baseline spans every season, so a shorter window scores high on season alone: on real data a 90-day window breached for pm25, o3 and aqi with every z under 0.65, and a 30-day PSI scores about 4 on sampling noise. Until a year is stored, PSI is recorded but cannot breach.
- **One-sample KS** against the CDF rebuilt from the histogram, with its asymptotic Kolmogorov p-value. Recorded for information; it never decides a breach.

Each feature's row in `drift_runs` carries a `reason` naming every check and its outcome. A feature with no observations in the 30-day window gets a row with null statistics; with no observations at all, `POST /internal/drift` returns 422 `insufficient_data` and writes nothing. Results set the Prometheus gauges `aerocast_drift_psi{feature}`, `aerocast_drift_z{feature}` (30-day) and `aerocast_drift_breached{feature}`; a statistic that could not be computed is NaN. Grafana alerts when any feature breaches on two consecutive runs.

The baseline is computed once from the training split and versioned with the model. If the model version changes, the baseline changes with it.

**Input guard.** Before inference, each station-pollutant's observed level in the 30-day window is compared with training's seasonal level for the same days (a ratio outside 0.1-10 fails), and no feature may have more than 10% of its values clipped to the training range (`serving-fidelity.md` §9). A window that fails is not forecast: the run is stored as failed with its reason. This catches unit errors that drift statistics can't, because v1's training distribution for CO is itself unreliable (§15). A 7-day z-check supplements the 30-day one.

---

## 7. Observability

**Metrics** (prometheus-client, exposed at `/metrics`). Fly's managed Prometheus scrapes it every 15 s (`fly.toml` `[metrics]`), and Grafana Cloud reads that Prometheus as a data source with a read-only Fly token. There is no remote-write sidecar and no public scrape (decided 2026-12-24; setup in `docs/observability.md`):

- `aerocast_http_requests_total{method,path,status}`
- `aerocast_http_request_duration_seconds{path}` — histogram
- `aerocast_inference_duration_seconds` — histogram
- `aerocast_cache_events_total{result=hit|miss}`
- `aerocast_ingestion_last_success_timestamp`
- `aerocast_forecast_last_success_timestamp`
- `aerocast_model_info{version,checksum}` — gauge fixed at 1
- `aerocast_drift_psi{feature}`

Added by the 2026-12-19 audit: `aerocast_drift_breached{feature}`, `aerocast_drift_z{feature}`, `aerocast_unit_unresolved_total{pollutant}`, `aerocast_input_guard_failures_total{reason}` and `aerocast_forecast_lead_days` (the latest run's furthest target date minus today, computed on each scrape). No `*_created` series are exported.

**Logging:** structlog, JSON to stdout, every line carrying `request_id`, `path`, `status`, `duration_ms`. No print statements anywhere.

**Dashboard:** one Grafana board, `docs/grafana/aerocast-dashboard.json`, with:
- request rate, error rate and p50/p95/p99 latency on the public routes (`/internal/*` is left out);
- inference latency and cache hit ratio;
- hours since the last successful ingest and forecast, and forecast lead days;
- the served model;
- forecast refusals by reason and unresolved archive units;
- drift PSI, z and breached per feature.

**Alerts** (`docs/grafana/alert-rules.yaml`, run in Grafana Cloud, unit-tested with `promtool test rules`):
- drift breached on two consecutive nightly runs (`min_over_time(aerocast_drift_breached{feature!="co"}[25h]) == 1`; CO is excluded under v1, see section 15);
- no successful ingest, and no successful forecast, for 36 h;
- any forecast refusal in the past day;
- the metrics missing for 15 min.

---

## 8. Configuration

Pydantic `Settings` reading from environment only. No config files, no defaults for secrets, fail fast at startup if a required variable is missing.

```
DATABASE_URL, REDIS_URL, INTERNAL_TOKEN,
MODEL_RELEASE_TAG, LOG_LEVEL, ENVIRONMENT
```

Non-secret settings with defaults: `OPENAQ_ARCHIVE_URL` (the public bucket's HTTPS endpoint), `INGEST_LAG_DAYS` (4), `INGEST_MAX_DAYS` (92), `PREDICT_RATE_LIMIT_PER_MINUTE` (60 per client IP, fixed one-minute window, failing open without Redis) and `CLIENT_IP_HEADER` (unset; `Fly-Client-IP` in production, trusted only when set). The archive needs no credentials.

Local dev uses `.env` (gitignored) plus `.env.example` (committed, no values). Production uses `fly secrets`. CI uses GitHub Actions secrets.

---

## 9. Testing strategy

Four tiers, all run by `make validate`.

**Tier 1 — unit.** Pure logic with no I/O: AQI band mapping, scaler round-trip, feature-window assembly from fixture rows, gap detection, PSI and KS math against hand-computed values. Fast, no containers.

**Tier 2 — integration.** FastAPI `TestClient` against a real ephemeral Postgres (testcontainers) and `fakeredis`. Covers every endpoint, the error envelope, auth on internal routes, readiness failure modes, and Alembic `upgrade head` followed by `downgrade base`.

**Tier 3 — model parity.** Loads `parity_fixture.npz` and asserts the served ONNX output matches the stored reference within `atol=1e-4`. This is the test that catches a bad export or a wrong scaler.

CI has no access to the real model artifact at test time. So the repo commits a small randomly-initialized ONNX model with the same input and output signature plus its own generated fixture, under `tests/fixtures/`. Tier 3 runs against the dummy in CI and against the real artifact in a separate job that downloads the release. Both must pass.

**Tier 4 — deploy smoke.** After deploy, CI polls `/ready` and `/model-info` and fails the workflow if the reported model version does not match `models/manifest.json`.

External HTTP is always mocked with `respx`. The OpenAQ archive is never called in tests.

Coverage gate: 85% on `core/`, `data/`, `monitor/`. No gate on `api/` wiring.

---

## 10. CI/CD

`.github/workflows/ci.yml`, on every push and PR:

1. `ruff check` and `ruff format --check`
2. `mypy --strict` on `src/`
3. `pytest` tiers 1–3 with coverage gate
4. `docker build` and report image size
5. Alembic up/down against ephemeral Postgres

`.github/workflows/deploy.yml` runs when a CI run for a push to `main` succeeds (`workflow_run`). It checks out the commit CI tested and runs `flyctl deploy --remote-only`. Fly builds the image and runs `alembic upgrade head` as the release command. Then tier 4 smoke runs: `scripts/smoke_check.py` waits for `/ready` and compares `/model-info`'s version with `models/manifest.json`. A running deploy is never cancelled. Rollback is `flyctl releases rollback` (`docs/runbook.md`).

`.github/workflows/daily.yml`, cron `0 21 * * *` (02:30 IST) plus manual dispatch, calls the three internal endpoints in order: ingest, then forecast, then drift. Drift still runs when the forecast is refused (for example D14, a dark station). The job fails if any call returns non-2xx. A failing job comments on the one open `daily-failure` issue, or opens it, rather than opening an issue each night.

`.github/workflows/backfill.yml`, manual dispatch, runs `scripts/backfill.py`. It ingests a date range (365 days by default) in chunks of at most 14 days, retrying a failed chunk once, then runs forecast and drift. A new deployment uses it to load the year that drift PSI needs.

Branch protection on `main`: no direct pushes, CI required. Work happens on branches and merges by PR even though it is a solo project. Conventional commits.

---

## 11. Load testing

Locust, in `loadtest/`. Two scenarios:

- **Read path:** `GET /forecast` at increasing concurrency until p95 exceeds 500 ms. Reports RPS and cache hit ratio.
- **Inference path:** `POST /predict` with a valid window, measuring inference-bound throughput on a single shared CPU.

Results table goes in the README with the machine spec stated, alongside the Phase 0 before/after optimization numbers. Never report a number that was not measured.

---

## 12. Documentation

- `README.md` — what it is, architecture diagram, three-command local setup, live URL, measured performance tables, link to the research repo and the paper.
- `docs/adr/` — short records for: managed services over self-hosted, ONNX over TorchScript, sync SQLAlchemy over async, daily batch plus on-demand split, dummy-model testing strategy.
- `PROJECT_GUIDE.md` — plain-language walkthrough of how the system works, same style as codelens.

---

## 13. Build phases

| Phase | Deliverable | Done gate |
|---|---|---|
| 0 | Upstream artifacts + release (manual, in the AQI repo) | Parity assertion passes, release published |
| 1 | Repo skeleton, config, Makefile, Dockerfile, CI, `/health` | `make validate` green, CI green, image builds |
| 2 | DB models, Alembic, repositories, tier 1+2 tests | Migrations up/down clean |
| 3 | Registry, inference, `/predict`, `/model-info`, parity tests | Tier 3 green against dummy and real artifact |
| 4 | OpenAQ client, ingestion, daily forecast job, `/forecast` | Real data ingested locally, forecast persisted |
| 5 | Redis cache, Prometheus metrics, structured logging | Cache hit ratio visible in `/metrics` |
| 6 | Drift detection and gauges | Drift run persists and appears on dashboard |
| 7 | Fly deploy, Grafana Cloud, cron workflow | Live URL responds, dashboard populated, cron runs |
| 8 | Load tests, README numbers, ADRs, guide | README contains only measured figures |

Estimated 3–4 weeks part-time.

---

## 14. Risks

| Risk | Mitigation |
|---|---|
| ONNX export fails on `nn.TransformerEncoder` with `norm_first` | Fall back to opset 18, or export encoder layers manually. Decide in Phase 0 before any aerocast work starts. |
| Fly free tier OOM on model load | Model is ~3 MB; onnxruntime image target is under 400 MB. Measure in Phase 1 and drop to a quantized int8 export if needed. |
| OpenAQ archive throttling (503 SlowDown), missing day files, ~72 h publication lag, and no location index | The client backs off and retries on 5xx/429. A 404 means no data. Ingest re-reads a 7-day lookback so late files land. Station IDs are researched by hand and approved by the user. The forecast is anchored on the latest ingested day (§5 Data freshness). Ingestion is idempotent and supports backfill by date range. Gaps are filled at window build as training filled them (`serving-fidelity.md` §6), and the forecast job refuses to predict if more than 3 of the 30 days are imputed. |
| Free-tier Postgres or Redis sleeps | `/ready` reports the dependency as down rather than the app crashing. Daily cron wakes them. |
| Windows dev machine, Linux CI and prod | `.gitattributes` forces LF. `make.ps1` mirrors the Makefile. Docker Desktop required locally for tier 2 tests and the image build. All paths via `pathlib`. |

---

## 15. Known limitations

These hold for model `v1.0.0`. The v2 retrain (Track B, specified in PLAN.md step U) is meant to remove the first four.

- **Shifted stations.** Seven of the ten slots were trained on a neighbouring station's data, and the service feeds the same IDs so inputs match training (§4). The adjacency matrix uses the slot names' coordinates.
- **CO input.** Training dropped CO readings above 50, assuming mg/m³, while the source reported µg/m³ for 2019-22, so nine stations kept CO on 12-76 of 2,251 days and the rest was filled in. Only Wazirpur learned real CO. As a result live CO drifts from the baseline every night, so under v1 the drift alert excludes CO (decided 2026-12-24). CO drift is still computed, stored, gauged and shown on the dashboard, and the filter is removed when v2 is served.
- **Unsupported metrics.** The training data has no rows from 2022 (most stations) to 2025-02-17, and training filled those days with seasonal means from other years before the split. The validation split holds no observed day and the test split 11, so the published error measures fit to the fill, not forecasting skill. Only 17-30% of each station's days were observed.
- **No baseline.** The published error has no persistence or climatology comparison. Live accuracy is reported only next to a persistence baseline, on non-imputed days.
- **AQI method.** The AQI is CPCB-style, from daily means of PM2.5, PM10, NO2, SO2 and O3. It is not the official CPCB index.
- **Lead time.** The archive publishes about 72 hours late, so only 3 to 4 of the 7 forecast days are in the future (§5).
