# aerocast

A deployed, monitored inference service for a pre-trained ST-GAT-Transformer-BiLSTM
Delhi AQI forecasting model.

The model is trained elsewhere. [`delhi-aqi-forecasting`](https://github.com/MaulikSBisht/delhi-aqi-forecasting)
produces the artifacts; this repo consumes a pinned GitHub Release of them and serves
predictions. The two never share code or file paths, and nothing here imports torch.

> **Status: Phase 3 of 8 — inference.** The service now loads the pinned model
> release, validates a caller-supplied window and returns a banded 7-day
> forecast. Ingestion, caching and drift arrive in later phases; see
> [the design spec](docs/specs/2026-09-13-aerocast-design.md).

---

## Architecture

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
      │  data/      openaq archive, repos│
      │  monitor/   drift, metrics, logs │
      │  db/        models, migrations   │
      └───┬────────────┬─────────────┬───┘
          │            │             │
     Neon Postgres  Upstash      Grafana Cloud
     (free tier)    Redis        (Prometheus
                    (free)        remote-write)
```

Managed free tiers rather than self-hosted sidecars: a 256 MB Fly machine cannot hold
Postgres, Redis, Prometheus and Grafana alongside the app.

---

## Data freshness

Observations come from the public [OpenAQ S3 archive](https://docs.openaq.org/aws/about)
(`s3://openaq-data-archive`, no API key), one file per station per day.

The archive is published late. A day's file appears at about 00:00 IST four days later,
roughly 72 hours after that day ends (seen in the bucket's object timestamps on
2026-12-17). The daily job therefore works from data that ends four days back:

- the newest day it can ingest on day T is T-4;
- the 7-day forecast covers T-3 to T+3, so its effective lead time is about 3 to 4 days;
- nothing is imputed to close that gap, and every forecast carries explicit target dates.

### Station mapping

Seven of the model's ten station slots were trained on a neighbouring station's data,
because the location ID list in the research repo's download script is shifted. The
service feeds each slot the same location ID that training used, so the inputs match
what the weights learned. A forecast labelled with one of those slot names is therefore
a forecast for the archive station listed beside it:

| Slot | Name | Location ID | Data comes from |
|---|---|---|---|
| 0 | `anand_vihar` | 8472 | Bawana, Delhi - DPCC |
| 1 | `bawana` | 11603 | Chandni Chowk, Delhi - IITM |
| 2 | `chandni_chowk` | 6931 | Dwarka-Sector 8, Delhi - DPCC |
| 3 | `dwarka_sector8` | 6924 | Indirapuram, Ghaziabad - UPPCB |
| 4 | `indirapuram` | 8235 | Jahangirpuri, Delhi - DPCC |
| 5 | `lodhi_road` | 7005 | Loni, Ghaziabad - UPPCB |
| 6 | `loni` | 8239 | Okhla Phase-2, Delhi - DPCC |
| 7 | `rohini` | 10831 | Rohini, Delhi - DPCC |
| 8 | `sector1_noida` | 6980 | Sector-1, Noida - UPPCB |
| 9 | `wazirpur` | 8915 | Wazirpur, Delhi - DPCC |

The model's static adjacency matrix was built from the coordinates of the slot names,
so for those seven slots it doesn't describe where the data comes from either.

### Known limitations

Model `v1.0.0` has flaws that come from its training data, not from this service. The
service serves it faithfully and says so:

- seven of the ten stations were trained on a neighbouring station's data (table above);
- the CO input carries little real information: training discarded CO for nine of the ten stations;
- the published validation error is not a measure of forecasting skill: the training data has no observations from 2022 to February 2025, so the validation days were all filled in;
- the AQI is CPCB-style, from daily means, not the official index;
- only 3 to 4 of the 7 forecast days are in the future.

The full list is in [spec §15](docs/specs/2026-09-13-aerocast-design.md#15-known-limitations).
A retrained v2 that removes the first three is being specified (PLAN.md step U).

---

## Local setup

Requires Python 3.12 and a running Docker Desktop.

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: py -3.12 -m venv .venv
pip install -r requirements-dev.txt
cp .env.example .env                            # then fill in the values
```

Run it:

```bash
make run          # Windows: .\make.ps1 run
```

`/health` is then at <http://127.0.0.1:8000/health> and the OpenAPI schema at
<http://127.0.0.1:8000/docs>.

### Windows

`make` is not present on Windows by default. `make.ps1` mirrors every Makefile target:

```powershell
.\make.ps1 validate
```

The Makefile stays canonical because CI runs it. The two are kept in sync target for
target. Docker Desktop must be running for `validate`: it builds the production image,
and the tier 2 tests start a Postgres container through testcontainers.

---

## Tasks

| Target | What it does |
|---|---|
| `setup` | Install dependencies and pre-commit hooks |
| `fmt` | Format with ruff |
| `lint` | `ruff check` plus `ruff format --check` |
| `type` | `mypy --strict` |
| `test` | pytest, then the per-package coverage gates |
| `validate` | **The done gate:** lint + type + test + docker build |
| `run` | uvicorn with reload |
| `migrate` | `alembic upgrade head` |
| `fetch-model` | Download and verify the pinned release into `models/` |
| `dummy-model` | Regenerate the committed dummy model fixture |
| `parity-real` | Tier 3 parity against the real downloaded artifact |
| `load-test` | Locust headless *(scenarios land in Phase 8)* |

---

## Endpoints

Implemented so far:

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/health` | none | Liveness. 200 whenever the process is up; checks no dependencies. |
| GET | `/ready` | none | Readiness. Checks the model, Postgres and Redis. 503 if any is down. |
| GET | `/model-info` | none | Version, SHA256, opset, input schema and published metrics. |
| POST | `/predict` | none | Runs real inference over a caller-supplied `(30, 10, 7)` window. |

`/forecast`, `/forecast/history`, `/metrics` and the `/internal/*` routes are
specified in [§5 of the design spec](docs/specs/2026-09-13-aerocast-design.md)
and arrive in Phases 4–6.

### Error envelope

Every failure, from any route, is rendered into one shape:

```json
{"error": {"code": "not_found", "message": "Not Found", "detail": null}}
```

### Request IDs

Every response carries an `X-Request-ID` header: the caller's if one was supplied,
otherwise a generated UUID4. The same value is bound to the log context, so every
line emitted while handling that request carries `request_id`, alongside `path`,
`method`, `status` and `duration_ms`. Logs are JSON on stdout, one object per line.

---

## The model

The weights are not in this repo. `models/manifest.json` pins a release tag and
the SHA256 of every artifact; `make fetch-model` downloads and verifies them, and
the Docker build does the same so an image can never carry a model the manifest
does not describe. A checksum mismatch is fatal.

| Artifact | What it is |
|---|---|
| `aqi_model.onnx` | The exported graph: `x` (1, 30, 10, 7) and `A0` (10, 10) in, `aqi` (1, 7, 10) out |
| `A0_static.npy` | Static 10x10 station adjacency |
| `scaler.json` | Min-max ranges per feature, plus `aqi_min`/`aqi_max` for inverting the output |
| `dataset_info.json` | Dimensions, station order, opset and published validation metrics |
| `baseline_stats.json` | Training distributions for drift comparison (used from Phase 6) |
| `parity_fixture.npz` | One real window and its reference output, for the parity test |

> **Note on the scaler.** Section 2 of the design spec describes `scaler.json` as
> per-feature mean/std. The published artifact is in fact **min-max**, and
> `dataset_info.json` states the output is inverted with `aqi_min`/`aqi_max`.
> The artifact is what the weights were trained against, so the code follows it.

`core/registry.py` loads the bundle once at startup and cross-checks it: the graph
signature against `dataset_info.json`, the adjacency shape against the station
count, and the scaler length against the feature count. A bundle whose parts
disagree fails to load rather than serving confident, wrong forecasts.

`POST /predict` takes raw physical units. It rejects a window that is the wrong
shape, holds a non-finite value, or carries a reading outside its feature's
plausible range, answering 422 with the offending `day`, `station` and `feature`.
Values inside those bounds but outside the training range are clipped, and the
response reports how many in `clipped_values`.

---

## Data model

Five tables, defined in [src/aerocast/db/models.py](src/aerocast/db/models.py) and
created by the migration in [alembic/versions/](alembic/versions/):

| Table | Grain | Notes |
|---|---|---|
| `stations` | one row per station | `id` is the model's station index (0..9), not a surrogate key |
| `observations` | station × day | measurements nullable; `imputed` flags a forward-filled gap |
| `forecast_runs` | one row per job execution | `status` constrained to `ok` or `failed` |
| `forecasts` | run × station × target date | cascades when its run is deleted |
| `drift_runs` | one row per feature per check | rows of one check share `run_at` |

Every SQL statement in the service lives in
[src/aerocast/data/repositories.py](src/aerocast/data/repositories.py); nothing
else builds a query. The schema is owned by Alembic and never hand-edited.

Apply migrations with `make migrate` (Windows: `.\make.ps1 migrate`). The image
ships them too, so a release can migrate itself with `alembic upgrade head`.

---

## Configuration

Read from the environment only, with no defaults for secrets. A missing required
variable fails the process at startup rather than on the first request. See
[`.env.example`](.env.example) for the full list.

Local dev uses `.env` (gitignored). Production uses `fly secrets`. CI uses GitHub
Actions secrets.

---

## Performance

> Not yet measured. These tables are filled in Phase 8, from actual Locust runs
> against the deployed service, and from the Phase 0 optimization benchmark in the
> research repo. No figure is written here that was not produced by a real run.

### Inference optimization (Phase 0, upstream)

| Variant | Mean (ms) | p95 (ms) |
|---|---|---|
| Original (looped) | — | — |
| Vectorized | — | — |

### Service latency and throughput (Phase 8)

| Scenario | Concurrency | RPS | p50 (ms) | p95 (ms) | Cache hit ratio |
|---|---|---|---|---|---|
| `GET /forecast` | — | — | — | — | — |
| `POST /predict` | — | — | — | — | n/a |

### Container image

| Metric | Value |
|---|---|
| Image size (uncompressed layers) | 336.3 MB |
| Base | `python:3.12-slim-bookworm` |

Measured on 2026-09-21 with `make image-size`, which sums the uncompressed layer
sizes reported by `docker history`. Note that the `SIZE` column of `docker images`
reports roughly 445 MB for this image: under Docker's containerd image store that
column counts the compressed content blobs (about 100 MB) *in addition to* the
unpacked snapshot, so it is not the image size.

---

## Testing

Four tiers, all run by `make validate`:

1. **Unit** — pure logic, no I/O.
2. **Integration** — a real ephemeral Postgres via testcontainers, covering every
   repository function, foreign keys, upsert idempotency, and an Alembic
   `upgrade head` / `downgrade base` round trip. Requires Docker.
3. **Model parity** — served ONNX output against the reference stored with the
   weights, within `atol=1e-4`. Runs against the committed dummy bundle in the
   `quality` job and against the real downloaded artifact in the `parity-real`
   job. Both must pass.
4. **Deploy smoke** — post-deploy, CI compares the live `/model-info` version to
   `models/manifest.json`. *(From Phase 7.)*

External HTTP is always mocked with `respx`; the OpenAQ archive is never called in tests.

Coverage floors are per package, declared in `[tool.aerocast.coverage]` in
`pyproject.toml` and enforced by `scripts/check_coverage.py`. `api/` and `main.py`
are deliberately ungated as wiring, per spec section 9. A single global
`--cov-fail-under` was dropped because it lets a well-tested package mask a thin one.

---

## License and credits

Model and research: [`delhi-aqi-forecasting`](https://github.com/MaulikSBisht/delhi-aqi-forecasting).
