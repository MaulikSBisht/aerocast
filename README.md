# aerocast

A deployed, monitored inference service for a pre-trained ST-GAT-Transformer-BiLSTM
Delhi AQI forecasting model.

The model is trained elsewhere. [`delhi-aqi-forecasting`](https://github.com/MaulikSBisht/delhi-aqi-forecasting)
produces the artifacts; this repo consumes a pinned GitHub Release of them and serves
predictions. The two never share code or file paths, and nothing here imports torch.

> **Status: Phase 1 of 8 — skeleton.** Configuration, logging, the error envelope,
> request-ID propagation, `/health`, the container image and CI are in place.
> Persistence, inference and the remaining endpoints arrive in later phases; see
> [the design spec](docs/specs/2026-09-13-aerocast-design.md).

---

## Architecture

```
GitHub Actions (cron, daily 02:30 IST)
   │
   ├─ POST /internal/ingest   → pull yesterday's OpenAQ data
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

Managed free tiers rather than self-hosted sidecars: a 256 MB Fly machine cannot hold
Postgres, Redis, Prometheus and Grafana alongside the app.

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
and from Phase 2 the tier 2 tests start a Postgres container through testcontainers.

---

## Tasks

| Target | What it does |
|---|---|
| `setup` | Install dependencies and pre-commit hooks |
| `fmt` | Format with ruff |
| `lint` | `ruff check` plus `ruff format --check` |
| `type` | `mypy --strict` |
| `test` | pytest with coverage |
| `validate` | **The done gate:** lint + type + test + docker build |
| `run` | uvicorn with reload |
| `migrate` | `alembic upgrade head` *(configured in Phase 2)* |
| `load-test` | Locust headless *(scenarios land in Phase 8)* |

---

## Endpoints

Implemented so far:

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/health` | none | Liveness. 200 whenever the process is up; checks no dependencies. |

`/ready`, `/model-info`, `/predict`, `/forecast`, `/forecast/history`, `/metrics` and
the `/internal/*` routes are specified in [§5 of the design spec](docs/specs/2026-09-13-aerocast-design.md)
and arrive in Phases 3–6.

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
| Image size (uncompressed layers) | 332.8 MB |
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
2. **Integration** — FastAPI `TestClient` against ephemeral Postgres (testcontainers)
   and `fakeredis`. *(From Phase 2.)*
3. **Model parity** — served ONNX output against a stored reference, within
   `atol=1e-4`. Runs against a committed dummy model in CI and against the real
   artifact in a separate job. *(From Phase 3.)*
4. **Deploy smoke** — post-deploy, CI compares the live `/model-info` version to
   `models/manifest.json`. *(From Phase 7.)*

External HTTP is always mocked with `respx`; the OpenAQ API is never called in tests.

---

## License and credits

Model and research: [`delhi-aqi-forecasting`](https://github.com/MaulikSBisht/delhi-aqi-forecasting).
