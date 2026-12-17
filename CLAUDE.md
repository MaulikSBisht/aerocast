# CLAUDE.md — aerocast build instructions

You are building `aerocast`, a production inference service for a pre-trained AQI forecasting model.

Read `docs/specs/2026-09-13-aerocast-design.md` in full before writing any code. It is the source of truth. If anything here conflicts with the spec, the spec wins. If something is genuinely ambiguous, stop and ask rather than inventing a design.

---

## Non-negotiables

1. **Tests before implementation.** For every unit of work, write the failing test first, then the code, then run the test. Never write implementation code for something that has no test.
2. **Self-validate.** After each phase, run `make validate` and fix everything until it is green. Do not report a phase complete on unverified code.
3. **No training code.** This repo never imports torch, never trains, never touches the research repo's files. Model artifacts arrive as a downloaded release.
4. **No placeholders.** No `TODO`, no `pass  # implement later`, no stub returning fake data. If you cannot complete something, stop and say so.
5. **No invented numbers.** Never write a latency, throughput, or accuracy figure into the README that was not produced by an actual run. Leave the table empty with a note until it is measured.
6. **Secrets come from the environment.** No keys, tokens, or connection strings in code, tests, or committed files.
7. **Commit per phase**, conventional commits, on a branch. Do not commit broken code.

---

## Stack

Python 3.12 · FastAPI · Pydantic v2 · onnxruntime · SQLAlchemy 2.0 (sync) + Alembic · psycopg3 · redis-py · prometheus-client · structlog · httpx · pytest + pytest-cov + respx + testcontainers + fakeredis · ruff · mypy (strict) · Docker · Locust · Fly.io

Use `uv` for dependency management if available, otherwise pip with a pinned `requirements.txt` and `requirements-dev.txt`.

---

## Development environment

The developer machine is **Windows** (`C:\Users\mauli\coding\aerocast`). CI and production run Linux. This matters:

- **Line endings.** Commit a `.gitattributes` in Phase 1 forcing `* text=auto eol=lf` and `*.sh text eol=lf`. CRLF in a shell script breaks the Docker build with an unreadable error.
- **Makefile.** `make` is not present on Windows by default. The `Makefile` stays canonical because CI uses it. Also generate `make.ps1`, a thin PowerShell wrapper exposing the same target names, so the developer can run `.\make.ps1 validate` from PowerShell. Keep the two in sync; if you add a Makefile target, add it to `make.ps1` in the same commit.
- **Docker Desktop must be running** for `make validate`, because tier 2 tests use testcontainers and the gate includes a `docker build`. If Docker is unavailable, fail with a clear message naming Docker as the missing dependency rather than skipping the tests.
- **Paths.** Use `pathlib.Path` everywhere. No string concatenation with `/` or `\`, no hardcoded absolute paths, no `os.path.join` on split strings.
- All paths in this document and in the spec are relative to the repo root.

---

## Layout

```
aerocast/
├── CLAUDE.md
├── PROJECT_GUIDE.md
├── README.md
├── Makefile
├── make.ps1
├── .gitattributes
├── Dockerfile
├── fly.toml
├── .env.example
├── models/manifest.json
├── alembic/
├── docs/
│   ├── specs/2026-09-13-aerocast-design.md
│   └── adr/
├── loadtest/locustfile.py
├── scripts/fetch_model.py
├── src/aerocast/
│   ├── main.py
│   ├── config.py
│   ├── api/          routes.py  internal.py  schemas.py  errors.py  middleware.py
│   ├── core/         registry.py  features.py  inference.py  aqi.py
│   ├── data/         openaq.py  repositories.py
│   ├── monitor/      drift.py  metrics.py  logging.py
│   └── db/           models.py  session.py
└── tests/
    ├── unit/  integration/  parity/  fixtures/
```

`api/` must never import SQLAlchemy or onnxruntime directly. It calls `core/` and `data/`.
Any file over ~300 lines is a signal to split it.

---

## Makefile targets

```
make setup       install deps, install pre-commit hooks
make fmt         ruff format
make lint        ruff check
make type        mypy --strict src/
make test        pytest with coverage
make validate    lint + type + test + docker build     <-- the done gate
make run         uvicorn with reload
make migrate     alembic upgrade head
make load-test   locust headless against a target URL
```

Every target above must also work as `.\make.ps1 <target>` on Windows.

---

## Phases

Build in order. Each phase ends with `make validate` green and a commit. Do not start the next phase until the current one is clean.

**Phase 1 — skeleton.**
Repo structure, `config.py` with a Pydantic `Settings` that fails fast on missing required vars, error envelope, request-ID middleware, structlog JSON logging, `/health`, multi-stage Dockerfile, `ci.yml`, Makefile, `make.ps1`, `.gitattributes`, `.env.example`. Report the built image size in the commit message.

**Phase 2 — persistence.**
SQLAlchemy models exactly as specified in spec §4. Alembic migration. Repository functions in `data/repositories.py` — all SQL lives here and nowhere else. Tier 1 unit tests for pure logic, tier 2 integration tests with testcontainers Postgres including an `upgrade head` / `downgrade base` round trip.

**Phase 3 — inference.**
`scripts/fetch_model.py` downloads the release named in `models/manifest.json` and verifies SHA256, failing hard on mismatch. `core/registry.py` loads the ONNX session once at startup and exposes version, checksum and input schema. `core/features.py` builds and normalizes the window, refusing to proceed if more than 3 of 30 days are imputed. `core/inference.py` runs the session and denormalizes. `core/aqi.py` maps values to CPCB bands as pure functions.

Add `/predict`, `/model-info`, `/ready`. Validate `/predict` input strictly: exact shape, all finite, per-feature plausible range, 422 naming the offending index.

Generate `tests/fixtures/dummy_model.onnx` — a randomly initialized model with the same input and output signature — plus its fixture, with a committed script that regenerates it deterministically. Tier 3 parity tests run against the dummy in CI and against the real artifact in a separate job.

**Phase 4 — data flow.**
`data/openaq.py` reads the public OpenAQ S3 archive (`s3://openaq-data-archive`, one gzipped CSV per location per day, no auth) over plain HTTPS with `httpx`, with timeout, retry, and throttling backoff. No boto3 and no API key. `POST /internal/ingest` (bearer token, idempotent upsert, date-range backfill; the default range ends `INGEST_LAG_DAYS` before today because the archive publishes ~72 h late, see spec §5 "Data freshness"). `POST /internal/forecast` writing a `forecast_run` plus `forecasts` rows. `GET /forecast` and `GET /forecast/history`. All external HTTP mocked with respx in tests.

**Phase 5 — cache and metrics.**
Redis caching on `/forecast` keyed by `run_id` so a new run structurally invalidates old entries. All Prometheus metrics from spec §7. Verify the cache hit ratio moves in `/metrics` under repeated reads.

**Phase 6 — drift.**
PSI and KS in `monitor/drift.py` as pure functions, unit tested against hand-computed values. `POST /internal/drift` persisting to `drift_runs` and setting the gauges.

**Phase 7 — deploy.**
`fly.toml`, `deploy.yml` with post-deploy smoke check comparing the live `/model-info` version to `models/manifest.json`, `daily.yml` cron calling ingest then forecast then drift in order. Grafana Cloud remote-write config. Document the dashboard panels in `docs/`.

**Phase 8 — measure and document.**
Locust scenarios from spec §11. Run them, record real numbers. Fill the README tables. Write the five ADRs. Write `PROJECT_GUIDE.md` as a plain-language explainer for a reader who has not seen the code.

---

## Conventions

- Type hints on every function. `mypy --strict` must pass with no `# type: ignore` unless accompanied by a one-line justification.
- Pydantic models for every request and response. No bare dicts crossing a boundary.
- Custom exceptions in `api/errors.py`, mapped to the error envelope by a single handler. No `except Exception: pass`.
- Log, never print.
- Docstrings on public functions: what it does, what it takes, what it raises.
- Tests named `test_<unit>_<condition>_<expected>`.

---

## When you are stuck

State the problem, what you tried, and the options you see. Do not silently pick a workaround that weakens the design, and do not disable a failing test to make the suite pass.
