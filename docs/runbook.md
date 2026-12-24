# Runbook

Operating aerocast on Fly.io. For metrics, the dashboard and alert setup, see
`docs/observability.md`.

## Secrets

| Where | Name | Value |
|---|---|---|
| `fly secrets set` | `DATABASE_URL` | The Neon connection string, for example `postgresql://user:pass@host/db?sslmode=require`. The service accepts `postgresql://` and `postgres://` and switches the driver to psycopg itself, keeping the query string. |
| `fly secrets set` | `REDIS_URL` | The Upstash URL, `rediss://...` (TLS). |
| `fly secrets set` | `INTERNAL_TOKEN` | A long random token, e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`. It guards `/internal/*`. |
| GitHub Actions secret | `FLY_API_TOKEN` | `fly tokens create deploy`, used by `deploy.yml`. |
| GitHub Actions secret | `INTERNAL_TOKEN` | The same value as the Fly secret, used by `daily.yml` and `backfill.yml`. |
| GitHub Actions secret | `AEROCAST_URL` | The app's base URL, `https://<app>.fly.dev`, with no trailing slash. |

Non-secret settings (`ENVIRONMENT`, `LOG_LEVEL`, `MODEL_RELEASE_TAG` and
`CLIENT_IP_HEADER=Fly-Client-IP`) live in `fly.toml`'s `[env]` block. To rotate
`INTERNAL_TOKEN`, set the Fly secret and the GitHub secret together. Fly
restarts the machine when a secret changes.

## Deploy

A merge to `main` deploys itself:
1. `ci.yml` passes on the push.
2. `deploy.yml` checks out that exact commit.
3. It runs `flyctl deploy --remote-only`, which builds the image on Fly's builder.
4. Fly runs the release command `alembic upgrade head` before switching traffic.
5. `scripts/smoke_check.py` waits up to 5 minutes for `/ready` and compares
   `/model-info`'s version with `models/manifest.json`.

A failed migration aborts the release, and the old machine keeps serving. A
failed smoke check turns the deploy red but leaves the new release live, so
roll back by hand.

A manual deploy (needs `fly auth login`): run `flyctl deploy --remote-only`,
then `python scripts/smoke_check.py --url https://<app>.fly.dev`.

## Rollback

```
fly releases            # list releases with their image references
fly releases rollback   # go back one release
python scripts/smoke_check.py --url https://<app>.fly.dev
```

A rollback does not undo migrations. Every migration has a downgrade, so to
undo one run `fly ssh console -C "alembic downgrade -1"` before rolling back,
and only if the older code cannot run on the newer schema. Migration `0005`
refuses to downgrade while drift rows hold null statistics, and says so.

## First deploy: backfill a year

Drift PSI counts only once 90% of a year's station-days are stored (spec
section 6), so a new database needs a year of history.

1. Actions, then backfill, then Run workflow, with the defaults: `days` 365,
   `end` blank (the default is `INGEST_LAG_DAYS` before today, IST),
   `chunk_days` 14.
2. The workflow runs `scripts/backfill.py`. It ingests 27 chunks of at most 14
   days, retries a failed chunk once, then runs forecast and drift. Locally a
   60-day backfill took 3 min 58 s.
3. Each chunk prints its row count. At the end it prints the totals, the
   forecast status (201, or 422 if a station is dark, see below) and the drift
   status.

Rerunning a backfill is safe: ingest upserts, and forecast and drift each add
a new run.

## Nightly job

`daily.yml` runs at 21:00 UTC (02:30 IST). It calls three endpoints in order:
1. ingest, over the 7 days ending `INGEST_LAG_DAYS` before today;
2. forecast;
3. drift.

Drift runs even when the forecast fails. If forecast or drift failed, the job
turns red, and one open issue labelled `daily-failure` collects every failing
night as a comment. Close the issue once a run is green; the next failure
opens a new one.

Run it by hand from Actions with daily and Run workflow, or with
`gh workflow run daily.yml`.

## When something is wrong

**The forecast is refused with 422 `insufficient_data`** (D14). A station has
more than 3 imputed days in the 30-day window, usually because its archive
files stopped. The response, and the failed `forecast_runs` row's
`failure_detail`, name the slot, its source station and the last observed day.
The service is doing its job: it will not forecast from filled-in data.
`/forecast` keeps serving the last successful run, and `AerocastForecastStale`
fires after 36 hours. Check the station's files in the archive (spec section
5). If they resume, the next nightly ingest picks them up, because ingest
re-reads 7 days. If the station is gone for good, choosing a replacement
station is a model decision for the v2 retrain, not an operations fix.

**The ingest fails or is stale.** Read the daily run's log. An HTTP error from
the archive is retried inside the request. A 5xx from aerocast points at the
database or Redis, so check `/ready`, which reports `model`, `database` and
`cache` separately. After an outage, run backfill over the missed days, for
example with `days` 14.

**The drift alert fires.** Read the feature's latest row:
`select feature, z_30d, z_7d, psi, psi_observations, reason from drift_runs order by run_at desc limit 7;`.
The `reason` says which check breached. A lasting breach on a pollutant means
the live data has moved from what the model was trained on. That is evidence
for a retrain, not a service fault. CO is not alerted under model v1 (see
`docs/observability.md`).

**The machine runs out of memory.** The VM has 256 MB. If `fly logs` shows an
OOM kill, raise it with `fly scale memory 512` and update `[[vm]]` in
`fly.toml` to match.

**Neon is slow on the first request.** Neon suspends idle compute. The first
query after a pause is slow, and `/ready` reports the database as not ready
rather than crashing (spec section 14).

## Recovery

The OpenAQ archive is the source of truth for observations, so a lost database
can be rebuilt:
1. Point `DATABASE_URL` at a new empty database.
2. Deploy. The release command migrates it.
3. Run backfill for 365 days.

Forecast and drift history before the loss cannot be rebuilt this way. Use
Neon's point-in-time restore, within your plan's restore window, to recover
them.
