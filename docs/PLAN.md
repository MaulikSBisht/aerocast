# aerocast — Master build plan, Phases 4–8

## Current state

- **Branch:** `feat/phase-4-data-flow` (not pushed)
- **Last subphase commit:** 4.2b, `feat(phase4.2b): seed stations with the training location IDs`
- **Tests:** 426 passing
- **`validate`:** green, image 336.6 MB
- **Blocked:** nothing. D8 is decided
- **Next:** 4.3 (CPCB AQI), after its own plan-mode refinement

## Context

Phases 1–3 are done and green: skeleton, persistence, inference. Phase 2 is PR #1 and Phase 3 is PR #2, stacked on #1. This plan covers everything left: getting data in, caching and metrics, drift, deploy, and measurement. Once approved it is saved as `docs/PLAN.md` and committed (`docs: add build plan`) as the first commit on `feat/phase-4-data-flow`. That branch comes off `feat/phase-3-inference` because #1 and #2 aren't merged yet. Each later phase gets its own branch, a `make validate` gate and a PR. Before each phase starts, its section is refined again in plan mode against the code that exists by then.

### Decisions already made (2026-12-15), where the spec and the artifact disagree

| # | Topic | Decision | Spec impact |
|---|---|---|---|
| D1 | OpenAQ station IDs | A committed discovery script proposes the 10 location IDs. **The user reviews them** before Alembic data migration `0002` seeds `stations` | None. Fills a gap the spec leaves |
| D2 | `aqi` feature (OpenAQ has no AQI) | CPCB sub-index AQI from daily means, as pure functions in `core/aqi.py`. Needs ≥3 pollutants including PM2.5 or PM10, otherwise null. The daily mean stands in for the O3/CO 8-h max | Deviation, recorded in an ADR |
| D3 | Drift breach rule | Follows `baseline_stats.json` `drift_check`. Breach when the 30-day-mean z > 3.0, OR PSI > 0.25, but PSI counts only once the trailing window has enough volume. KS is recorded and gauged for information only | Deviates from §6 (30d, PSI>0.2, KS p<0.01). ADR |
| D4 | KS baseline | One-sample KS against the piecewise-linear CDF rebuilt from the 10-bin histogram. Asymptotic Kolmogorov p-value written in numpy, no scipy | Deviates from §6 "two-sample". ADR |
| D5 | Spec §2 scaler | Already decided in Phase 3: the artifact uses min-max scaling, and the code follows the artifact | ADR |
| D6 | Archive lag (2026-12-17; no OpenAQ API key, so the source is the public S3 archive) | The forecast window ends on the latest ingested day, normally T-4. Target dates stay explicit and the README states a 3-4 day effective lead time. Nothing is imputed to close the gap | Spec §5 amended |
| D7 | Station IDs without a location search (2026-12-17) | Claude researches candidate IDs, the discovery script checks them against the archive, **the user approves** | None |
| D8 | Which location ID feeds each model slot (decided by the user, 2026-12-17) | **Train-faithful.** The user confirmed the raw training CSVs came from the same IDs as the research `download_hourly.py` (the files were only renamed), so 7 slots learned the neighbouring station's data. The service feeds each slot the exact ID training used, stores the true archive name next to the slot name, and discloses the mismatch in the README | §4 gains `stations.archive_name` |

**D8 evidence** (archive probed 2026-12-17). Seven of the ten training IDs belong to the next station in the download script's list:

| Slot | Training ID | Archive says | Name-correct candidate |
|---|---|---|---|
| anand_vihar | 8472 | Bawana (since 2019) | 235 Anand Vihar DPCC (no files 2019-2024) |
| bawana | 11603 | Chandni Chowk IITM | 8472 |
| chandni_chowk | 6931 | Dwarka-Sector 8 | 11603 |
| dwarka_sector8 | 6924 | Indirapuram UPPCB | 6931 |
| indirapuram | 8235 | Jahangirpuri | 6924 |
| lodhi_road | 7005 | Loni UPPCB | 5634 Lodhi Road IMD |
| loni | 8239 | Okhla Phase-2 | 7005 |
| rohini | 10831 | Rohini | same |
| sector1_noida | 6980 | Sector-1, Noida | same |
| wazirpur | 8915 | Wazirpur | same |

### Choices I'm making (no question needed; say if you disagree)

- `data/repositories.py` is 510 lines, over the ~300 limit. It becomes the package `data/repositories/` (`stations`, `observations`, `forecasts`, `drift` modules, all re-exported from `__init__`). Every SQL statement still lives under that path, and existing imports keep working.
- Internal routes go in `api/internal.py`, matching the layout in CLAUDE.md.
- The `/forecast` cache key is `forecast:{run_id}:{station|all}:{date|all}`. That's the spec key with `?date=` added so filtered reads can't collide.
- If Redis fails, it counts as a cache miss and is logged, so a read never fails because of Redis. `/ready` still reports the cache as down.
- `/predict` gets rate limiting. The spec requires it and Phase 3 didn't build it. It's a Redis fixed-window counter per client IP and adds no new dependency. If Redis is down, requests are let through. The limit and the trusted client-IP header (`Fly-Client-IP`) are non-secret settings.
- `/forecast/history` returns `observed_aqi` next to each prediction, because the endpoint exists to compare predictions with what actually happened.
- Imputed rows are left out of drift statistics, since they're copies of earlier days.

---

## Phase 4 — Data flow (branch `feat/phase-4-data-flow`)

**Spec gate:** real data ingested locally, forecast persisted.

**Phase acceptance tests** (written first, in `tests/integration/test_phase4_acceptance.py`, with the archive mocked by respx serving 40 days for all 10 stations):
- `test_phase4_backfill_then_forecast_serves_seventy_points`: ingest a date range, run the forecast, then `GET /forecast` returns 10 stations × 7 days, with bands and the new `run_id`.
- `test_phase4_reingest_same_range_is_idempotent`: re-ingesting the same range leaves the row count unchanged and values updated.
- `test_phase4_internal_routes_reject_missing_or_wrong_token`: all `/internal/*` routes return 401 with the error envelope.
- `test_phase4_forecast_with_too_many_imputed_days_records_failed_run`: returns 422 `insufficient_data` and leaves a `forecast_runs` row with `status=failed`.

### Phase 4.0: Split repositories into a package + boundary test
Goal: No file is over ~300 lines, and the rule that `api/` never imports SQLAlchemy or onnxruntime is enforced by a test.
Depends on: none
Files: `src/aerocast/data/repositories/{__init__,stations,observations,forecasts,drift,health}.py` (replaces `repositories.py`), `tests/unit/test_architecture.py`
Tests (written first): `test_api_package_imports_no_sqlalchemy_or_onnxruntime` (AST scan of `api/`), `test_sql_constructs_only_under_data_repositories_and_db` (no `select(`/`insert(` outside allowed paths), `test_repositories_public_names_unchanged` (the set of exported names matches the current module)
Verification: `.\make.ps1 test`, with all 334 existing tests passing and none edited
Done when: new tests green, full suite green, `validate` green

**Done (2026-12-17, `c8c70cf`):** repositories split into a package, 5 architecture tests added, 339 tests pass, `validate` green, image 336.6 MB.

### Phase 4.1: OpenAQ S3 archive client + unit conversions
Goal: A typed client fetches and parses one location-day CSV from the public archive (no auth), and copes with missing days, timeouts, 5xx errors and throttling.
Depends on: 4.0
Files: `src/aerocast/data/openaq.py`, `src/aerocast/core/units.py`, `src/aerocast/api/errors.py` (`UpstreamError`), `src/aerocast/config.py` (drops `openaq_api_key`, adds `openaq_archive_url`), `.env.example`, `.github/workflows/ci.yml`, `tests/unit/test_openaq.py`, `tests/unit/test_units.py`
Interface: `archive_key(location_id, day)`, `parse_day_csv(raw, location_id, day) -> LocationDay`, `ArchiveClient.fetch_day(location_id, day) -> LocationDay | None` (None on 404)
Tests (written first): URL and key format, no auth header, 404 returns None, 403 fails without retry, 5xx/503 retry with capped exponential backoff and `Retry-After`, timeout, quoted names with commas, pollutant filtering, UTF-8 `µg/m³`, hour-ending midnight label, rows outside the day or for another location rejected, corrupt gzip, unit conversions, settings without a key, 502 envelope

Verification: fetch one real day (location 235, Anand Vihar) from the archive and parse it, and confirm a known-missing day returns None.
Done when: tests green, the real check succeeds, `validate` green, and the archive findings are in the module docstring

**Done (2026-12-17, `d71495e`):** archive client and unit conversions, API key removed. 392 tests pass, `validate` green, image 336.6 MB. Real check: location 235, 2026-12-13 parsed (6 pollutants, 88 rows each, 00:45-22:30 IST); 8118 for 2026-12-11 returned None; negative values seen at 8118.

### Phase 4.2a: Station discovery tooling
Goal: Every candidate location ID per model slot is checked against the archive, so the mapping rests on evidence.
Depends on: 4.1
Files: `scripts/discover_stations.py`, `scripts/station_candidates.json`, `src/aerocast/data/openaq.py` (`ArchiveClient.available_days`, ListObjectsV2 one prefix per month), `tests/unit/test_discover_stations.py`, `tests/unit/test_openaq.py` (new tests added)
Tests (written first):
- `test_discover_ranks_candidates_by_name_and_distance`
- `test_discover_reports_pollutant_coverage_per_candidate`
- `test_discover_coverage_window_ends_lag_days_before_today`
- listing, pagination, malformed XML, empty month, distance, name matching and candidate-file checks

Verification: run the script against the real archive. The table shows name, ID, distance, pollutants and 61-day coverage (window ending `today_ist - 4`).
Done when: tests green, the real run is recorded here, `validate` green

**Done (2026-12-17, 65b7acc):** `ArchiveClient.available_days` (XML parsing in `data/openaq_listing.py`), `scripts/discover_stations.py` and `scripts/station_candidates.json`. 421 tests pass, `validate` green, image 336.6 MB. The script adds `src/` to its own path, because the package isn't installed in the environment. Real run:

Coverage: 61 days ending 2026-12-13 (today 2026-12-17 IST).

| Slot | ID | Role | Archive name | Lat | Lon | km | Name match | Pollutants | Days |
|---|---|---|---|---|---|---|---|---|---|
| anand_vihar | 235 | name | Anand Vihar, New Delhi - DPCC | 28.646835 | 77.316032 | 0.01 | yes | co, no2, o3, pm10, pm25, so2 | 58/61 |
| anand_vihar | 8472 | training | Bawana, Delhi - DPCC | 28.776200 | 77.051074 | 29.57 | no | co, no2, o3, pm10, pm25, so2 | 58/61 |
| bawana | 8472 | name | Bawana, Delhi - DPCC | 28.776200 | 77.051074 | 1.36 | yes | co, no2, o3, pm10, pm25, so2 | 58/61 |
| bawana | 11603 | training | Chandni Chowk, Delhi - IITM | 28.656756 | 77.227234 | 22.88 | no | co, no2, o3, pm10, pm25, so2 | 58/61 |
| chandni_chowk | 11603 | name | Chandni Chowk, Delhi - IITM | 28.656756 | 77.227234 | 0.27 | yes | co, no2, o3, pm10, pm25, so2 | 58/61 |
| chandni_chowk | 6931 | training | Dwarka-Sector 8, Delhi - DPCC | 28.571027 | 77.071901 | 18.11 | no | co, no2, o3, pm10, pm25, so2 | 58/61 |
| dwarka_sector8 | 6931 | name | Dwarka-Sector 8, Delhi - DPCC | 28.571027 | 77.071901 | 0.53 | yes | co, no2, o3, pm10, pm25, so2 | 58/61 |
| dwarka_sector8 | 6924 | training | Indirapuram, Ghaziabad - UPPCB | 28.646233 | 77.358075 | 29.58 | no | co, no2, o3, pm10, pm25, so2 | 58/61 |
| indirapuram | 6924 | name | Indirapuram, Ghaziabad - UPPCB | 28.646233 | 77.358075 | 0.90 | yes | co, no2, o3, pm10, pm25, so2 | 58/61 |
| indirapuram | 8235 | training | Jahangirpuri, Delhi - DPCC | 28.732820 | 77.170633 | 20.32 | no | co, no2, o3, pm10, pm25, so2 | 58/61 |
| lodhi_road | 5634 | name | Lodhi Road, New Delhi - IMD | 28.591825 | 77.227307 | 0.03 | yes | co, no2, o3, pm10, pm25 | 58/61 |
| lodhi_road | 7005 | training | Loni, Ghaziabad - UPPCB | 28.757294 | 77.278792 | 19.04 | no | co, no2, o3, pm10, pm25, so2 | 58/61 |
| loni | 7005 | name | Loni, Ghaziabad - UPPCB | 28.757294 | 77.278792 | 1.28 | yes | co, no2, o3, pm10, pm25, so2 | 58/61 |
| loni | 8239 | training | Okhla Phase-2, Delhi - DPCC | 28.530785 | 77.271255 | 24.44 | no | co, no2, o3, pm10, pm25, so2 | 58/61 |
| rohini | 10831 | training+name | Rohini, Delhi - DPCC | 28.732528 | 77.119920 | 1.74 | yes | co, no2, o3, pm10, pm25, so2 | 58/61 |
| sector1_noida | 6980 | training+name | Sector-1, Noida - UPPCB | 28.589247 | 77.321962 | 1.58 | yes | co, no2, o3, pm10, pm25, so2 | 58/61 |
| wazirpur | 8915 | training+name | Wazirpur, Delhi - DPCC | 28.699793 | 77.165453 | 0.35 | yes | co, no2, o3, pm10, pm25, so2 | 57/61 |

All 7 shifted IDs and the 3 correct ones match the D8 evidence above. One difference from the earlier probe: the newest 5634 file has no SO2. 5634 is only a name candidate and feeds no slot.

### Phase 4.2b: Seed migration (D8 train-faithful)
Goal: `stations` holds the 10 model slots in `station_order` order, each with the training location ID, the archive's own name for it, and that location's coordinates.
Depends on: 4.2a
Files: `alembic/versions/0002_stations_archive_name_and_seed.py`, `src/aerocast/db/models.py`, `src/aerocast/data/repositories/stations.py`, `tests/integration/test_migrations.py`, `tests/unit/test_repository_records.py`, `README.md`, spec §4
Tests (written first):
- `test_migration_0002_seeds_ten_stations_matching_station_order`
- `test_migration_0002_seeds_training_ids_not_name_matched_ids`
- `test_migration_0002_archive_name_recorded_for_every_station`
- `test_migration_round_trip_head_base_still_clean`
- `test_station_record_requires_archive_name`

Verification: `.\make.ps1 migrate` on local Postgres, then `SELECT id, name, archive_name, openaq_location_id FROM stations` returns 10 rows.
Done when: tests green, the migration has been applied locally, `validate` green

**Done (2026-12-17, this commit):** migration `7f3a9c1e5b20` adds `archive_name` and seeds the 10 training IDs. 426 tests pass, `validate` green, image 336.6 MB. Applied to a throwaway `postgres:16`; the SELECT returned 10 rows, slots 0-9, IDs 8472, 11603, 6931, 6924, 8235, 7005, 8239, 10831, 6980, 8915. Deviation: `test_repositories.py` and `test_session_scope.py` assumed an empty `stations` table, so each now clears it in a fixture. No test body or assertion changed.

### Phase 4.3: CPCB AQI calculation
Goal: Turn daily pollutant means into a CPCB AQI the same way every time, or null when the data isn't enough.
Depends on: 4.0
Files: `src/aerocast/core/aqi.py` (extended), `tests/unit/test_aqi.py` (new tests added)
Tests (written first):
- `test_sub_index_at_each_breakpoint_boundary_matches_cpcb_table` (parametrized)
- `test_sub_index_interpolates_mid_segment` (hand-computed)
- `test_cpcb_aqi_is_max_sub_index`
- `test_cpcb_aqi_none_when_fewer_than_three_pollutants`
- `test_cpcb_aqi_none_without_pm25_or_pm10`
- `test_sub_index_above_top_breakpoint_caps_at_500`

Verification: `pytest tests/unit/test_aqi.py -v` green. One known day, worked out by hand, appears in the test docstring.
Done when: tests green and `validate` green

### Phase 4.4: Ingestion service
Goal: For a date range, fetch the data, aggregate it, compute AQI, forward-fill gaps (setting `imputed=true`), and upsert. Running it again gives the same result.
Archive change: days after the latest day with real data are never imputed (files missing inside the lag window stay absent). A 40-day backfill is about 400 small GETs, made in sequence.
Negative values occur in the archive (seen for location 8118, probed 2026-12-17). Drop them before the daily mean (`test_ingest_drops_negative_readings_before_daily_mean`).
Extra tests: `test_gapfill_never_imputes_trailing_days_past_latest_real_day`, `test_ingest_late_file_overwrites_imputed_row_with_real`.
Depends on: 4.1, 4.2b, 4.3
Files: `src/aerocast/data/ingest.py`, `tests/unit/test_ingest_gapfill.py`, `tests/integration/test_ingest.py`
Tests (written first):
- `test_gapfill_forward_fills_from_prior_db_value_and_flags_imputed`
- `test_gapfill_without_prior_value_leaves_null`
- `test_gapfill_never_marks_real_values_imputed`
- `test_ingest_range_upserts_one_row_per_station_day`
- `test_ingest_rerun_is_idempotent`
- `test_ingest_converts_units_before_storing`
- `test_ingest_range_over_limit_raises_validation_error`

Verification: the integration tests run against testcontainers Postgres with respx serving archive files.
Done when: tests green and `validate` green

### Phase 4.5: `POST /internal/ingest` + bearer auth
Goal: An authenticated route that ingests a date range, with a cap on how wide the range can be. The default is `[today_ist - lag - 6, today_ist - lag]` with `INGEST_LAG_DAYS=4` (non-secret setting, in `.env.example`). `end_date` of today or later returns 422. The response reports `days_without_file`.
Depends on: 4.4
Files: `src/aerocast/api/internal.py`, `src/aerocast/api/schemas.py`, `src/aerocast/main.py`, `tests/integration/test_api_internal_ingest.py`
Tests (written first):
- `test_ingest_no_token_returns_401_envelope`
- `test_ingest_wrong_token_returns_401_envelope` (compared with constant-time `hmac.compare_digest`)
- `test_ingest_default_range_ends_lag_days_before_today_ist`
- `test_ingest_end_date_today_or_later_returns_422`
- `test_ingest_start_after_end_returns_422`
- `test_ingest_returns_counts_upserted_and_imputed`
- `test_ingest_upstream_failure_returns_502_envelope`

Verification: `make run`, then `curl -X POST -H "Authorization: Bearer $TOKEN" localhost:8000/internal/ingest -d '{"start_date":…,"end_date":…}'` against the real archive backfills 40 days, and the row counts match in psql.
Done when: tests green, the real backfill has run, and `validate` green

### Phase 4.6: Forecast job + `POST /internal/forecast`
Goal: Build the latest 30-day window from the database, run inference, and save a `forecast_run` with 70 `forecasts` rows. When the data isn't good enough, record a failed run instead. The window is anchored on the latest ingested day (D6), and the docstring says so.
Depends on: 4.5
Files: `src/aerocast/core/forecast_job.py`, `src/aerocast/api/internal.py`, `src/aerocast/api/schemas.py`, `tests/integration/test_forecast_job.py`
Tests (written first):
- `test_forecast_job_window_ends_on_latest_complete_date`
- `test_forecast_job_persists_run_and_seventy_rows_with_bands`
- `test_forecast_job_target_dates_are_window_end_plus_one_to_seven`
- `test_forecast_job_insufficient_data_persists_failed_run_and_raises`
- `test_forecast_job_station_table_mismatch_with_registry_raises`
- `test_internal_forecast_returns_201_with_run_id`

Verification: on the local stack after 4.5, `curl POST /internal/forecast` returns 201, and `SELECT count(*) FROM forecasts WHERE run_id=…` returns 70.
Done when: tests green, a real forecast is saved, and `validate` green

### Phase 4.7: `GET /forecast` and `GET /forecast/history`
Goal: Public reads of the latest successful run, filterable by station and date, and of past predictions next to what was actually observed.
Depends on: 4.6
Files: `src/aerocast/api/routes.py`, `src/aerocast/api/schemas.py`, `src/aerocast/data/repositories/forecasts.py` (adds `observed_aqi_between`), `tests/integration/test_api_forecast.py`
Tests (written first):
- `test_forecast_no_runs_returns_404_envelope`
- `test_forecast_returns_latest_successful_run_ignoring_failed`
- `test_forecast_station_filter`
- `test_forecast_date_filter`
- `test_forecast_unknown_station_returns_422`
- `test_history_requires_start_and_end`
- `test_history_range_over_92_days_returns_422`
- `test_history_includes_observed_aqi_when_present_else_null`

Verification: `curl localhost:8000/forecast?station=0` against the local stack.
Done when: tests green, all four Phase 4 acceptance tests green, and the phase gate (below) passes

**Refinements from the 2026-12-15 code review (supersede anything above that conflicts):**
- 4.0: `repositories.py` is 510 lines (4 record classes, 15 functions, `MEASUREMENT_FIELDS`). Before moving, grep tests for monkeypatches of module-level names (`session_scope`, `_logger`).
- 4.1: adds `UpstreamError` (502, `upstream_error`) to `api/errors.py`; 4.5 maps it.
- 4.2/4.6: `stations.id` is the index into the registry's `station_order` (names). The forecast job checks DB ids are 0..9 and names match the registry, else raises.
- 4.5: adds a non-secret max-range setting (default 92 days) with `.env.example`. `internal.py` routes are plain `def`. Bearer auth is one `Depends` (`require_internal_token`). A shared `client` fixture goes in `tests/integration/conftest.py`; existing tests are not edited.
- 4.6: adds `test_feature_order_matches_measurement_fields` (registry `scaler.features` vs `MEASUREMENT_FIELDS`); rows are built in registry order. 4.4 forward-fills all 7 fields together, never a partial row.
- 4.7: `observed_aqi_between` goes in `repositories/observations.py`, not `forecasts.py`. `/forecast/history` returns one item per (run, station, date) with `run_id` and `generated_at`, no dedupe, via a new `list_forecast_history_with_runs`. The existing function is unchanged.

**Phase 4 gate:** acceptance tests, full suite and `.\make.ps1 validate` all green, plus a real local run (Postgres and Redis via `docker run`): backfill ingest from the real archive, then forecast, then `GET /forecast` returns 70 points. Update PROGRESS.md, push, and open a PR.

---

## Phase 5 — Cache and metrics (branch `feat/phase-5-cache-metrics`)

**Spec gate:** cache hit ratio visible in `/metrics`.

**Phase acceptance tests** (`tests/integration/test_phase5_acceptance.py`, using fakeredis):
- `test_phase5_repeated_forecast_reads_move_hit_counter_in_metrics`: 5 reads, `/metrics` shows hit=4 and miss=1.
- `test_phase5_new_run_structurally_invalidates_cache`: a new run means the next read is a miss and returns the new `run_id`.
- `test_phase5_metrics_exposes_every_spec_section7_name`
- `test_phase5_predict_rate_limit_returns_429_envelope`

### Phase 5.1: Metric definitions + `/metrics`
Goal: Every metric in spec §7, plus `aerocast_drift_breached` and `aerocast_drift_z`, is defined in one module and exposed on the endpoint.
Depends on: Phase 4
Files: `src/aerocast/monitor/metrics.py`, `src/aerocast/api/routes.py`, `tests/unit/test_metrics.py`
Tests (written first):
- `test_metrics_endpoint_content_type_is_prometheus_text`
- `test_metrics_names_and_labels_match_spec` (parametrized)
- `test_model_info_gauge_is_one_with_version_and_checksum`

Verification: `curl localhost:8000/metrics` lists every name.
Done when: tests green and `validate` green

### Phase 5.2: HTTP request metrics in middleware
Goal: Request count and latency per route template, with label cardinality kept bounded.
Depends on: 5.1
Files: `src/aerocast/api/middleware.py`, `tests/integration/test_http_metrics.py`
Tests (written first):
- `test_http_metrics_use_route_template_not_raw_path`
- `test_http_metrics_unmatched_path_labelled_unmatched`
- `test_http_metrics_count_error_statuses`
- `test_http_duration_histogram_observed`

Verification: curl a few routes, then grep `/metrics`.
Done when: tests green and `validate` green

### Phase 5.3: Inference and job freshness metrics
Goal: An inference histogram, plus last-success timestamps that are set when a job succeeds and reloaded from the database at startup, so a restart doesn't make the "hours since ingest" panel jump to a false value.
Depends on: 5.1
Files: `src/aerocast/core/forecast_job.py`, `src/aerocast/api/routes.py` (`/predict`), `src/aerocast/data/ingest.py`, `src/aerocast/main.py` (lifespan), new tests in the existing test files
Tests (written first):
- `test_predict_observes_inference_histogram`
- `test_successful_ingest_sets_last_success_timestamp`
- `test_failed_forecast_does_not_set_last_success`
- `test_startup_seeds_freshness_gauges_from_db`
- `test_startup_with_db_down_still_starts`

Verification: run ingest and forecast locally, then check that the gauge values in `/metrics` match the database timestamps.
Done when: tests green and `validate` green

### Phase 5.4: Redis forecast cache
Goal: `GET /forecast` is cached under keys that include the latest `run_id`, with a 6-hour TTL. If Redis fails, the read is served from the database.
Depends on: 5.1, 4.7
Files: `src/aerocast/data/cache.py`, `src/aerocast/api/routes.py`, `tests/unit/test_cache.py` (new tests added), `tests/integration/test_api_forecast_cache.py`
Tests (written first):
- `test_cache_key_contains_run_id_station_and_date`
- `test_cache_set_uses_six_hour_ttl`
- `test_forecast_second_read_is_hit`
- `test_forecast_redis_error_falls_back_to_db_and_counts_miss`
- `test_cached_payload_round_trips_through_pydantic`

Verification: start the local stack, `curl /forecast` five times, then `curl /metrics | grep cache_events` shows hit=4 and miss=1.
Done when: tests green and `validate` green

### Phase 5.5: `/predict` rate limit
Goal: A per-IP fixed-window limit backed by Redis. Over the limit returns 429 `rate_limited` with `Retry-After`. If Redis is down, requests are let through.
Depends on: 5.4
Files: `src/aerocast/data/cache.py` (`hit_rate_limit`), `src/aerocast/api/routes.py`, `src/aerocast/config.py` (`predict_rate_limit_per_minute`, `client_ip_header`), `.env.example`, `tests/integration/test_predict_rate_limit.py`
Tests (written first):
- `test_rate_limit_allows_up_to_limit`
- `test_rate_limit_429_envelope_and_retry_after`
- `test_rate_limit_uses_configured_ip_header_only_when_set`
- `test_rate_limit_redis_down_fails_open`

Verification: a curl loop over the limit returns 429.
Done when: tests green, all 4 acceptance tests green, and the phase gate passes

**Phase 5 gate:** acceptance tests, suite and `validate` green, plus a real local run showing the cache hit ratio moving in `/metrics`. Then PROGRESS, push, PR.

---

## Phase 6 — Drift (branch `feat/phase-6-drift`)

**Spec gate:** a drift run is persisted (the dashboard view comes in Phase 7).

**Phase acceptance tests** (`tests/integration/test_phase6_acceptance.py`):
- `test_phase6_in_distribution_observations_no_breach`: synthetic data sampled from the baseline histogram.
- `test_phase6_shifted_feature_breaches_on_z`: one feature shifted by +0.5 in normalised units. Only that feature breaches.
- `test_phase6_drift_run_persists_one_row_per_feature`
- `test_phase6_drift_gauges_appear_in_metrics`

### Phase 6.1: PSI
Goal: Pure PSI against the histogram frequencies, with values clipped to the bin edges and an epsilon so empty bins don't break it.
Depends on: Phase 5
Files: `src/aerocast/monitor/drift.py`, `tests/unit/test_drift_psi.py`
Tests (written first):
- `test_psi_identical_distribution_is_zero`
- `test_psi_matches_hand_computed_three_bin_example`
- `test_psi_clips_out_of_range_values_into_edge_bins`
- `test_psi_empty_bin_uses_epsilon_not_inf`
- `test_psi_rejects_mismatched_edges_and_frequencies`

Verification: `pytest -v` green, with the hand calculations shown in the test docstrings.
Done when: tests green and `validate` green

### Phase 6.2: KS against the histogram CDF + Kolmogorov p-value
Goal: A one-sample KS statistic against the piecewise-linear CDF rebuilt from the histogram (decision D4), plus the asymptotic p-value.
Depends on: 6.1
Files: `src/aerocast/monitor/drift.py`, `tests/unit/test_drift_ks.py`
Tests (written first):
- `test_histogram_cdf_is_monotone_zero_to_one`
- `test_ks_stat_matches_hand_computed_small_sample`
- `test_kolmogorov_pvalue_at_1_36_is_about_0_05`
- `test_kolmogorov_pvalue_at_1_63_is_about_0_01`
- `test_kolmogorov_pvalue_bounds_zero_and_one`

Verification: `pytest -v` green.
Done when: tests green and `validate` green

### Phase 6.3: z-score, volume rule, breach decision, baseline loading
Goal: Decision D3 as a pure function: z of the 30-day mean against 3.0 OR (PSI > 0.25 AND the PSI window has enough volume), with a reason recorded for every outcome. The registry loads `baseline_stats.json` and checks its schema.
Depends on: 6.2
Files: `src/aerocast/monitor/drift.py`, `src/aerocast/core/registry.py`, `scripts/generate_dummy_model.py` plus the regenerated dummy `baseline_stats.json` (only if its schema differs from the real one), `tests/unit/test_drift_decision.py`, `tests/unit/test_registry.py` (new tests added)
Tests (written first):
- `test_z_uses_population_std_not_standard_error`
- `test_breach_when_z_above_three`
- `test_psi_cannot_breach_below_volume_threshold`
- `test_psi_breach_above_quarter_with_volume`
- `test_ks_never_drives_breach`
- `test_registry_loads_baseline_and_rejects_feature_order_mismatch`
- `test_dummy_and_real_baseline_share_schema`

The PSI window is 90 days, my reading of the artifact's "roughly a season". PSI can only breach when at least 90% of the 900 station-days are real, not imputed. Both values are constants in `drift.py`, and the docstring quotes the artifact's note.
Verification: `pytest -v` green, and `.\make.ps1 parity-real` still green.
Done when: tests green and `validate` green

### Phase 6.4: Drift orchestrator + `POST /internal/drift`
Goal: Read the trailing observations, leaving out imputed rows, normalise them with the scaler, evaluate the 7 features, save them to `drift_runs`, and set the gauges.
Depends on: 6.3
Files: `src/aerocast/monitor/drift.py` (orchestrator; split into `drift_job.py` if the file goes over ~300 lines), `src/aerocast/api/internal.py`, `src/aerocast/api/schemas.py`, `tests/integration/test_api_internal_drift.py`
Tests (written first):
- `test_drift_requires_bearer_token`
- `test_drift_no_observations_returns_422_insufficient_data`
- `test_drift_excludes_imputed_rows`
- `test_drift_response_lists_seven_features_with_reasons`

Verification: on the local stack with real ingested data, `curl POST /internal/drift` returns 200 and 7 rows land in `drift_runs`, with the gauges visible in `/metrics`.
Done when: tests green, all 4 acceptance tests green, and the phase gate passes

**Phase 6 gate:** acceptance tests, suite and `validate` green, plus a real local drift run. Then PROGRESS, push, PR.

---

## Phase 7 — Deploy (branch `feat/phase-7-deploy`)

**Spec gate:** the live URL responds, the dashboard is populated, the cron runs.

**Phase acceptance tests** (`tests/unit/test_phase7_acceptance.py`):
- `test_phase7_smoke_check_passes_when_live_version_matches_manifest` (respx)
- `test_phase7_smoke_check_fails_on_version_mismatch`
- `test_phase7_daily_workflow_calls_ingest_forecast_drift_in_order`
- `test_phase7_fly_config_runs_migrations_and_checks_health`

Adds `pyyaml` to the dev dependencies, so the workflow-structure tests can parse YAML.

### Phase 7.1: `fly.toml`
Goal: A single always-on 256 MB shared-cpu machine in `bom` (Mumbai) running `alembic upgrade head` as its release command, with a `/health` check and `[metrics]` scraping configured.
Files: `fly.toml`, `tests/unit/test_fly_config.py`
Tests (written first):
- `test_fly_release_command_is_alembic_upgrade_head`
- `test_fly_internal_port_matches_dockerfile`
- `test_fly_health_check_path_is_health`
- `test_fly_env_contains_no_secret_names`
- `test_fly_min_machines_running_is_one`

Verification: `flyctl config validate`, which you need to run once you've logged in.

### Phase 7.2: Smoke-check script (tier 4)
Goal: `scripts/smoke_check.py --url` polls `/ready` until it returns 200 (bounded time), compares `/model-info` `version` with `models/manifest.json`, and exits non-zero on a mismatch.
Files: `scripts/smoke_check.py`, `tests/unit/test_smoke_check.py`
Tests (written first):
- `test_smoke_ready_retries_until_200`
- `test_smoke_ready_timeout_exits_nonzero`
- `test_smoke_version_mismatch_exits_nonzero`
- `test_smoke_success_exits_zero`

Verification: run it against the local stack. It exits 0.

### Phase 7.3: `deploy.yml`
Goal: When CI succeeds on `main`, `flyctl deploy --remote-only` runs, then the smoke check, and the workflow fails if the smoke check fails. The rollback command is documented.
Files: `.github/workflows/deploy.yml`, `tests/unit/test_workflows.py`
Tests (written first):
- `test_deploy_triggers_only_on_ci_success_on_main`
- `test_deploy_runs_smoke_check_after_flyctl_deploy`
- `test_deploy_uses_secrets_not_literals`

### Phase 7.4: `daily.yml`
Goal: A cron at `0 21 * * *` (02:30 IST) plus `workflow_dispatch`, calling the three internal endpoints in sequence with `curl --fail-with-body`. The ingest call sends no range, so its 7-day lookback picks up late archive files.
Files: `.github/workflows/daily.yml`, `tests/unit/test_workflows.py`
Tests (written first):
- `test_daily_cron_is_0230_ist`
- `test_daily_steps_ingest_forecast_drift_in_order`
- `test_daily_uses_bearer_secret`

### Phase 7.5: Grafana Cloud wiring + dashboard
Goal: Grafana Cloud receives the metrics, and a committed dashboard has the panels from spec §7 plus drift PSI, z and breach per feature, with an alert on two breaches in a row.
Files: `docs/observability.md`, `docs/grafana/aerocast-dashboard.json`, and possibly config depending on how metrics are collected (open question Q1)
Tests: `test_dashboard_json_references_only_defined_metric_names` cross-checks against `monitor/metrics.py`

### Phase 7.6: Go live ⛔ user actions
Goal: The service is live on Fly, backed by Neon and Upstash, with the cron running.
**You'll need to:** provision Neon and Upstash, run `fly auth login` / `fly apps create`, `fly secrets set` the 4 secrets, add the GitHub secrets (`FLY_API_TOKEN`, `INTERNAL_TOKEN`, `AEROCAST_URL`), and turn on branch protection on `main`.
**Verification:**
- The live `/ready` returns 200.
- `smoke_check.py` against the live URL exits 0.
- A backfill ingest of 40 days on live, then forecast, then drift, all succeed.
- `gh workflow run daily.yml` goes green.
- The next scheduled cron run goes green.
- The dashboard shows data: you send a screenshot, or I check the Grafana API.

**Phase 7 gate:** the 4 acceptance tests, suite and `validate` green, plus every 7.6 verification above. Then PROGRESS, push, PR.

---

## Phase 8 — Measure and document (branch `feat/phase-8-measure`)

**Spec gate:** the README contains only measured figures.

**Phase acceptance tests:**
- `test_phase8_locust_predict_payload_passes_server_validation`: the payload goes through `PredictRequest` and `validate_raw_window`.
- `test_phase8_locustfile_defines_read_and_inference_users`
- `test_phase8_bench_percentiles_hand_computed`

### Phase 8.1: Locust scenarios
Goal: `ReadPathUser` (`GET /forecast` across stations) and `InferencePathUser` (`POST /predict` with a valid window built from the baseline raw means), selectable by class. `make load-test` and `.\make.ps1 load-test` gain a `LOAD_TEST_CLASS` variable, kept in sync.
Files: `loadtest/locustfile.py`, `Makefile`, `make.ps1`, `tests/unit/test_locustfile.py`

### Phase 8.2: Inference benchmark (before/after in aerocast)
Goal: `scripts/bench_inference.py` does 100 runs and reports mean and p95, comparing onnxruntime's default session options against tuned ones (graph optimisation level, thread counts suited to a shared CPU). It runs inside the deployed image (`fly ssh console`). If the tuned options win, the registry adopts them, and the parity tests must stay green.
Files: `scripts/bench_inference.py`, possibly `core/registry.py`, tests for the stats helpers

### Phase 8.3: Run the load tests against the live service
Goal: For the read path, step up concurrency until p95 goes over 500 ms, and record RPS, p50/p95 and the cache hit ratio (taken from the `/metrics` delta). For the inference path, record throughput on the shared CPU. The `/predict` limit is raised for the run through a setting, and the README records that it was.
Files: `loadtest/results/<date>/*.csv` (committed raw evidence)
Verification: the CSVs exist, and every README number traces back to one of them.

### Phase 8.4: README
Goal: The README covers what the service is, an architecture diagram, local setup in 3 commands, the live URL, and the performance tables, filled only from 8.2 and 8.3 results and the Phase 0 numbers (see Q2), with the machine spec stated. Any figure without a measurement stays empty with a note.

### Phase 8.5: The five ADRs
`docs/adr/0001-managed-services`, `0002-onnx-over-torchscript`, `0003-sync-sqlalchemy`, `0004-daily-batch-plus-on-demand`, `0005-dummy-model-testing`. The spec deviations D2–D5 get noted in the relevant ADR, or in a sixth ADR, `0006-artifact-driven-deviations`, if you prefer.

### Phase 8.6: `PROJECT_GUIDE.md`
A plain-language walkthrough for someone who hasn't seen the code: the request lifecycle, the daily loop, how drift works, and how a deploy is verified.

**Phase 8 gate:** acceptance tests and `validate` green, and every README number cross-checked against a results file. Then the final PROGRESS update, PR, and the project definition of done checked off.

---

## Risks and open questions

| Risk | Mitigation |
|---|---|
| The research download script's ID list is shifted, so 7 slots were trained on the neighbouring station's data, and training labels may be shifted too. The adjacency matrix uses the coordinates of the slot names | D8: serve exactly what was trained, store the archive name, disclose it in the README, ADR in Phase 8. Fixing it needs retraining in the research repo |
| Some of the 10 stations have sparse archive coverage, so the forecast refuses | 4.2 discovery reports 60-day coverage per station. If a station is unusable, **STOP and ask**. Never quietly swap in another station |
| Unit mismatches (ppb vs µg/m³, CO in µg vs mg) feed garbage values silently | Explicit conversion in `core/units.py`. Unknown units raise. The drift z-score would also catch a scale error |
| CPCB AQI computed from daily means differs from the AQI used in training | D2 ADR. The drift z-score on `aqi` watches for the gap |
| How archive day files align with IST dates | Probed 2026-12-17: one file per local day, timestamps `+05:30`, hour-ending labels may include next midnight. 4.1 parses and enforces this |
| The archive publishes ~72 h late | D6 and the 7-day lookback in 4.5. The README states the lead time |
| A long backfill request runs into S3 throttling or proxy/curl timeouts | The ingest range is capped. Larger backfills run as several chunked calls |
| The dummy `baseline_stats.json` schema differs from the real one | 6.3 test checks they match. If not, regenerate deterministically through the committed script |
| 256 MB Fly machine runs out of memory | Phase 1 image is 335.6 MB on disk. Measure the resident size on Fly in 7.6 |

**Open questions, settled at that phase's planning session, not now:**
- **Q1 (Phase 7):** how metrics get to Grafana Cloud. Options are Fly's managed Prometheus as a Grafana data source (no sidecar), Grafana Cloud's hosted "Metrics Endpoint" scrape job, or an Alloy sidecar doing remote-write, which is hard to fit in 256 MB. I lean towards the first two.
- **Q2 (Phase 8):** where the measured Phase 0 PyTorch before/after benchmark numbers are. If there's no record of them, that README row stays empty with a note.

---

## Verification of this plan step

1. After approval, create branch `feat/phase-4-data-flow` from `feat/phase-3-inference`.
2. Write this plan to `docs/PLAN.md`, update PROGRESS.md "Next steps" and the session log, and commit `docs: add build plan`.
3. Run `.\make.ps1 lint` to confirm nothing broke. It's docs only, but the pre-commit hooks run anyway.
4. Stop. Phase 4 starts in a fresh session with the Phase 4 refinement in plan mode, as the skill's Step 2 requires.
