# aerocast — Master build plan, Phases 4–8

## Current state

- **Branch:** `feat/phase-7-deploy`, last subphase 7.6. PR #6 open
- **PRs:** #1 (Phase 2) and #2 (Phase 3) merged into main 2026-12-20 (merge commits `fc87b69`, `175797d`); #3 (Phase 4) merged 2026-12-23 (`5ce9d10`); #4 (Phase 5) merged 2026-12-24 (`964a508`); #5 (Phase 6) merged 2026-12-24 (`9c71438`)
- **Tests:** 815 passing (1 skipped by design)
- **`validate`:** green, image 336.6 MB
- **Blocked:** nothing until 7.7, which needs your accounts and secrets
- **Next:** 7.7 (go live). It needs your accounts and secrets first; the list is under 7.7. Slot 3 (location 6924) has been dark since 2026-12-15, so every live forecast is refused (D14) until it returns

## Audit 2026-12-19 and remediation track

An audit of the archive, the research repo's training code (`preprocess.py`, `build_dataset.py`, `download_hourly.py`) and the v1 artifacts found problems that would make aerocast serve confident but wrong forecasts, or claim more than it can back up. The R-steps below fix them before Phase 4 resumes at 4.3.

### Findings

| # | Finding | Evidence |
|---|---|---|
| F1 | Archive unit labels change over time for the same sensor. Rohini CO sensor 12235087 is labelled `ppb` with a median of 0.63 in Jan 2026, which behaves like mg/m³, and `µg/m³` with a median of 1790 in Dec 2026. NO2 and SO2 also switch to `ppb`. `core/units.py` would turn CO "ppb" 1.3 into 0.0015 | archive probed 2026-12-19 |
| F2 | Training discards CO above 50 (`preprocess.py` BOUNDS assume mg/m³), but the source gave 2019-22 CO in µg/m³, so 86-100% of those readings were dropped. Confirmed by R1: 9 of 10 slots kept CO on only 12-76 days of 2,251, mostly junk low readings taken as mg/m³. Only Wazirpur kept real CO (653 days) | preprocess.py; R1 |
| F3 | Training AQI is the max of the PM2.5, PM10, NO2, SO2 and O3 sub-indices (no CO), needs one valid pollutant, and is capped at 500. D2 said ≥3 pollutants including CO | preprocess.py `compute_aqi` |
| F4 | Training daily mean needs ≥4 hourly values (`MIN_HOURLY`) after the bounds filter. Training hours are start-labelled UTC converted to IST, while archive readings are end-labelled and every 15 min | preprocess.py, download_hourly.py |
| F5 | Training fills gaps by time interpolation (≤3 days), then a seasonal mean (±7 days, all other years, future included), then the series mean, all before the chronological split. Reported metrics leak future information | preprocess.py, build_dataset.py |
| F6 | 7 of the 10 slots are fed a neighbouring station (D8), and the API gives callers no way to see this | D8 |
| F7 | Drift rule D3 (30-day z > 3) misses F1: CO z ≈ −0.95. PSI needs 90 days | baseline_stats raw CO mean 5.14, std 5.40 |
| F8 | Accuracy (val MAE 22.7) is scored on filled-in targets, not observations. R1: the training data has no rows from 2022 (most stations) to 2025-02-17, so the validation split has **no** observed day and the test split has 11 (2025-02-18 to 28). The published error measures fit to the seasonal fill, not forecasting skill | R1; F5 |
| F9 | Effective lead time is 3-4 days (D6), disclosed in the README but not in API responses | D6 |
| F10 | Phase 4 was never pushed, so CI never ran it. PR #1 and PR #2 are still open | `gh pr list` |
| F11 | No alert if the daily job stops, no recovery runbook (Neon free tier), and `/predict` has no rate limit until 5.5 | this plan |

### Decisions (user, 2026-12-19)

| # | Topic | Decision |
|---|---|---|
| D9 | Model path | **Two tracks.** Track A serves v1 honestly now: serving copies training's preprocessing, every flaw is disclosed, and guards refuse bad inputs. Track B is an upstream spec for a v2 retrain that the user runs in the research repo. aerocast swaps to it through the manifest and parity path |
| D10 | Serving preprocessing | **Training fidelity**, written down in `docs/specs/serving-fidelity.md` (R4). **Supersedes D2** |
| D11 | Bad inputs | The input guard (R6) fails a forecast run rather than serving it |
| D12 | v2 swap | Bump `models/manifest.json` and add migration `0006` with name-correct station IDs (`0003` went to 4.4b, `0004` to 4.6, `0005` to 6.4) |
| D13 | Accuracy claims | Live accuracy is reported only next to a persistence baseline, scored on non-imputed observed days |
| D14 | Dark station (user, 2026-12-23) | A station with more than 3 imputed days refuses the whole run, naming the station and its last observed day, saved as a failed run. Serving a dark station from the training fill would be a separate, explicit mode, not built now |

### R-steps

Order: **R0 → (R1 ⛔ in parallel) → R2 → R3 → R4 (CO rule waits for R1) → R5 → U → 4.3 (now R4's AQI) → 4.4 → 4.5 → 4.6 (+R6) → 4.7 (+R7).** Each step is a subphase: failing tests first, `validate` green, one commit, and this file's Current state and a Done record in the same commit.

#### R0: Record the audit and push
Findings, decisions and amendments in this file. Spec §5/§6/§15 and README "Known limitations". Push `feat/phase-4-data-flow` and open PR #3 (stacked on #2) so CI runs Phase 4.

**Done (2026-12-19, 87a89dd):** docs only; 426 tests unchanged. The audit, D9-D13 and the phase amendments are recorded here; spec gains §5 Transparency, the §6 input guard and §15; README gains Known limitations. Branch pushed and PR #3 opened; CI green on all jobs.

#### R1: Raw training audit ⛔ user runs a script
A standalone, read-only, stdlib-only `audit_training_raw.py`, never placed in this repo, run by the user against the research repo's raw and processed folders. It reports per station × year × pollutant the count, median, p01/p99 and share outside `preprocess.py` BOUNDS (above all CO > 50), daily coverage at ≥4 hourly values, and the share of days seasonally imputed. Blocks R4's CO rule and the v2 spec's numbers. The pasted summary is recorded here.

**Done (2026-12-19, 2f232ad):** the user ran the script on the 12 raw files (10 slots plus `okhla_phase2` = 17 and `vasundhra` = 5665, which no slot uses). `processed/imputation_report.json` was not available, so the fill share below is from raw coverage. Findings:
- **Station IDs:** every slot's raw file carries the D8 training ID (anand_vihar 8472 … wazirpur 8915). D8 confirmed.
- **Training data has the archive's gap.** Rows exist for 2019 (from about 2019-07; some from 2019-01), 2020, 2021, a little of 2022 (0-132 days by station), nothing in 2023 or 2024, and 2025-02-18 to 28. So the archive and training saw the same data, and R5 can use training's own fill (R5 redefined).
- **Most target days are filled in.** Days with ≥4 valid hours for at least one AQI pollutant, out of 2,251: anand_vihar ~660, bawana ~390, chandni_chowk ~610, dwarka_sector8 ~600, indirapuram ~650, lodhi_road ~670, loni ~610, rohini ~620, sector1_noida ~665, wazirpur ~665 (17-30% observed). Chronological split dates (2,215 windows): validation targets 2023-04-30 to 2024-04-01 hold no observed day; test targets end 2025-02-28 and hold 11. F8 updated.
- **CO (F2):** 2019-22 CO was µg/m³ (medians 700-1,700) and 86-100% fell outside the 0-50 bound. Kept CO days: 12-76 for nine slots (11 of them the 2025 days, in mg/m³; the rest low µg readings read as mg/m³), 653 for Wazirpur, whose source reported mg/m³ (median 1.1-1.7). The rest was filled with seasonal or series means.
- **Other gaps:** dwarka_sector8 has no NO2 before 2025; chandni_chowk none in 2021; sector1_noida has only CO in 2022.
- **2025 values** (CO 0.75-1.5, NO2 25-91, SO2 6-19) match the R3 rules: v3 CO was mg/m³, NO2 and SO2 µg/m³.
- **Model sensitivity to CO** (real artifact, parity fixture, CO fixed for all 30 days and 10 stations): mean |ΔAQI| 7.3 at 0 mg/m³, 5.8 at 1, 0.95 at 5, 55.6 at 20, 173 at 50. A +20% step in every input moves AQI by 0.6-3.9 for pollutants and 18.5 for AQI itself. Real CO (~1 mg/m³) therefore sits below where training put most CO and shifts forecasts by about 6 AQI points.

#### R2: Archive unit history
`scripts/audit_archive_units.py` samples 2 days per month from 2019-01 to now for the 10 training IDs and records per sensor and month the unit label, count, median and p99. Output: committed `docs/data/archive_units.md` showing every label switch and the values either side of it.
Tests: `test_audit_units_records_label_per_sensor_month`, `test_audit_units_detects_label_switch_and_reports_both_medians`, `test_audit_units_missing_month_is_reported_not_fatal`.

**Done (2026-12-19, 9a3cf66):** `scripts/audit_archive_units.py` (monthly sampling, plus `--daily START END`), parsed readings now carry `sensor_id`, 11 new tests. Outputs committed: `docs/data/archive_units.md`, `docs/data/archive_units_2026-12.md`, and the conclusions in `docs/data/unit_rules.md`. 436 tests pass, `validate` green, image 336.6 MB. Findings:
- **The `ppb` label is wrong.** From 2025-02 new sensors label CO, NO2 and SO2 as `ppb`; all 10 switched back to `µg/m³` on 2026-12-07/08 with no step in the values. CO `ppb` values are mg/m³ (×1,000 across the switch); NO2 and SO2 `ppb` values are µg/m³ (NO2 week medians 0.6-1.05× across the switch, where true ppb would be 1.88×; SO2 about 1.1×, where true ppb would be 2.62×).
- **Archive gap.** No station has files from 2022-11 to 2025-01, or from 2019-01 to about 2019-06. The archive therefore covers only part of training's span (2019-01 to 2025-02). This limits R5's climatology to about 2019-07 to 2022-10 and is a question for R1: the raw training CSVs show what the v3 API gave for those years.

#### R3: Unit resolution from evidence
`core/units.py` gets a rule table keyed by (pollutant, label) with an expected magnitude band, derived from R2. `resolve(pollutant, value, label) -> Resolved(value, rule_id)`. A value outside every band is rejected as `unresolved`, never guessed.
Tests: `test_units_co_ppb_label_small_values_are_mgm3`, `test_units_co_ugm3_divided_by_1000`, `test_units_no2_ppb_rule_matches_archive_evidence`, `test_units_value_outside_every_band_is_unresolved`, `test_units_mixed_labels_within_one_day_resolved_per_reading`.

**Done (2026-12-19, b1bb4ee):** `core/units.py` now exposes `resolve(pollutant, value, label) -> Resolved(value, rule_id)` with the five rules of `docs/data/unit_rules.md`; anything else is `unresolved` (value `None`). `to_model_units` and its tests are removed: they converted `ppb` as true ppb, which R2's evidence contradicts. 444 tests pass, `validate` green, image 336.6 MB. Real check on location 10831: CO daily mean 0.79 mg/m³ (2026-01-05, `ppb`), 1.11 (2026-12-07, `ppb`), 1.36 (2026-12-08, `µg/m³`), 0.93 (2021-01-05, `µg/m³`, hourly file), and 1.00 for 8472 on 2026-12-13; no reading unresolved.

#### R4: Training-fidelity serving (D10)
`docs/specs/serving-fidelity.md`, one rule per line citing the training source: hourly grouping by hour start in IST; per-hour bounds (pm 0-1000, no2/so2/o3 0-500, co 0-50, revisited after R1); daily mean only with ≥4 valid hours; CPCB-style AQI from daily means as the max sub-index over pm25, pm10, no2, so2 and o3, one pollutant enough, top breakpoint → 500, capped at 500, no CO; gap fill by interpolation of interior gaps ≤3 days, then station climatology (R5), never after the latest real day, every filled day `imputed=true`. Rewrites 4.3 and 4.4 (see their amendments).

**Done (2026-12-19, 0f9f737):** `docs/specs/serving-fidelity.md` written, every rule citing `preprocess.py` lines. Docs only; 444 tests unchanged. Changes from the plan above, from reading `preprocess.py` closely:
- **CO (user decision 2026-12-19, "training's CO"):** nine slots always take training's CO fill for that station and calendar day (`co_source: "training_fill"`, not counted as imputed); Wazirpur, which learned real CO, uses observed CO with the 0-50 mg/m³ bound.
- **Short gaps:** training's `interpolate(method="time", limit=3)` fills the first 3 days of *every* missing run, not only gaps of ≤3 days, and holds the last value for the first 3 days of a run with no later valid day. Serving copies that, looking back 3 days before the window.
- **AQI input** is `compute_aqi` on the *filled* daily values, as training computed it.

#### R5: Training fill table (redefined 2026-12-19)
Training had no data in 2023 or 2024 (R1), so `preprocess.py` filled every 2024 day with its seasonal rule over all training years, which is exactly the value that rule gives any later date. The table is therefore training's own 2024 rows, not a rebuild from the archive (the old plan: about 22k GETs, and v3-vs-archive differences).
- The user runs `extract_training_fill.py` (scratchpad, stdlib only) on the research repo's `processed/features_matrix.csv`. It writes station × feature (pm25, pm10, no2, so2, o3, co, aqi) × calendar day for 2024, and prints, per station and feature, the 2023-vs-2024 difference (expected 0: same rule).
- The table is committed as package data and loaded once at startup by `core/training_fill.py`.
- **Check:** the first test window of the parity fixture is 2024-02-26 to 2024-03-26; all 2,100 of its inputs, denormalized, must equal the table.
Tests: `test_training_fill_schema_has_ten_stations_seven_features_366_days`, `test_training_fill_feb29_uses_2024_value`, `test_training_fill_lookup_by_calendar_day`, and a parity-tier `test_training_fill_matches_parity_fixture_window` (real-artifact job).

**Done (2026-12-20, a7afab6):** the user ran the extract on `features_matrix.csv` (11 stations; vasundhra dropped). 2023 and 2024 values are identical for every station and feature, as the rule predicts. Committed as `src/aerocast/core/training_fill.json` (package data, rounded to 6 decimals, 461 KB) with `core/training_fill.py` (`load_training_fill`, `TrainingFill.value(slot, feature, day)`; schema checks for 10 slots in model order, 7 features, 366 finite non-negative values). **Check:** all 2,100 inputs of the real parity fixture's window match the table (max normalized diff 6.6e-8 before rounding; the parity test uses atol 1e-6 and passes against `models/`). Shapes worth knowing: CO fill at bawana is 0 for over half the year and at dwarka_sector8 has a median of 13 mg/m³ (junk training values); dwarka NO2 and anand_vihar SO2 have only 20 distinct values (mostly the series mean). 456 tests pass (1 parity test skipped on the dummy bundle by design), `validate` green, image 336.6 MB, and the table loads inside the image.

#### R6: Input guard (D11), in 4.6
`core/guards.py`: physical plausibility bands per pollutant with floors and ceilings (for example a daily CO mean below 0.05 mg/m³ is implausible for Delhi), and a per-feature clipped share above 10% from `normalize_window`. A failure persists a failed run with a reason and returns 422 `input_out_of_range`.
Tests: `test_guard_rejects_co_scaled_1000x_down`, `test_guard_rejects_feature_with_over_ten_percent_clipped`, `test_guard_passes_baseline_like_window`, `test_forecast_job_guard_failure_persists_failed_run`.

#### R7: Transparency in the API, in 4.7
`/forecast` items gain `station: {slot, source_name, source_location_id, latitude, longitude}`, `lead_days` and `imputed_inputs`. The response gains `data_through` and `aqi_method: "cpcb_style_daily_mean"`. `/model-info` gains `known_limitations` from a committed `docs/specs/known_limitations.json`, mirrored by spec §15. (Built in 4.7 as package data, `src/aerocast/core/known_limitations.json`, so the container has it.)
Tests: `test_forecast_item_names_true_source_station`, `test_forecast_lead_days_counts_from_today_ist`, `test_model_info_lists_known_limitations`.

#### U: Upstream v2 spec (Track B)
`docs/upstream/model-v2-requirements.md`, for the user to implement in the research repo: name-correct station IDs (Anand Vihar needs a training-era ID, because 235 has no 2019-24 files), units per `docs/data/archive_units.md` with CO kept in mg/m³, preprocessing identical to `serving-fidelity.md` with past-only climatology, split before imputation, metrics on non-imputed targets with persistence and climatology baselines, and raw per-feature p01/p99 and units added to `baseline_stats.json`. aerocast follow-up (D12): bump the manifest, migration `0003`, regenerate the climatology, `parity-real` green, shorten the known limitations. Numbers come from R1/R2, never invented.

**Done (2026-12-20, 0fb82b3):** `docs/upstream/model-v2-requirements.md`: the v1 problems with evidence; the archive as the single source with the R3 unit rules and no window across the 2022-11 to 2025-01 gap; name-correct IDs per slot; train-split-only climatology and scaler, split before filling; usable windows (≤3 filled input days, observed targets); MAE/RMSE per lead day next to persistence and climatology baselines, with v2 replacing v1 only if it beats persistence; the release additions (`training_fill.json`, raw p01/p99 and units, split dates); aerocast's swap steps (D12). Left to the user: the anand_vihar ID (235 has no 2019-24 files) and lodhi_road SO2 (5634 reports none). Docs only; 456 tests unchanged.

## Context

Phases 1–3 are done and green: skeleton, persistence, inference. Phase 2 is PR #1 and Phase 3 is PR #2, stacked on #1. This plan covers everything left: getting data in, caching and metrics, drift, deploy, and measurement. Once approved it is saved as `docs/PLAN.md` and committed (`docs: add build plan`) as the first commit on `feat/phase-4-data-flow`. That branch comes off `feat/phase-3-inference` because #1 and #2 aren't merged yet. Each later phase gets its own branch, a `make validate` gate and a PR. Before each phase starts, its section is refined again in plan mode against the code that exists by then.

### Decisions already made (2026-12-15), where the spec and the artifact disagree

| # | Topic | Decision | Spec impact |
|---|---|---|---|
| D1 | OpenAQ station IDs | A committed discovery script proposes the 10 location IDs. **The user reviews them** before Alembic data migration `0002` seeds `stations` | None. Fills a gap the spec leaves |
| D2 | `aqi` feature (OpenAQ has no AQI) | **Superseded by D10 (2026-12-19).** CPCB sub-index AQI from daily means, as pure functions in `core/aqi.py`. Needs ≥3 pollutants including PM2.5 or PM10, otherwise null. The daily mean stands in for the O3/CO 8-h max | Deviation, recorded in an ADR |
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

**Done (2026-12-17, bf3b0f7):** migration `7f3a9c1e5b20` adds `archive_name` and seeds the 10 training IDs. 426 tests pass, `validate` green, image 336.6 MB. Applied to a throwaway `postgres:16`; the SELECT returned 10 rows, slots 0-9, IDs 8472, 11603, 6931, 6924, 8235, 7005, 8239, 10831, 6980, 8915. Deviation: `test_repositories.py` and `test_session_scope.py` assumed an empty `stations` table, so each now clears it in a fixture. No test body or assertion changed.

### Phase 4.3: CPCB AQI calculation
**Amended (audit 2026-12-19, D10):** the AQI follows training, not D2: max sub-index over pm25, pm10, no2, so2 and o3, one pollutant enough, top breakpoint → 500, capped at 500, no CO, breakpoints copied from `preprocess.py`. Tests below are replaced by `test_training_aqi_excludes_co`, `test_training_aqi_one_pollutant_is_enough`, `test_training_aqi_above_top_breakpoint_is_500` and `test_breakpoints_match_cpcb_table`.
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

**Done (2026-12-20, 99b905a):** `core/aqi.py` gains `BREAKPOINTS` (copied from `preprocess.py` l. 71-111, CO left out), `sub_index` and `training_aqi`: max sub-index over pm25, pm10, no2, so2 and o3, one pollutant enough, 500 above the top segment, capped at 500, `None` with no pollutant; negative or non-finite values raise. 26 new tests: hand-computed breakpoints, a worked day (AQI 234.0), CO excluded, and a real check that `training_aqi` on the committed training fill's pollutants reproduces its `aqi` column on all 3,660 station-days (abs 1e-5). 482 tests pass (1 skipped by design), `validate` green, image 336.6 MB; PR #3 CI green including the real-artifact parity job.

### Phase 4.4: Ingestion service
**Amended (2026-12-20, user decision):** gap filling runs **at window build**, not at ingest. `observations` stores only observed daily values (null when missing); the forecast job fills the 30-day window plus 3 days of lookback with a pure function and the R5 table, so a late file can never leave a stale fill behind. 4.4 is split:
- **4.4a** pure functions: `core/daily.py` (hour-start grouping, hourly bounds, ≥4-hour daily mean) and `core/gapfill.py` (training's short-gap rule, then the table).
- **4.4b** migration `0003` drops `observations.imputed` and the repository's imputed count; spec §4 and the gap check move to the window build. (v2's station-ID migration, D12, becomes `0005`; 4.6 took `0004`. Later moved to `0006`: 6.4 took `0005`.)
- **4.4c** `data/ingest.py`: fetch, resolve units, daily means, observed AQI, idempotent upsert; integration tests with respx and testcontainers.

**4.4a Done (2026-12-20, b548729):** `core/daily.py` and `core/gapfill.py`, 22 new tests. The short-gap expectations come from pandas 3.1.2 running training's exact call; a fuzz run of 2,000 random gappy series (scratchpad venv, not in the repo) matched pandas on every value. 504 tests pass (1 skipped by design), `validate` green, image 336.6 MB.

**4.4b Done (2026-12-20, 2cbf264):** migration `0003` (`b4e1d27c9a03`) drops `observations.imputed`; the downgrade restores it as `0001` made it. `ObservationRecord` loses the field and now forbids unknown fields; `count_imputed_between` and `count_imputed_days_per_station` are removed with their 6 tests (the behaviour no longer exists); `check_gaps` stays for window build. Spec §4 amended. 500 tests pass (1 skipped by design), `validate` green (the migration-vs-ORM diff test included), image 336.6 MB.

**Fidelity check before 4.4c (2026-12-21, 4914d69):** training's observed daily values for 2025-02-18 to 28 (the user extracted them from `features_matrix.csv`) against `resolve` → `daily_means` → `training_aqi` on the same archive days, 10 slots:
- 2025-02-18 has no archive file at any station; training's value for that day was itself a fill. Lodhi Road O3 is missing on 5 days in both.
- First run: CO 91 of 99 days within 5%. Cause: R3's `co_ppb_mislabel` band started at 0.01, while training's 0-50 bound keeps zeros. **Fixed**: the band now starts at 0 (two new unit tests; `unit_rules.md` updated).
- After the fix, every feature has a median difference of 0.02-0.05% and a p90 of 0.1%; pm25, pm10, so2, o3, co and AQI are within 5% on every compared day. The one residual: NO2 at the bawana slot (location 11603, the IITM-run Chandni Chowk station) differs 6-35% on 4 of 10 days, while every other station is within 0.1%. Probably the v3 API built that station's hourly NO2 differently; recorded, not guessed at.
502 tests pass (1 skipped by design), `validate` green, image 336.6 MB.
**Amended (audit 2026-12-19, D10):** readings go through R3 unit resolution, then hourly means by hour start in IST, per-hour bounds, and a daily mean only with ≥4 valid hours. Gaps follow `docs/specs/serving-fidelity.md` §6: the first 3 days of every missing run interpolated (or the last value held, for a run with no later valid day), then the R5 training fill table; nothing past the latest real day; forward fill is dropped. CO for nine slots is always the table value (§5). New tests: `test_hourly_grouping_uses_hour_start_ist`, `test_daily_mean_requires_four_valid_hours`, `test_bounds_drop_hours_before_mean`, `test_short_gap_fills_first_three_days_of_any_run`, `test_trailing_run_holds_last_value_three_days`, `test_window_never_extends_past_latest_real_day`, `test_co_uses_training_fill_except_wazirpur`.
Goal (4.4c): For a date range, fetch every station's archive files, resolve units, build daily means, compute training's AQI from the observed means, and upsert observed values only. Running it again gives the same result. A 40-day backfill is about 400 small GETs, made in sequence.
Negative values occur in the archive (seen for location 8118, probed 2026-12-17); no unit rule accepts them, so they are dropped before the daily mean.
Depends on: 4.1, 4.2b, 4.3, 4.4a, 4.4b
Files: `src/aerocast/data/ingest.py`, `tests/unit/test_ingest.py`, `tests/integration/test_ingest.py`
Tests (written first; the old forward-fill tests are obsolete, filling is 4.4a's and runs at window build):
- `test_build_record_converts_units_before_daily_mean`
- `test_build_record_drops_negative_readings_before_daily_mean`
- `test_build_record_counts_unresolved_readings_per_pollutant`
- `test_build_record_aqi_excludes_co`
- `test_build_record_under_four_hours_stores_null`
- `test_build_record_keeps_observed_co_for_every_station`
- `test_ingest_range_upserts_one_row_per_station_day`
- `test_ingest_rerun_is_idempotent`
- `test_ingest_converts_units_before_storing`
- `test_ingest_missing_file_writes_no_row_and_is_reported`
- `test_ingest_late_file_replaces_earlier_row`
- `test_ingest_range_over_limit_raises_validation_error`
- `test_ingest_start_after_end_raises_validation_error`
- `test_ingest_upstream_failure_propagates_and_writes_nothing`

Verification: the integration tests run against testcontainers Postgres with respx serving archive files; a real 3-day ingest from the live archive into a throwaway Postgres.
Done when: tests green and `validate` green

**4.4c Done (2026-12-22, 2d09158):** `data/ingest.py`: `build_record` (resolve → `daily_means` → `training_aqi`, observed CO kept at every station, unresolved readings counted per pollutant) and `ingest_range` (range checks raise `ValidationFailedError` before any download; every file is fetched before one upsert, so a download failure writes nothing; a missing file writes no row and is listed in `days_without_file`; returns `IngestReport`, 4.5's response body). Deviation from the 4.4c plan: one upsert for the whole range instead of one per station, so a failure mid-range leaves the database untouched even before the caller rolls back. 17 new tests. Real check, 2026-12-16 to 18 from the live archive into a throwaway `postgres:16-alpine`: 27 rows, 0 unresolved readings, PM2.5 65-250 µg/m³, CO 0.9-5.0 mg/m³, AQI 118-401; slot 3 (location 6924) had no file on all three days, its last file being 2026-12-15 (see the 4.6 note). 519 tests pass (1 skipped by design), `validate` green, image 336.6 MB.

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
- `test_ingest_returns_counts_upserted_and_days_without_file` (amended 2026-12-22: observations hold no imputed rows; the body is 4.4c's `IngestReport`)
- `test_ingest_upstream_failure_returns_502_envelope`

Verification: `make run`, then `curl -X POST -H "Authorization: Bearer $TOKEN" localhost:8000/internal/ingest -d '{"start_date":…,"end_date":…}'` against the real archive backfills 40 days, and the row counts match in psql.
Done when: tests green, the real backfill has run, and `validate` green

**Done (2026-12-22, 6af00ee):** `api/internal.py`: `require_internal_token` (one router-level `Depends`, `Bearer` scheme, `hmac.compare_digest`, 401 envelope, token never logged), pure `resolve_range` (no body → the 7 days ending `today_ist - INGEST_LAG_DAYS`; end only → 6 days before; start only → ends at the lag; end today or later → 422), and a plain-`def` `POST /internal/ingest` returning `IngestResponse`. `core/clock.py` `today_ist`, injected as a dependency so tests pin the date. `data/ingest.py` `ingest_days` owns the HTTP client and `session_scope`, so `api/` never touches SQLAlchemy. Settings `INGEST_LAG_DAYS` (4) and `INGEST_MAX_DAYS` (92) in `config.py` and `.env.example`; spec §5, §8 and the risks row no longer mention imputed rows. Shared test pieces: `api_client` in `tests/integration/conftest.py`, archive fakes in `tests/integration/archive_helpers.py` (moved out of `test_ingest.py`, no assertion changed). 29 new tests. Deviation: `make run` could not import `aerocast` (the package is never installed; only pytest and Alembic add `src` to the path), so the Makefile and `make.ps1` now pass uvicorn `--app-dir src`. Real backfill through the route (uvicorn on a throwaway `postgres:16-alpine`, throwaway token): no token → 401, `end_date` today → 422; 2026-11-09 to 12-18 → 200 in 182 s, `rows_upserted` 396, 0 unresolved readings, `days_without_file` slot 3 on 12-16/17/18 and slot 9 on 12-08; psql per-station counts (40 ×8, 37, 39) match exactly. 548 tests pass (1 skipped by design), `validate` green, image 336.6 MB.

### Phase 4.6: Forecast job + `POST /internal/forecast`
**Amended (audit 2026-12-19, D11):** R6's input guard runs before inference. A failure persists a failed run and returns 422 `input_out_of_range`.
**Note (2026-12-22, from the 4.4c real check):** location 6924 (slot 3) published nothing after 2026-12-15 while the other nine reached 12-18. One station dark for more than 3 days trips the >3-of-30 refusal for the whole run, since the model needs all 10 slots. 4.6 must report which station caused an `insufficient_data` failure. **Resolved 2026-12-23 (D14):** refuse and name the station; no serving from the table.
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

**Done (2026-12-23, bb66ec8):** migration `0004` (`c8f2a61d0e47`) adds `forecast_runs.failure_code`, `failure_detail` and `imputed_days`, with a check that a run is failed exactly when it has a failure code. `core/window.py`: `choose_window_end` and `build_window` (3 lookback days, `fill_series` with the training fill table, CO from the table except at Wazirpur, AQI recomputed on filled values, imputed days and last observed day per station). `core/guards.py` (R6): `check_scale` (observed over training's seasonal mean outside 0.1-10) and `check_clipping` (more than 10% of a feature clipped), both `InputOutOfRangeError` (422 `input_out_of_range`); `NormalizedWindow` gains `clipped_by_feature`. `check_gaps` names each offending station by slot, archive station and location, with its last observed day (D14). `data/forecast_job.py`: `run_forecast_job` and `forecast_now`, which commits a failed run before raising. `POST /internal/forecast` returns 201 `ForecastRunResponse`. Deviations: (1) the job lives in `data/`, beside `ingest.py`, not `core/`, since it orchestrates repositories; (2) the window ends on the latest date a majority of stations have data for, not simply the latest ingested day, so one dark station cannot freeze the window; (3) migration `0004` was not in the original plan (D11 needs a stored reason, R7 needs imputed counts), so v2's migration moves to `0005`; (4) `test_migration_0003_downgrade_restores_imputed_false` now downgrades to 0003's parent revision instead of `-1`, and the repository tests' `_create_run` helper passes a failure code for failed runs; no assertion changed; (5) `core/features.py` is 303 lines, past the ~300 split signal but under the 350 cap. 45 new tests. Real run on the real model (uvicorn, throwaway `postgres:16-alpine`, throwaway token): ingest 2026-11-16 to 12-18 (326 rows), then `POST /internal/forecast` → 201, window 11-19 to 12-18, imputed days slot 3: 3 and slot 9: 1, 0 clipped values, guard passed, 70 rows in psql, predicted AQI 193-246; then ingest 12-19 (slot 3 still dark) and forecast → 422 `insufficient_data` naming "dwarka_sector8 (Indirapuram, Ghaziabad - UPPCB, location 6924): 4 imputed days, last observed 2026-12-15", and a `failed` row with `failure_code` in psql. 593 tests pass (1 skipped by design), `validate` green, image 336.6 MB.

### Phase 4.7: `GET /forecast` and `GET /forecast/history`
**Amended (audit 2026-12-19):** R7's transparency fields go into the response schemas and `/model-info`.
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

**Done (2026-12-23, this commit):** `api/forecasts.py` (new router): `GET /forecast` (latest successful run; `?station=` with unknown or negative → 422, `?date=`; no run → 404) and `GET /forecast/history` (`start` and `end` required, reversed or over 92 days → 422; one item per run, station and target date, no dedupe, with `lead_days_at_generation` and `observed_aqi`). R7: each item has `station: {id, slot, source_name, source_location_id, latitude, longitude}`, `lead_days`, `imputed_inputs` and `co_source`; the response has `data_through` and `aqi_method`; `/model-info` has `known_limitations`. `data/forecast_reads.py` owns the session so `api/` stays free of SQLAlchemy. Repositories gain `list_forecast_history_with_runs` and `observed_aqi_between` (the architecture test's expected names updated to match). `today_ist_dependency` moves to `api/dependencies.py`, shared by both routers. The test archive helper gains optional gases (`FULL_GASES`); its defaults are unchanged. Deviations: (1) `known_limitations.json` is package data in `src/aerocast/core/`, not `docs/specs/`, because the container does not ship `docs/`; a test keeps its titles equal to spec §15's, in order; (2) `/forecast` items are a flat list, one per station and target date, each carrying its station; (3) the routes live in a new `api/forecasts.py` rather than `routes.py`, keeping both under 200 lines. 32 new tests, including the four Phase 4 acceptance tests in `tests/integration/test_phase4_acceptance.py`.

**Phase 4 gate (2026-12-23):** acceptance tests, the full suite and `validate` green (625 passed, 1 skipped by design, image 336.6 MB, the image loads both packaged data files). Real local run with `postgres:16-alpine` and `redis:7-alpine` via `docker run`, the real model and a throwaway token: `/ready` 200 with model, database and cache all true; `GET /forecast` 404 before any run; ingest 2026-11-16 to 12-18 from the live archive (326 rows, 4 days without a file, 0 unresolved readings); `POST /internal/forecast` 201; `GET /forecast` returned 70 items over all 10 stations, `data_through` 2026-12-18, lead days -4 to 2, `imputed_inputs` 3 for dwarka_sector8 and 1 for wazirpur, `co_source` observed for wazirpur's 7 items and training_fill for the other 63; `?station=3&date=2026-12-23` named "Indirapuram, Ghaziabad - UPPCB", location 6924; `/forecast/history` for wazirpur listed 7 predictions with `observed_aqi` null (those days are not ingested yet); `/model-info` listed the 6 limitation codes. psql: one ok run with 70 forecasts.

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

**Refined 2026-12-23, before starting (against `5ce9d10`):**
1. Each acceptance test arrives with the subphase that makes it pass, written before that subphase's code, so no commit carries a failing test.
2. 5.3's job file is `data/forecast_job.py` (it moved there in 4.6).
3. The inference histogram is observed inside `run_inference`, which `/predict` and the forecast job share.
4. Cache key `forecast:{run_id}:{station|all}:{date|all}`; the spec's key gains the date filter.
5. The cache stores the read (`LatestForecast`), not the response, so `lead_days` is computed per request and stays right across IST midnight.
6. `aerocast_input_guard_failures_total{reason}` is labelled with the run's failure code (`insufficient_data`, `input_out_of_range`).
7. `aerocast_forecast_lead_days` is the latest successful run's furthest lead day, `(data_through + 7) - today_ist`, computed on each scrape, so it falls when runs stop; NaN before any run.
8. 5.3 adds `data/freshness.py` (startup seed) and a `latest_ingested_at` repository reader; 5.5's dependency lives in `api/dependencies.py`.

**Phase acceptance tests** (`tests/integration/test_phase5_acceptance.py`, using fakeredis):
- `test_phase5_repeated_forecast_reads_move_hit_counter_in_metrics`: 5 reads, `/metrics` shows hit=4 and miss=1.
- `test_phase5_new_run_structurally_invalidates_cache`: a new run means the next read is a miss and returns the new `run_id`.
- `test_phase5_metrics_exposes_every_spec_section7_name`
- `test_phase5_predict_rate_limit_returns_429_envelope`

### Phase 5.1: Metric definitions + `/metrics`
**Amended (audit 2026-12-19):** also `aerocast_unit_unresolved_total{pollutant}`, `aerocast_input_guard_failures_total{reason}` and `aerocast_forecast_lead_days`.
Goal: Every metric in spec §7, plus `aerocast_drift_breached` and `aerocast_drift_z`, is defined in one module and exposed on the endpoint.
Depends on: Phase 4
Files: `src/aerocast/monitor/metrics.py`, `src/aerocast/api/routes.py`, `tests/unit/test_metrics.py`
Tests (written first):
- `test_metrics_endpoint_content_type_is_prometheus_text`
- `test_metrics_names_and_labels_match_spec` (parametrized)
- `test_model_info_gauge_is_one_with_version_and_checksum`

Verification: `curl localhost:8000/metrics` lists every name.
Done when: tests green and `validate` green

**Done (2026-12-23, 913a214):** `monitor/metrics.py` defines all 13 series on the default registry (spec §7's eight, the three drift gauges, `unit_unresolved_total`, `input_guard_failures_total`, `forecast_lead_days`), with `set_model_info` (keeps one series), `set_latest_data_through`, `forecast_lead_days` (scrape-time) and `render`. `GET /metrics` in `routes.py`; the lifespan sets `aerocast_model_info` when the bundle loads. Deviation: `disable_created_metrics()`, so no `*_created` series count against the Grafana Cloud free tier's series limit (`type: ignore[no-untyped-call]`, the library leaves it unannotated). 20 new tests, including `test_phase5_metrics_exposes_every_spec_section7_name`. Real check: uvicorn with the real model, `curl /metrics` → 200 `text/plain; version=1.0.0`, 13 `# HELP aerocast_*` lines, `aerocast_model_info{checksum="bc6f20f4…",version="1.0.0"} 1.0` matching `/model-info`, `aerocast_forecast_lead_days NaN` (no run yet).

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

**Done (2026-12-23, 7cd4890):** `RequestContextMiddleware` records `aerocast_http_requests_total` and `aerocast_http_request_duration_seconds` in its `finally`, so handler errors and unhandled 500s count too, through `metrics.record_http_request`. The `path` label is the matched route's template (`scope["route"].path_format`) or `unmatched`, never the raw path. 5 tests in `tests/integration/test_http_metrics.py` (a test-only `/test-items/{item_id}` route proves template labelling; one extra test covers the 500 case). These tests exposed a Phase 3 bug: `/predict` with fewer than 7 features per station answered 500 (`IndexError` in `validate_raw_window`, which ran before the shape check). Fixed separately in `11ee62e` (`fix(predict)`): `validate_raw_window` now checks rank and feature count first, 422 `validation_failed` naming the expected count and the shape received (5 tests); `core/features.py` is now 309 lines, under the 350 cap. Real check: uvicorn with the real model; 3× `/health`, `/model-info`, `/nope/42`, and a bad-shape `/predict` (422), then `/metrics` showed `/health` 200 ×4 (3 plus the startup poll), `/model-info` 200 ×1, `unmatched` 404 ×1, `/predict` 422 ×1, with matching duration counts.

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

**Done (2026-12-23, e793a06):** `run_inference` observes `aerocast_inference_duration_seconds` (covers `/predict` and the job). After their transactions commit, `ingest_days` calls `metrics.record_ingest_success` (timestamp, plus `unit_unresolved_total` by pollutant) and `forecast_now` calls `record_forecast_success` (timestamp and the lead-days window end) or, for a failed run, `record_forecast_refused(code)`, leaving the success timestamp alone. `data/freshness.py` `seed_freshness_gauges` reads the newest `observations.ingested_at` (new repository reader `latest_ingested_at`, added to the architecture test's names) and the latest ok run; the lifespan awaits it in a worker thread, and a database error is logged and startup continues. Deviation: the job-metric tests live in a new `tests/integration/test_job_metrics.py` rather than spread over the existing files. 10 new tests. Real check (throwaway `postgres:16-alpine`, real model, live archive): on an empty DB the gauges read 0 and lead days NaN; after ingest 2026-11-16 to 12-18 (200) and a forecast (201), the forecast gauge matched psql's `generated_at` to 0.07 s, lead days 2 ((12-18 + 7) − 12-23), inference count 1; after a restart both timestamps were reseeded exactly to the psql values. The ingest gauge reseeds about 120 s earlier than the in-process value, because `ingested_at` is the transaction's start (`now()`) and the backfill transaction lasts the fetch; documented in `seed_freshness_gauges`.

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

**Done (2026-12-23, e655f87):** `data/cache.py` gains `CACHE_TTL_SECONDS` (6 h), `forecast_cache_key` (`forecast:{run_id}:{station|all}:{date|all}`) and `read_through(key, load)`, which counts one hit or miss per call. `read_latest_forecast` validates the station and finds the latest `run_id` in Postgres, then caches the read (`LatestForecast`, through a pydantic `TypeAdapter`), so `lead_days` is still computed per request; hit and miss take the same JSON round trip. `/forecast/history` is not cached. Deviation: one `read_through` replaces the planned `cache_get`/`cache_set` pair, because on Windows an unreachable Redis *times out* (2 s per address) rather than refusing; after a failed lookup the write is skipped, so a dead cache costs one timeout per read, not two. For the same reason the `api_client` test fixture now puts a per-test fakeredis (new `fake_redis` fixture) behind `cache.get_client`; Postgres stays real. New `tests/integration/run_helpers.py` (`seed_ok_run`). 15 new tests, including the two cache acceptance tests. Real check (throwaway `postgres:16-alpine` and `redis:7-alpine`, real model, live ingest 2026-11-16 to 12-18, forecast 201): 5× `/forecast` → `/metrics` miss 1, hit 4; Redis held `forecast:<run_id>:all:all` with TTL 21599 s; hits about 12 ms against 28 ms for the miss; a second forecast run changed the `run_id` and the next read was a miss; with Redis stopped, `/forecast` still answered 200 with all 70 items in 2.03 s (one timeout), counted a miss and logged `cache_lookup_failed` once.

### Phase 5.5: `/predict` rate limit
**Note (audit 2026-12-19):** `/predict` is unrated until here. Acceptable, because nothing is deployed before Phase 7.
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

**Done (2026-12-23, 0bd26a4):** settings `PREDICT_RATE_LIMIT_PER_MINUTE` (default 60, a config default, not a measured capacity) and `CLIENT_IP_HEADER` (unset by default; only when set is the header trusted, so a client cannot choose its own key), both in `.env.example`. `data/cache.py` `hit_rate_limit`: a fixed one-minute window, `INCR` plus `EXPIRE 60` in one pipeline on `ratelimit:predict:{ip}:{minute}`, failing open on any Redis error. `RateLimitedError` (429 `rate_limited`); `AerocastError` gains optional `headers`, which the single handler passes through (`Retry-After`). `api/dependencies.py` gains `unix_time_dependency` (overridable, so tests cannot straddle a minute), `client_ip` and the plain-`def` `enforce_predict_rate_limit`, attached to `/predict`. Test infrastructure: the per-test fakeredis moves to the root conftest as an autouse patch of `cache.get_client`, so no test reaches a real Redis (an unreachable one times out on Windows); `api_client` no longer patches it itself. 9 new tests, including `test_phase5_predict_rate_limit_returns_429_envelope`. Real check (`redis:7-alpine`, real model, limit 5): 7 posts → 200 ×5 then 429 ×2, `Retry-After: 32`, envelope `rate_limited` with the limit and wait; key `ratelimit:predict:127.0.0.1:<minute>`; with Redis stopped, `/predict` answered 200 after one 2 s timeout and logged `rate_limit_unavailable`.

**Phase 5 gate:** acceptance tests, suite and `validate` green, plus a real local run showing the cache hit ratio moving in `/metrics`. Then PROGRESS, push, PR.

**Phase 5 gate passed (2026-12-23):** all 4 acceptance tests, the full suite and `validate` green (689 passed, 1 skipped by design, image 336.6 MB). One fresh end-to-end run with throwaway `postgres:16-alpine` and `redis:7-alpine`, the real model, a shell-generated token and `PREDICT_RATE_LIMIT_PER_MINUTE=5`: `/ready` 200 with model, database and cache true; live ingest 2026-11-16 to 12-18, 326 rows, 0 unresolved; forecast 201; 5× `/forecast` → `/metrics` `cache_events` miss 1, hit 4 (the spec gate); a second forecast changed the `run_id` and the next read was a miss (miss 2, hit 5); freshness gauges: forecast equal to psql's `generated_at` within 0.09 s, lead days 2, inference count 2; after a restart the ingest and forecast timestamps were reseeded exactly to the psql values and lead days stayed 2; 7× `/predict` → 200 ×5 then 429 ×2 with `Retry-After: 41`, and `http_requests_total` for `/predict` showed 200 ×5 and 429 ×2. All containers and servers stopped.

---

## Phase 6 — Drift (branch `feat/phase-6-drift`)

**Spec gate:** a drift run is persisted (the dashboard view comes in Phase 7).

**Refined 2026-12-24, before starting (against `964a508`), with two user decisions:**
1. **User:** migration `0005` adds `z_30d`, `z_7d`, `n_observations`, `psi_observations` and `reason` to `drift_runs` and makes `psi`, `ks_stat`, `ks_pvalue` nullable, so every stored verdict explains itself. v2's migration (D12) moves to `0006`.
2. **User:** CO drift compares observed CO at all 10 stations with the baseline, not only what v1 feeds the model (training-fill CO at 9 slots): the check is about the data, watches for unit errors, and stays meaningful under v2.
3. Thresholds are read from the artifact's `drift_check` (z 3.0, PSI 0.25), not hard-coded. The PSI volume rule stays as planned: a 90-day window, counted only with at least 810 of 900 station-days observed. The artifact's `min_observations: 20000` counts overlapping 30-day windows (300 each), about 67 windows or about 96 distinct days, which is "roughly a season".
4. The F7 7-day z-check uses the same 3.0 (nothing else is backed by the artifact). "Guard metrics feed `drift_breached`" is read as Phase 7's alert combining both series; drift verdicts come from drift statistics only.
5. Windows end on the latest observed date, so the archive's lag never counts as empty days.
6. The orchestrator is `data/drift_job.py` (it uses repositories); `monitor/drift.py` stays pure. Migration is a new 6.4; the orchestrator and route become 6.5.
7. A feature with no observations still gets a row, with null statistics and reason `no observations`; an empty window is 422 `insufficient_data` with no rows.
8. **User, after 6.5's real run:** PSI reads a full year, `PSI_WINDOW_DAYS = 365`, counted with at least 90% of the year's station-days (3285 for 10 stations), replacing refinement 3's 90 days. On real data a 90-day window breached for pm25, o3 and aqi on season alone. Until a year is stored, PSI is recorded but cannot breach, so a new deployment backfills 365 days (Phase 7).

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

**Done (2026-12-24, 28c8774):** `monitor/drift.py` `psi(values, *, bin_edges, frequencies, epsilon=PSI_EPSILON)`: values clipped into the edges and binned with the last bin closed, both shares floored at `1e-4`, `ValueError` for an empty sample or a malformed histogram (edge count, non-increasing edges, negative share). 9 tests in `tests/unit/test_drift_psi.py`, hand calculations in the docstrings (the three-bin case is 0.549775). Real check: a sample rebuilt from each of the real baseline's 7 histograms (465,000 values, at bin centres) scores PSI 0.0 against itself, as the artifact's note says the train split does.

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

**Done (2026-12-24, efe9c90):** `histogram_cdf` (piecewise linear through `np.interp`, shares normalised, 0 below the first edge and 1 above the last), `ks_statistic` (`max(D+, D-)` over the sorted sample) and `kolmogorov_pvalue(d, n)` (`Q(sqrt(n) d)`: the alternating series for lambda >= 1.18, the theta-function form below it where the alternating one converges badly; numpy only, clamped to [0, 1]). 10 tests in `tests/unit/test_drift_ks.py`, including continuity across the switch (both forms agree to 8 decimals at 0.8 to 1.4). Real check: samples drawn from each of the real baseline's 7 histograms (uniform within bins, the D4 model) at n = 300 and 5000 gave D from 0.012 to 0.074 and p-values spread over (0.013, 0.81), as a null test should; 2 of 14 fell under 0.05, which is why KS stays information only (D3).

### Phase 6.3: z-score, volume rule, breach decision, baseline loading
**Amended (audit 2026-12-19, F7):** besides D3, a 7-day window z-check and the guard metrics feed `drift_breached`. Test: `test_drift_short_window_catches_scale_shift`.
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

**Done (2026-12-24, a751281):** new `core/baseline.py`: `FeatureBaseline`, `DriftBaseline` and `load_baseline` (thresholds read from the artifact's `drift_check`; `ModelLoadError` for a missing `drift_check`, a feature order unlike the scaler's, a malformed histogram or a non-positive std). `ModelRegistry` gains `baseline`; `baseline_stats.json` joins the required files. New `monitor/drift_decision.py`: `z_score` (population sigma), `psi_min_observations` (810 for ten stations), `FeatureDrift` and `evaluate_feature` (D3 plus the F7 7-day z, a reason naming every check, null statistics and `no observations in the 30-day window` for an empty feature). Deviations: (1) the decision lives in `monitor/drift_decision.py` and the baseline in `core/baseline.py`, because `drift.py` would have reached 330 lines and `registry.py` 347 (cap 350); for the same reason `Scaler` and `build_scaler` moved from `registry.py` to new `core/scaler.py` (registry now 288 lines; `features.py`, `inference.py` and `test_features.py` import it from there; no assertion changed); (2) the dummy generator now derives each feature's mean and std from its own histogram (they were a fixed 0.2 and 0.1 against random histograms near 0.5, so a sample from the histogram scored z of about 3) and adds `drift_check` with the real thresholds; no extra random draws, so the ONNX, adjacency and parity fixtures are byte-identical; (3) the schema test compares the keys the loader reads, since the real file also records training counts a dummy lacks; (4) baseline tests live in new `tests/unit/test_baseline.py`. Also fixed a pre-existing fixture bug: the committed dummy `manifest.json` hashed the JSON files as CRLF bytes (an earlier generation on Windows) while git stores LF, so the manifest did not match its own fixture on a clean checkout; the generator now writes `newline="\n"`, and `test_committed_fixture_matches_its_manifest` and `test_build_bundle_writes_lf_line_endings` guard it. 22 new tests. Real check: the real bundle loads its baseline with `z_max` 3.0 and `psi_max` 0.25 from the artifact and 7 features in scaler order (pm25 mean 0.1554, std 0.1252 ... aqi mean 0.4377, std 0.2492); `.\make.ps1 parity-real` 8 passed.

### Phase 6.4: Migration `0005`: drift run explanations
Goal: Every stored drift row says why it did or did not breach, and a feature with no observations can still be stored.
Depends on: 6.3
Files: `alembic/versions/0005_drift_runs_explained.py`, `src/aerocast/db/models.py`, `src/aerocast/data/repositories/drift.py`, spec §4, `docs/upstream/model-v2-requirements.md`
Tests (written first):
- `test_migration_0005_adds_drift_explanation_columns` (upgrade, then downgrade to `0004`)
- `test_migration_0005_downgrade_refuses_rows_with_null_statistics`
- `test_insert_drift_results_stores_reason_and_z_scores`
- `test_insert_drift_results_allows_null_stats_for_empty_feature`

Verification: `upgrade head` and `downgrade base` on a throwaway Postgres; `\d drift_runs` shows the new nullable columns.
Done when: tests green and `validate` green

**Done (2026-12-24, 3118b98):** migration `0005` (`5d9e3b7a1c42`, revises `c8f2a61d0e47`) adds nullable `z_30d` and `z_7d` (REAL), `n_observations` and `psi_observations` (INTEGER) and `reason` (TEXT) to `drift_runs`, and makes `psi`, `ks_stat` and `ks_pvalue` nullable. Its downgrade raises rather than delete history when rows hold null statistics. `DriftRun` and `DriftRecord` match: the statistics and counts are optional (z and counts `>= 0`), and `reason` is required on every new record (nullable in the table only for rows written before `0005`). Spec §4 updated; v2's station-ID migration (D12) is now `0006` in this plan and in `docs/upstream/model-v2-requirements.md`. Deviations: (1) the plan's `test_migration_0005_downgrade_round_trip` is folded into `test_migration_0005_adds_drift_explanation_columns`, which upgrades and then downgrades to `0004`, and `test_migration_0005_downgrade_refuses_rows_with_null_statistics` covers the refusal; (2) since `reason` is now required, seven existing `DriftRecord(...)` constructions in `test_repositories.py` and `test_repository_records.py` pass `reason="fixture"`; no assertion changed. 7 new tests. Real check on a throwaway `postgres:16-alpine`: `upgrade head`, then `\d drift_runs` showed the five new nullable columns and nullable `psi`, `ks_stat`, `ks_pvalue`; with one null-statistics row inserted, `downgrade base` raised `RuntimeError: 1 drift_runs rows have null drift statistics; delete them before downgrading past 0005`; after deleting it, `downgrade base` left only `alembic_version`.

### Phase 6.5: Drift job + `POST /internal/drift`
Goal: Read the trailing observations, skipping missing values, normalise them with the scaler, evaluate the 7 features, save them to `drift_runs`, and set the gauges.
Depends on: 6.4
Files: `src/aerocast/data/drift_job.py`, `src/aerocast/api/internal.py`, `src/aerocast/api/schemas.py`, `tests/integration/test_api_internal_drift.py`
Tests (written first):
- `test_drift_requires_bearer_token`
- `test_drift_no_observations_returns_422_insufficient_data`
- `test_drift_skips_missing_values`
- `test_drift_response_lists_seven_features_with_reasons`
- `test_drift_feature_without_observations_gets_null_stats_row`

Verification: on the local stack with real ingested data, `curl POST /internal/drift` returns 200 and 7 rows land in `drift_runs`, with the gauges visible in `/metrics`.
Done when: tests green, all 4 acceptance tests green, and the phase gate passes

**Done (2026-12-24, 5c81a0e):** new `data/drift_job.py`: `run_drift` ends every window on `latest_observation_date` (422 `insufficient_data` and no rows when nothing is stored), reads 90 days, pools each feature's observed values over all stations (nulls skipped), scales them with the scaler's min-max and clips to [0, 1], evaluates 30-day z, 7-day z, 90-day PSI and KS, and stores one row per feature with a shared `run_at`; `drift_now` commits, then sets the gauges. `monitor/metrics.py` gains `record_drift` (NaN for a statistic that could not be computed). `POST /internal/drift` (plain `def`, bearer token) returns 200 `DriftRunResponse` with every feature's statistics, counts, `psi_counted`, verdict and reason. Spec §6 now describes the rule as built (D3, D4, F7). Deviations: (1) the dummy generator now halves each bin's drawn count from the one below (`* 2 ** (9 - i)`, no extra random draws), so the dummy baseline sits low like real pollutants (means 0.12-0.20, std 0.13-0.15); with near-uniform histograms (std about 0.29) a shifted feature clipped to [0, 1] could never reach z 3, and `test_dummy_baseline_leaves_room_for_a_z_breach` pins the property; (2) the acceptance tests found that `drift_runs` REAL columns reject a value that rounds to zero in float32 (Postgres `NumericValueOutOfRange: underflow` on a KS p-value of 1.26e-248), so `DriftRecord` stores any statistic below the smallest normal float32 as 0 (two new tests); (3) KS is recorded in `drift_runs` and the response but has no gauge, as spec §7 lists none; (4) besides the planned route tests, `test_drift_windows_count_back_from_latest_observation` and `test_drift_psi_not_counted_below_volume`. 15 new tests (the 4 acceptance tests included). Real run (uvicorn on the real model, throwaway `postgres:16-alpine` and `redis:7-alpine`, shell-generated token): ingest 2026-09-18 to 12-18 from the live archive in 6 min 43 s, 886 rows (34 station-days had no file); `POST /internal/drift` 200, `window_end` 2026-12-18; 7 rows in psql sharing one `run_at`, each with its reason; the 21 drift gauges in `/metrics` matched the rows. Normalisation cross-checked: pm25's 30-day mean of 123.9 against the baseline's raw mean 110.2 and std 85.25 gives z 0.16, as reported. Verdicts: every z is small (z_30d 0.06-0.57, z_7d 0.06-0.64), so the 7-day check did not fire on normal data; PSI was counted for all 7 (864-865 of 810 needed) and breached for pm25 (0.266), o3 (0.390), aqi (0.321) and co (2.237); pm10 0.163, no2 0.124 and so2 0.027 did not. CO is the expected F1 finding (observed CO averages 2.05 against training's 5.14). The others look seasonal: the window covers one season (late monsoon to winter) against a training histogram of all seasons, and the artifact's own note puts multi-season test-split PSI at 0.11-0.15 against about 4 for one 30-day window. Left as built and put to the user before the gate, rather than retuned. KS p-values were 5.5e-06 to 1.5e-61, the CO one stored as 0. `validate` green (752 passed, 1 skipped), image 336.6 MB.

**Phase 6 gate:** acceptance tests, suite and `validate` green, plus a real local drift run. Then PROGRESS, push, PR.

**Gate passed (2026-12-24, this commit).** After 6.5 the user moved PSI to a 365-day window (refinement 8); `PSI_WINDOW_DAYS = 365`, `psi_min_observations` 3285, spec §6, the schema descriptions and three test expectations (`test_psi_min_observations_is_ninety_percent_of_a_year`, and the 370-day and "600 of 3285" expectations in `test_api_internal_drift.py`) changed with it. All 4 acceptance tests, 752 tests (1 skipped by design) and `validate` green, image 336.6 MB. Real run (uvicorn on the real model, fresh throwaway `postgres:16-alpine` and `redis:7-alpine`, shell-generated token): ingest 2025-12-19 to 2026-12-18 from the live archive in four calls (385-434 s each, 3491 rows of 3650 station-days, 159 without a file); `POST /internal/drift` 200, `window_end` 2026-12-18; 7 rows in psql sharing one `run_at`, each with its reason; 21 drift gauges in `/metrics`, `aerocast_drift_breached` 1 only for co. PSI over the year, counted for all 7 (3458-3466 of 3285 needed): pm25 0.110, pm10 0.091, no2 0.049, so2 0.021, o3 0.051, aqi 0.166, in line with the artifact's multi-season 0.11-0.15, and co 2.353, the expected F1 breach (training CO is unreliable, §15). The z-scores were unchanged from 6.5 (30-day 0.06-0.57, 7-day 0.06-0.64). All containers and the server stopped.

---

## Phase 7 — Deploy (branch `feat/phase-7-deploy`)

**Carried from Phase 6 (2026-12-24):** (1) PSI counts only with a year of observations (refinement 8), so a new deployment backfills 365 days with four `POST /internal/ingest` calls of at most 92 days (about 7 minutes each against the live archive) before drift's PSI can breach; (2) under v1, CO breaches on PSI every night (2.35 on the gate's real year, F1), so the spec §6 alert ("any feature breaches on two consecutive runs") would fire permanently for CO; how the alert treats CO is for the user to decide when Phase 7 is planned (decided: excluded under v1, refinement 1 below).

**Spec gate:** the live URL responds, the dashboard is populated, the cron runs.

**Refined 2026-12-24, before starting (against `135b9e0`; PR #5 merged as `9c71438`), with two user decisions:**
1. **User:** under v1 the drift alert rule filters `feature!="co"`; CO's drift is still stored, gauged and on the dashboard, and the exclusion is a known limitation lifted at v2. No code change.
2. **User (Q1):** metrics reach Grafana Cloud through Fly's managed Prometheus: fly.toml's `[metrics]` block makes Fly scrape `/metrics`, and Grafana Cloud reads Fly's Prometheus API as a data source with a read-only Fly token. No sidecar, no public scrape job.
3. `DATABASE_URL` accepts the bare `postgresql://` / `postgres://` that managed providers hand out and rewrites it to `postgresql+psycopg://` (SQLAlchemy would otherwise pick the absent psycopg2).
4. Drift gauges are reseeded at startup from the latest stored drift run, as the freshness gauges are (5.3), so a deploy does not blank them and the two-run alert sees continuity.
5. The daily job runs drift even when the forecast is refused (D14), fails the job if any call failed, and keeps one open `daily-failure` issue per outage. A `backfill.yml` with `scripts/backfill.py` ingests long ranges in 14-day chunks (a silent 7-minute request is risky behind Fly's proxy) and is how a new deployment gets the year PSI needs.
6. The 6 acceptance tests were written first and confirmed failing; each joins `tests/unit/test_phase7_acceptance.py` in the subphase that makes it pass, so every commit keeps CI and `validate` green.

**Phase acceptance tests** (`tests/unit/test_phase7_acceptance.py`):
- `test_phase7_smoke_check_passes_when_live_version_matches_manifest` (respx)
- `test_phase7_smoke_check_fails_on_version_mismatch`
- `test_phase7_daily_workflow_calls_ingest_forecast_drift_in_order`
- `test_phase7_fly_config_runs_migrations_and_checks_health`
- `test_phase7_drift_alert_excludes_co_under_v1`
- `test_phase7_backfill_covers_a_year_in_short_chunks`

### Phase 7.1: Production settings and `fly.toml`
Goal: The image runs on Fly as one always-on 256 MB shared-cpu machine in `bom`, migrating with `alembic upgrade head` as its release command, checked on `/health`, scraped on `/metrics`, and accepting a provider's bare Postgres URL.
Files: `src/aerocast/config.py`, `fly.toml`, `tests/unit/test_config.py`, `tests/unit/test_fly_config.py`
Tests (written first): `test_settings_rewrites_plain_postgresql_url_to_psycopg`, `test_settings_keeps_query_string_when_rewriting`, `test_fly_release_command_is_alembic_upgrade_head`, `test_fly_internal_port_matches_dockerfile`, `test_fly_health_check_path_is_health`, `test_fly_env_contains_no_secret_names`, `test_fly_min_machines_running_is_one`, `test_fly_metrics_block_scrapes_metrics_path`
Verification: the built image, given a bare `postgresql://` URL, runs the release command and serves `/ready` 200 against throwaway Postgres and Redis; `flyctl config validate` once you are logged in (7.7).

**Done (2026-12-24, 073fa24):** `Settings.database_url` rewrites a bare `postgresql://` or `postgres://` URL to `postgresql+psycopg://`, query string kept, an explicit driver left alone. `fly.toml`: app `aerocast` (provisional until 7.7), region `bom`, release command `alembic upgrade head`, non-secret env (`ENVIRONMENT=production`, `LOG_LEVEL=INFO`, `MODEL_RELEASE_TAG=model-v1.0.0`, `CLIENT_IP_HEADER=Fly-Client-IP`), `[http_service]` on 8000 with `force_https`, `auto_stop_machines = "off"`, `min_machines_running = 1` and a `GET /health` check, `[metrics]` on 8000 `/metrics`, one shared-cpu-1x 256 MB VM. The first acceptance test, `test_phase7_fly_config_runs_migrations_and_checks_health`, joins `tests/unit/test_phase7_acceptance.py`. Beyond the planned tests: `test_settings_leaves_an_explicit_driver_alone`, `test_fly_trusts_the_fly_client_ip_header`, `test_fly_model_release_matches_manifest`. 13 new tests. Real check: the built image on a private Docker network with throwaway `postgres:16-alpine` and `redis:7-alpine`, given `DATABASE_URL=postgresql://…?sslmode=disable`: `alembic upgrade head` (the release command) exited 0 and left `alembic_version` at `5d9e3b7a1c42` with 6 tables; the app served `/ready` `{"model":true,"database":true,"cache":true}` and `/model-info` version 1.0.0, at 97.9 MiB resident; the database password did not appear in its logs. `validate` green (765 passed, 1 skipped), image 336.6 MB. `flyctl config validate` waits for your Fly login (7.7).

### Phase 7.2: Drift gauges survive a restart
Goal: Startup reseeds the drift gauges from the latest stored drift run, beside the freshness reseed, and survives a database that is down.
Files: `src/aerocast/data/freshness.py` (or a sibling), `src/aerocast/main.py`, tests
Tests (written first): `test_seed_drift_gauges_restores_latest_run`, `test_seed_drift_gauges_without_runs_sets_nothing`, `test_startup_survives_database_down_for_drift_seed`
Verification: on the local stack, run drift, restart uvicorn; the drift gauges in `/metrics` match psql.

**Done (2026-12-24, 71ab004):** `data/freshness.py` gains `seed_drift_gauges`, which publishes the latest stored drift run through `record_drift` (PSI, 30-day z, verdict; a null statistic as NaN), leaves the gauges alone when no run is stored, and logs `drift_seed_failed` and returns `False` when the database cannot be read. The lifespan calls it after the freshness seed. Deviation: the real check found that `alembic -x url=postgresql://…` (and a configured `sqlalchemy.url`) bypass `Settings`, so a bare provider URL failed there on the absent psycopg2; production was not affected (Fly's release command reads `DATABASE_URL`, checked in 7.1). The rewrite is now the public `config.psycopg_url`, used by the settings validator and by `alembic/env.py` on every path; `test_psycopg_url_rewrites_only_bare_postgres_schemes` and `test_upgrade_head_accepts_a_bare_postgresql_url` cover it. 8 new tests. Real check (uvicorn on the real model, throwaway `postgres:16-alpine` and `redis:7-alpine`, everything given a bare `postgresql://` URL): `alembic -x url=postgresql://…` exited 0 at `5d9e3b7a1c42`; ingest 2026-11-19 to 12-18 200, drift 200, 21 drift gauges; after killing and restarting uvicorn the 21 gauges came back and equalled the `drift_runs` row values in psql exactly (they differ from the pre-restart in-process values only by REAL's float32 rounding, e.g. pm25 PSI 0.9163482567 then 0.9163483). With 30 days stored, PSI was not counted and no feature breached. `validate` green (773 passed, 1 skipped), image 336.6 MB.

### Phase 7.3: Smoke check (tier 4)
Goal: `scripts/smoke_check.py --url URL [--manifest PATH] [--timeout 300]` polls `/ready` until 200 within the bound, requires `/model-info` `version` to equal the manifest's `model_version`, and exits non-zero with one reason otherwise.
Files: `scripts/smoke_check.py`, `tests/unit/test_smoke_check.py`
Tests (written first): `test_smoke_ready_retries_until_200`, `test_smoke_ready_timeout_exits_nonzero`, `test_smoke_version_mismatch_exits_nonzero`, `test_smoke_success_exits_zero`
Verification: against the local stack it exits 0; with a wrong manifest it exits 1.

**Done (2026-12-24, d7c06db):** `scripts/smoke_check.py` (`main(argv) -> int`): `wait_until_ready` polls `/ready` (a connection error or any non-200 is "not yet"; at least one attempt even with a zero timeout) until 200 or the bound, then `served_version` reads `/model-info` `version` and compares it with the manifest's `model_version`, read through `fetch_model.load_manifest`. Exit 0 when ready and serving the pinned model; 1 when not ready in time, `/model-info` fails, or the versions differ, with one `SMOKE CHECK FAILED:` line on stderr; 2 when the manifest cannot be read. A trailing slash on `--url` is dropped. The two smoke acceptance tests join `tests/unit/test_phase7_acceptance.py`. Beyond the planned tests: `test_smoke_model_info_error_exits_nonzero`, `test_smoke_unreadable_manifest_exits_two`, `test_smoke_strips_trailing_slash_from_url`. 9 new tests. Real check (uvicorn on the real model, throwaway `postgres:16-alpine` and `redis:7-alpine`): against the stack it printed "smoke check passed: http://127.0.0.1:8774 is ready and serves model 1.0.0" and exited 0; with a manifest pinning 9.9.9 it exited 1 with "serves model 1.0.0, but wrong_manifest.json pins 9.9.9"; against a closed port it exited 1 after its 3 s bound with the connection error named.

### Phase 7.4: `deploy.yml`
Goal: When `ci` succeeds on `main`, `flyctl deploy --remote-only` runs, then the smoke check against `secrets.AEROCAST_URL`; the workflow fails if the smoke check does. Rollback (`flyctl releases rollback`) is in the runbook.
Files: `.github/workflows/deploy.yml`, `tests/unit/test_workflows.py`
Tests (written first): `test_deploy_triggers_only_on_ci_success_on_main`, `test_deploy_runs_smoke_check_after_flyctl_deploy`, `test_deploy_uses_secrets_not_literals`

**Done (2026-12-24, a8bb3f9):** `.github/workflows/deploy.yml`: triggered only by `workflow_run` of `ci` (completed, branch `main`), and the job runs only when that run succeeded for a push, never for a pull request's run; concurrency group `deploy` that never cancels a running deploy; `contents: read`. Steps: checkout of `workflow_run.head_sha` (the commit CI tested), `superfly/flyctl-actions/setup-flyctl` pinned to tag 1.5's commit `fc53c09`, `flyctl deploy --remote-only` with `FLY_API_TOKEN` from secrets, then Python 3.12, `pip install httpx pydantic -c requirements.txt` (the smoke check's two dependencies, pinned by the lock file, without onnxruntime), and `scripts/smoke_check.py --url "$AEROCAST_URL"` from secrets. New `tests/unit/test_workflows.py`; beyond the planned tests: `test_deploy_checks_out_the_commit_ci_tested`, `test_deploy_never_cancels_a_running_deploy`, `test_third_party_actions_are_pinned_to_a_commit`. 6 new tests. Real check: `rhysd/actionlint` over `.github/workflows/` exited 0 with no findings; the smoke step's install, rehearsed in a clean Python 3.12 venv, resolved httpx 0.28.1 and pydantic 2.13.5 and ran the script (exit 1 against a closed port, as it should). The deploy itself runs once PR #6 merges and the secrets exist (7.7).

### Phase 7.5: `daily.yml` and `backfill.yml`
**Amended (audit 2026-12-19, F11):** a failure opens a GitHub issue (refined: one open issue per outage).
Goal: A cron at `0 21 * * *` (02:30 IST) plus `workflow_dispatch` calls ingest (no body, so the 7-day lookback catches late files), forecast, then drift (even after a refused forecast), with `curl --fail-with-body`; the job fails if any call failed. `backfill.yml` runs `scripts/backfill.py` over a range in chunks of at most 14 days, then forecast (a refusal is reported, not fatal), then drift, retrying a failed chunk once.
Files: `.github/workflows/daily.yml`, `.github/workflows/backfill.yml`, `scripts/backfill.py`, `tests/unit/test_workflows.py`, `tests/unit/test_backfill.py`
Tests (written first): `test_daily_cron_is_0230_ist`, `test_daily_steps_ingest_forecast_drift_in_order`, `test_daily_drift_runs_after_a_refused_forecast`, `test_daily_uses_bearer_secret`, `test_daily_failure_reuses_one_open_issue`, `test_chunks_cover_range_exactly_once`, `test_chunk_never_exceeds_ingest_max_days`, `test_backfill_calls_ingest_then_forecast_then_drift`, `test_backfill_reports_refused_forecast_and_still_runs_drift`, `test_backfill_retries_a_failed_chunk_once`
Verification: `scripts/backfill.py` against the local stack for 60 days in 14-day chunks; every chunk 200, then drift 200.

**Done (2026-12-24, 790b088):** `.github/workflows/daily.yml`: cron `0 21 * * *` plus `workflow_dispatch`, concurrency `daily` (never cancelled), `issues: write`; `AEROCAST_URL` and `INTERNAL_TOKEN` from secrets in the job env; ingest (no body), forecast (`continue-on-error`) and drift (`continue-on-error`, no `if`, so it runs whenever ingest succeeded), each `curl --fail-with-body` with a bound; a step that fails the job when forecast or drift failed; and under `failure()` one step that ensures the `daily-failure` label, comments on the open `daily-failure` issue if there is one and otherwise opens it. `.github/workflows/backfill.yml` (`workflow_dispatch`, inputs `days` 365, `end` blank, `chunk_days` 14, passed through env, never inline into the script) installs only httpx (pinned by `requirements.txt`) and runs `scripts/backfill.py`. `scripts/backfill.py`: `chunks` (consecutive inclusive spans, 1 to 92 days), `default_end` (`INGEST_LAG_DAYS` before today, IST), `run_backfill` (each chunk retried once, `BackfillError` after a second failure with nothing after it attempted; then forecast, a 422 refusal reported not fatal; then drift) and `main` (token only from `INTERNAL_TOKEN`; exit 0, 1, or 2 for bad arguments or no token). The daily and backfill acceptance tests join `tests/unit/test_phase7_acceptance.py` (5 of 6 now). Beyond the planned tests: `test_backfill_workflow_runs_the_script_from_dispatch_inputs`, `test_chunks_single_day`, `test_backfill_stops_when_a_chunk_fails_twice`, `test_backfill_drift_failure_is_not_ok`, `test_main_requires_the_token_from_the_environment`, `test_main_sends_the_bearer_token_and_exits_zero`, `test_default_end_is_the_lag_before_today_ist`. 19 new tests. `validate` green (807 passed, 1 skipped), image 336.6 MB. Real check (uvicorn on the real model, throwaway `postgres:16-alpine` and `redis:7-alpine`): `backfill.py --days 60 --end 2026-12-18 --chunk-days 14` ran 5 chunks (110-140 rows each, 566 in all, 34 station-days without a file), forecast 201, drift 200, exit 0, in 3 min 58 s; then `daily.yml`'s own three `run` lines, extracted from the YAML and run with bash against the same stack: ingest exit 0 over 2026-12-14..12-20 (no body, so today minus 4), forecast curl exit 22 on 422 `insufficient_data` naming "station 3 dwarka_sector8 (Indirapuram, Ghaziabad - UPPCB, location 6924): 5 imputed days", drift exit 0 (200). The issue step was not rehearsed, as it would open a real issue on the repo; it runs at 7.7. `rhysd/actionlint` exited 0 on all four workflows.

### Phase 7.6: Grafana dashboard, alerts, runbook
**Amended (audit 2026-12-19, F11):** dead-man alerts when `time() - aerocast_ingestion_last_success_timestamp > 36h`, and the same for forecast. `docs/runbook.md` covers the Neon restore window, re-ingest from the archive as recovery, and rollback.
Goal: `docs/observability.md` (Fly Prometheus as a Grafana Cloud data source, importing the board and rules, what each means), `docs/grafana/aerocast-dashboard.json` (spec §7 panels plus guard refusals, unresolved units, lead days, and drift PSI, z and breached per feature), `docs/grafana/alert-rules.yaml` (drift `min_over_time(aerocast_drift_breached{feature!="co"}[25h]) == 1`, the two dead-man rules, guard refusals), `docs/runbook.md` (deploy, rollback, secrets and the URL scheme, the first-deploy 365-day backfill, Neon restore, re-ingest, the daily-failure issue and D14). Spec §7, §10 and §15 updated.
Tests (written first): `test_dashboard_references_only_defined_metric_names`, `test_alert_rules_reference_only_defined_metric_names`, `test_drift_alert_excludes_co_under_v1`

**Done (2026-12-24, this commit):** `docs/grafana/aerocast-dashboard.json`, 13 panels on one importable `DS_PROMETHEUS` input:
- request rate by route;
- error rate (`or vector(0)`, so 0 rather than "No data");
- p50/p95/p99 latency on public routes only (`path!~"/internal/.*"`; the minutes-long nightly calls put p99 at the 10 s top bucket in the first run);
- inference latency and cache hit ratio;
- hours since the last ingest and forecast, and forecast lead days;
- the served model;
- refusals by reason and unresolved units;
- drift PSI, z and breached.

`docs/grafana/alert-rules.yaml` (Prometheus rule format, 5 rules):
- drift `min_over_time(aerocast_drift_breached{feature!="co"}[25h]) == 1`, whose annotation says why CO is left out;
- ingest and forecast dead-man rules at `> 36 * 3600`;
- input-guard refusals in a day;
- `absent(aerocast_model_info)` for 15 min.

`docs/grafana/alert-rules.test.yaml` is a `promtool test rules` suite.

`docs/observability.md` covers the flow; the Fly data source (`https://api.fly.io/prometheus/<org>/`, header `Authorization: FlyV1 <fly tokens create readonly>`, from Fly's docs, which also give a 15 s scrape and about 15 days' retention); importing the board and rules; and a table each for panels and alerts. `docs/runbook.md` covers secrets, deploy, rollback (including migrations), the first-deploy 365-day backfill, the nightly job and `daily-failure` issue, D14 refusals, stale ingest, drift alerts, OOM, Neon cold start, and recovery by re-ingest plus Neon point-in-time restore. Spec §7 (metrics path, dashboard, alerts), §10 (deploy, daily and backfill as built) and §15 are updated. In §15 the CO-alert note sits inside the existing "CO input" bullet, because `test_known_limitations_mirror_spec_section_15_in_order` ties §15's bullets to the six limitations `/model-info` serves.

Tests: `tests/unit/test_observability_config.py` checks every metric and label in the board and rules against `metrics.LABELS` (plus Fly's labels and `le`). Beyond the planned tests: `test_dashboard_shows_every_metric`, `test_dashboard_uses_an_importable_datasource_input`, `test_dead_man_alerts_fire_after_36_hours`, `test_every_alert_has_a_summary_and_severity`. The CO acceptance test completes `test_phase7_acceptance.py` (6 of 6). 8 new tests.

Real check: the built image plus `postgres:16-alpine`, `redis:7-alpine`, `prom/prometheus` (scraping every 5 s with the rules loaded) and `grafana/grafana` on one Docker network, with a 30-day backfill and repeated reads.
- Every dashboard query returned series in Prometheus: 9 routes, 7 drift features, cache hit ratio 1 after 40 reads, error rate 0, public p99 9.8 ms.
- All 5 rules were healthy and inactive.
- The board imported through Grafana's API (`/d/aerocast/aerocast`), and all 13 panels returned frames through Grafana's `/api/ds/query` with no errors.
- `promtool check rules` found 5 rules. `promtool test rules` passed: CO breaching throughout does not fire, pm25 breached on two runs fires with the exact annotations, a single no2 breach does not, and the ingest dead-man rule is quiet at 35 h and fires at 37 h.

Not covered: a counter born at a non-zero value reads NaN under `rate` until its next increment, as Prometheus always does. This was seen once on the cache ratio right after startup.

### Phase 7.7: Go live ⛔ user actions
**You'll need to:** create Fly, Neon (Postgres 16, region nearest `bom`), Upstash Redis and Grafana Cloud accounts; `fly auth login`, `fly apps create <name>`; `fly secrets set DATABASE_URL REDIS_URL INTERNAL_TOKEN` (Upstash's URL is `rediss://`); add GitHub secrets `FLY_API_TOKEN` (`fly tokens create deploy`), `INTERNAL_TOKEN`, `AEROCAST_URL`; turn on branch protection on `main` requiring CI; in Grafana, add the data source and import the dashboard and rules.
**Then I:** `flyctl config validate`; first deploy (via `deploy.yml`, or `flyctl deploy`); smoke check against the live URL; `backfill.yml` for 365 days ending `INGEST_LAG_DAYS` before today; `gh workflow run daily.yml`.

**Phase 7 gate:** the 6 acceptance tests, suite and `validate` green; live `/ready` 200 and `smoke_check.py` exits 0; backfill of 365 days completes and drift returns 200 with 7 rows and PSI counted; forecast 201, or while slot 3 is dark the D14 422 naming it, stored as a failed run (reported as measured); `daily.yml` dispatch runs all three calls (green if the forecast succeeds, red with one `daily-failure` issue if D14 refuses); the next scheduled cron runs; the dashboard shows live data (your screenshot, or the Fly Prometheus API with a read-only token). Then PROGRESS, push, PR.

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
**Amended (audit 2026-12-19, D13):** `scripts/evaluate_live.py` computes MAE by lead day of stored forecasts against observed non-imputed AQI, next to a persistence baseline (the window's last-day AQI), per station. It runs after ≥14 days live, and the README reports only those numbers.
Goal: The README covers what the service is, an architecture diagram, local setup in 3 commands, the live URL, and the performance tables, filled only from 8.2 and 8.3 results and the Phase 0 numbers (see Q2), with the machine spec stated. Any figure without a measurement stays empty with a note.

### Phase 8.5: The five ADRs
**Amended (audit 2026-12-19):** plus `0006-artifact-driven-deviations` covering D2, D8, D10, D11, F2 and F5.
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
| Unit labels in the archive change over time and are sometimes wrong (F1) | R2 documents the history, R3 resolves units by evidence and rejects what fits no rule, R6's guard refuses implausible windows. The drift z-score alone would not catch it (F7) |
| Serving preprocessing differs from training's | D10: `serving-fidelity.md` copies training rule by rule, each citing its source line |
| v1's CO input is close to meaningless (F2) and its metrics leak future data (F5) | Disclosed in spec §15, the README and `/model-info`. Fixed only by the v2 retrain (D9 Track B) |
| Accuracy is unproven (F8) | D13: live MAE next to a persistence baseline, non-imputed days only |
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
