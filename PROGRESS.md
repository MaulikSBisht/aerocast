# aerocast — PROGRESS

Read this first in every new session, then CLAUDE.md, then the spec
(docs/specs/2026-09-13-aerocast-design.md). Update this file at the end of every session.

## What aerocast is (one line)
Takes the published Delhi AQI model (ST-GAT-Transformer-BiLSTM) and serves it as a live,
monitored forecasting API: FastAPI + ONNX Runtime, Postgres (Neon), Redis (Upstash),
Prometheus/Grafana, deployed on Fly.io, refreshed daily by a GitHub Actions cron.

## Status (as of 15 Dec 2026)

| Phase | What | Status |
|---|---|---|
| 0 | Upstream: vectorize model, export ONNX, publish release `model-v1.0.0` | DONE (release exists, checksums pinned in models/manifest.json) |
| 1 | Skeleton: config, logging, error envelope, /health, Docker, CI, make.ps1 | DONE, pushed (21 Sep) |
| 2 | Persistence: SQLAlchemy models, Alembic, repositories, testcontainers tests | DONE; PR #1 merged 20 Dec (`fc87b69`) |
| 3 | Inference: fetch_model.py, registry, features, inference, aqi bands, /predict /model-info /ready, dummy ONNX + parity tests | DONE; PR #2 merged 20 Dec (`175797d`) |
| 4 | Data flow: OpenAQ client, /internal/ingest, /internal/forecast, /forecast, /forecast/history | DONE; PR #3 merged 23 Dec (`5ce9d10`) |
| 5 | Redis cache keyed by run_id + all Prometheus metrics | DONE; PR #4 merged 24 Dec (`964a508`) |
| 6 | Drift: PSI + KS, /internal/drift | DONE (24 Dec); PR #5 merged (`9c71438`) |
| 7 | Deploy: fly.toml, deploy.yml with smoke check, daily.yml cron, Grafana | IN PROGRESS (7.1-7.6 done) |
| 8 | Measure: Locust runs, real README numbers, 5 ADRs, PROJECT_GUIDE.md | NOT STARTED |

Verified 15 Dec 2026:
- origin/main = f696271 (skeleton only). Local main = ce7413a (ahead 2: Phase 2 + merge).
- Branch feat/phase-3-inference = 058b389 (Phase 3), one commit ahead of local main.
- `.\make.ps1 validate` on feat/phase-3-inference: GREEN. ruff + format OK, mypy strict OK
  (24 files), 334 passed, coverage core 99% / data 100% / monitor 100%, image 335.6 MB.
- `.\make.ps1 parity-real`: 7/7 tier 3 tests pass against the real model-v1.0.0 artifact.
- CI green on both PRs (15 Dec): lint+types+tests, docker build, real-artifact parity.
- Spec deviation (decided in Phase 3, see 058b389 message): the real scaler.json is
  min-max (feat_min/feat_max/aqi_min/aqi_max), not mean/std as spec section 2 says.
  Code follows the artifact.
- Gotcha: do not pipe `.\make.ps1` through `*>&1` in PowerShell 5.1. With
  ErrorActionPreference=Stop, docker's stderr progress becomes a terminating error.

## Next steps
1. User merges PR #1, then PR #2 (it retargets to main automatically).
2. DONE: docs/PLAN.md, the master plan for Phases 4-8, approved 15 Dec 2026. It records
   decisions D1-D5 (station discovery + user review, CPCB AQI calc, artifact drift rule,
   1-sample KS vs histogram CDF, min-max scaler).
3. Start Phase 4 (data flow) in a fresh session: refine Phase 4 in plan mode against the code,
   then 4.0 onward. Branch feat/phase-4-data-flow already exists (off feat/phase-3-inference).

## Rules (short version, full list in CLAUDE.md)
- One phase per session. Plan mode first, then tests first, then code.
- A phase is done only when `make validate` is green and it is committed AND pushed.
- No invented numbers in the README. No TODOs or stubs.
- `/clear` between phases.

## Definition of done for the whole project
- Live URL on Fly.io serving /forecast for all 10 stations
- Daily cron running ingest → forecast → drift without manual help
- README with measured latency/throughput from Locust
- Link added to resume and LinkedIn (change "building" to "deployed")

## Session log
- 15 Dec 2026: status reconstructed from the GitHub repo. Next: step zero above.
- 15 Dec 2026: step zero done. Phases 2 and 3 are complete locally; validate and parity-real are green. Not pushed yet. Next: push, then the master plan.
- 15 Dec 2026: pushed both branches, opened PR #1 (Phase 2) and PR #2 (Phase 3, stacked). CI green on both.
- 15 Dec 2026: master plan approved and committed as docs/PLAN.md on feat/phase-4-data-flow. Next: Phase 4 refinement in plan mode.
- 15 Dec 2026: Phase 4 refined and approved (d3d76e8). 4.0 done: repositories split into a package, 5 architecture tests, 339 tests pass, `make.ps1 validate` green, image 336.6 MB, image imports all 22 repository names. Next: 4.1 (needs OPENAQ_API_KEY for the real verification call), acceptance tests after 4.1.
- 17 Dec 2026: no OpenAQ API key available, so the source changed to the public S3 archive (s3://openaq-data-archive, no auth, ~72 h lag). Spec, CLAUDE.md, PLAN.md and README amended (D6 forecast anchored on data, D7 researched station IDs, 235 = Anand Vihar confirmed). Next: 4.1 archive client.
- 17 Dec 2026: 4.1 done: S3 archive client + unit conversions, API key removed. 392 tests pass, `make.ps1 validate` green, image 336.6 MB. Real check: location 235, 2026-12-13 parsed (6 pollutants, 88 rows each, 00:45-22:30 IST); 8118 2026-12-11 returns None. Not pushed. Next: 4.2, research candidate station IDs.
- 17 Dec 2026: probing the archive showed 7 of the 10 training location IDs belong to the neighbouring station. User decided D8 train-faithful (feed each slot the training ID). PLAN.md now has a Current state block, Done records for 4.0 and 4.1, and 4.2 split into 4.2a and 4.2b.
- 17 Dec 2026: 4.2a done: archive day listing and station discovery script. 421 tests pass, `make.ps1 validate` green, image 336.6 MB. Real run confirms the 7 shifted training IDs. Next: 4.2b seed migration.
- 17 Dec 2026: 4.2b done: stations seeded with the training location IDs (D8), `archive_name` added, mismatch disclosed in README. 426 tests pass, `make.ps1 validate` green, image 336.6 MB. Not pushed. Next: 4.3.
- 19 Dec 2026: audit of archive units, training preprocessing and v1 artifacts found 11 problems (PLAN.md "Audit 2026-12-19"). User chose two tracks (D9): serve v1 faithfully with guards and disclosures, and specify a v2 retrain. Remediation steps R0-R7 and U come before 4.3. R0 done: audit recorded, spec §15 and README limitations added, branch pushed.
- 19 Dec 2026: R2 done: archive unit history. The `ppb` label on CO/NO2/SO2 since 2025-02 is wrong (CO is mg/m³, NO2/SO2 are µg/m³), proven by the 2026-12-08 switch back. The archive has no files 2022-11 to 2025-01. Next: R3.
- 19 Dec 2026: R3 done: unit resolution by evidence (`resolve`), naive ppb conversion removed. Real CO means 0.8-1.4 mg/m³ across all label eras. 444 tests. Next: R4.
- 19 Dec 2026: R1 done: raw training audit. D8 IDs confirmed; training has no data 2022/23-2025-02-17, so validation has no observed day; CO dropped for 9 of 10 slots. R4's CO rule waits for the user's choice.
- 19 Dec 2026: R4 done: `docs/specs/serving-fidelity.md`. CO: training's fill for nine slots, observed at Wazirpur (user's choice). R5 redefined: training's own 2024 fill rows replace the archive rebuild; waits for the user's extract.
- 20 Dec 2026: R5 done: training fill table from the user's extract, matching all 2,100 real parity-fixture inputs. 456 tests. Next: U, then 4.3.
- 20 Dec 2026: PRs #1 and #2 merged into main; #3 retargeted. U done: v2 retrain requirements (anand_vihar ID and lodhi_road SO2 left to the user). Next: 4.3.
- 20 Dec 2026: 4.3 done: training AQI, reproducing training's AQI on all 3,660 table days. 482 tests. Next: 4.4.
- 20 Dec 2026: gap fill moves to window build (user decision). 4.4a done: daily means and training's gap fill, fuzz-matched to pandas. 504 tests. Next: 4.4b.
- 20 Dec 2026: 4.4b done: migration 0003 drops observations.imputed; observations hold observed values only. 500 tests. Next: 4.4c.
- 21 Dec 2026: archive-built daily means match training's 2025-02 values within 0.1% (p90) after keeping zero CO readings, as training did; residual on bawana-slot NO2 recorded. 502 tests. Next: 4.4c.
- 22 Dec 2026: 4.4c done: ingest service (archive files → observed daily rows, idempotent upsert). Real 3-day ingest: 27 rows, location 6924 dark since 15 Dec. 519 tests. Next: 4.5.
- 22 Dec 2026: 4.5 done: POST /internal/ingest with bearer auth, lag/max-range settings. Real 40-day backfill through the route: 396 rows, psql counts match. make run fixed (--app-dir src). 548 tests. Next: 4.6, after the dark-station question.
- 23 Dec 2026: 4.6 done: forecast job (training gap fill, R6 guard, D14 dark-station refusal), migration 0004, POST /internal/forecast. Real model: 201 with 70 rows on the 12-18 window; 422 naming slot 3 once it passed 3 dark days. 593 tests. Next: 4.7.
- 23 Dec 2026: 4.7 done: GET /forecast and /forecast/history with R7 transparency, /model-info known_limitations, Phase 4 acceptance tests. Phase 4 gate passed on real data (70 points served). 625 tests. Next: merge PR #3, then Phase 5.
- 23 Dec 2026: PR #3 merged (Phase 4). Phase 5 planned and refined. 5.1 done: monitor/metrics.py with all 13 series, GET /metrics, model_info set at startup. 645 tests. Next: 5.2.
- 23 Dec 2026: 5.2 done: HTTP request count and latency per route template in the middleware. Fixed a Phase 3 bug the tests exposed: /predict with too few features answered 500, now 422 (11ee62e). 655 tests. Next: 5.3.
- 23 Dec 2026: 5.3 done: inference histogram, ingest/forecast freshness gauges set after commit, guard-failure and unresolved-unit counters, gauges reseeded from Postgres at startup (verified across a real restart). 665 tests. Next: 5.4.
- 23 Dec 2026: Phase 5 paused by the user after 5.3. Remaining: 5.4 (Redis forecast cache), 5.5 (/predict rate limit), Phase 5 gate. PR #4 open with 5.1-5.3.
- 23 Dec 2026: resumed. 5.4 done: Redis read-through cache on GET /forecast keyed by run_id (6 h TTL), falls back to Postgres when Redis is down. Real stack: 5 reads gave hit 4, miss 1 in /metrics; a new run invalidated the cache; Redis stopped still served 200. 680 tests. Next: 5.5.
- 23 Dec 2026: 5.5 done: per-IP fixed-window rate limit on /predict (429 rate_limited with Retry-After, fails open without Redis), CLIENT_IP_HEADER trusted only when set. Real: 5 allowed then 429. 689 tests. Next: Phase 5 gate.
- 23 Dec 2026: Phase 5 gate passed on a real stack: cache hit 4 / miss 1 after 5 reads, new run invalidates, gauges match psql and survive a restart, /predict 429 past the limit. 689 tests. Next: merge PR #4, then Phase 6 (drift).
- 24 Dec 2026: PR #4 merged (Phase 5). Phase 6 planned with two user decisions (migration 0005 stores z-scores and reasons; CO drift on observed CO at all stations). 6.1 done: PSI, 9 tests; the real baseline scores 0.0 against itself. 698 tests. Next: 6.2.
- 24 Dec 2026: 6.2 done: one-sample KS against the histogram CDF and the Kolmogorov p-value (numpy, no scipy). Samples from the real baseline give null-like p-values. 708 tests. Next: 6.3.
- 24 Dec 2026: 6.3 done: drift baseline loaded from the artifact (thresholds included), D3 decision with the F7 7-day z and a reason per verdict. Split scaler.py and drift_decision.py out to keep files small. Fixed the dummy fixture manifest hashing CRLF bytes. parity-real green. 730 tests. Next: 6.4.
- 24 Dec 2026: 6.4 done: migration 0005 adds z-scores, counts and reason to drift_runs, statistics nullable; downgrade refuses rows with null statistics. v2's migration is now 0006. 737 tests. Next: 6.5.
- 24 Dec 2026: Phase 6 paused by the user after 6.4. Remaining: 6.5 (drift job, POST /internal/drift, gauges), Phase 6 gate. PR #5 open with 6.1-6.4.
- 24 Dec 2026: resumed; 6.5 done: drift job, POST /internal/drift, drift gauges; 4 acceptance tests green. Real run on 92 days: all z under 0.65, PSI breaches pm25/o3/aqi (0.27-0.39, likely seasonal) and co (2.24, F1). Gate waits on the user's call on PSI. 752 tests.
- 24 Dec 2026: user moved drift PSI to a 365-day window. Phase 6 gate passed: a year of live archive data (3491 rows), POST /internal/drift 200, 7 rows, 21 gauges; PSI 0.02-0.17 for six features, co 2.35 breaches (F1, expected); all z under 0.65. 752 tests, validate green. Next: merge PR #5, plan Phase 7.
- 24 Dec 2026: PR #5 merged (9c71438). Phase 7 planned: CO left out of the drift alert under v1, metrics via Fly managed Prometheus (user decisions). 7.1 done: bare postgresql:// URLs accepted, fly.toml; the image ran its release command and served /ready on throwaway Postgres/Redis at 98 MiB. 765 tests. Next: 7.2.
- 24 Dec 2026: 7.2 done: drift gauges reseeded at startup from the latest stored run (equal to psql after a restart); alembic -x url now also accepts a bare postgresql:// URL. 773 tests. Next: 7.3.
- 24 Dec 2026: 7.3 done: scripts/smoke_check.py (tier 4); exits 0 on the local stack, 1 on a wrong manifest or a dead URL. 782 tests. Next: 7.4.
- 24 Dec 2026: 7.4 done: deploy.yml (CI success on main -> flyctl deploy -> smoke check); actionlint clean. 788 tests. Next: 7.5.
- 24 Dec 2026: 7.5 done: daily.yml (drift runs after a refused forecast, one open daily-failure issue), backfill.yml and scripts/backfill.py (14-day chunks, one retry). Local: 60-day backfill exit 0; daily's curl lines gave ingest 200, forecast 422 (D14, slot 3), drift 200. 807 tests. Next: 7.6.
- 24 Dec 2026: 7.6 done: Grafana dashboard (13 panels, all returned data in a local Grafana), 5 alert rules (promtool check + test pass; CO excluded from drift alert), observability.md, runbook.md, spec 7/10/15. 815 tests. Next: 7.7, which needs the user's accounts and secrets.
