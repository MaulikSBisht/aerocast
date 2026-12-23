# Model v2: requirements for the retrain

Track B of decision D9 (PLAN.md, 2026-12-19). The retrain happens in the research repo;
aerocast never trains. This document lists what v2 must fix, what it must ship, and what
aerocast does when it arrives. Every number here comes from the audits in PLAN.md (R1, R2,
R5) or `docs/data/`; none is a target or a guess.

## Why v1 needs replacing

| Problem in v1 | Evidence |
|---|---|
| Seven of ten slots learned a neighbouring station's data | D8; the raw files carry the shifted IDs (R1) |
| CO was dropped for nine slots: the 0-50 bound assumed mg/m³, the source sent µg/m³ | R1: 86-100% of 2019-22 CO out of bounds |
| Only 17-30% of each station's days were observed; 2023 and 2024 have no data at all | R1 |
| The validation split has no observed day, the test split 11, so val MAE 22.7 measures fit to the fill | R1 and the split dates |
| Seasonal fill used every other year, future ones included, before the split | `preprocess.py` l. 152-184, 250-257 |
| No baseline was reported | `dataset_info.json` |

## 1. Data source

Use the OpenAQ S3 archive, the source aerocast serves from, so training and serving read
the same files.

- Units: apply the rules in `docs/data/unit_rules.md` (CO `ppb` = mg/m³, NO2/SO2 `ppb` =
  µg/m³, CO `µg/m³` ÷ 1,000). aerocast's `core/units.py` and its tests are the reference;
  copy them rather than rewrite them.
- Available span: about 2019-07 to 2022-10, then 2025-02 to the present. No station has
  files from 2022-11 to 2025-01 (`docs/data/archive_units.md`). Don't fill that gap: build
  no window that crosses it.
- The archive now holds about 22 months (2025-02 onward) that v1 never saw. Use them.

## 2. Stations

Use the station each slot is named after (D12). The candidates come from
`scripts/station_candidates.json` (name match against the archive):

| Slot | v1 trained on | v2 location ID | Note |
|---|---|---|---|
| anand_vihar | 8472 (Bawana) | **you choose** | 235 is the only name match and has no files from 2019 to 2024 |
| bawana | 11603 (Chandni Chowk) | 8472 | |
| chandni_chowk | 6931 (Dwarka) | 11603 | its files start 2020-11 |
| dwarka_sector8 | 6924 (Indirapuram) | 6931 | |
| indirapuram | 8235 (Jahangirpuri) | 6924 | |
| lodhi_road | 7005 (Loni) | 5634 (Lodhi Road, IMD) | reports no SO2 |
| loni | 8239 (Okhla Phase-2) | 7005 | |
| rohini | 10831 | 10831 | unchanged |
| sector1_noida | 6980 | 6980 | unchanged |
| wazirpur | 8915 | 8915 | unchanged |

Decisions left to you:

- **anand_vihar:** (a) train on 235 from 2025-02 only, the slot's history then being
  shorter than the others'; (b) use a nearby station with a full history, renaming the slot
  to match; or (c) drop the slot, which changes the model shape and aerocast's API.
- **lodhi_road SO2:** 5634 has no SO2. Either mask the feature for that station (the
  model must then accept a per-station feature mask) or keep the v1 ID 7005 for this slot.

## 3. Preprocessing

Follow `docs/specs/serving-fidelity.md` §1-§4 and §8 exactly: units, hour-start grouping in
IST, the bounds per hour in model units, the 4-hour daily mean, and the AQI. Changes from v1:

- **CO is kept** in mg/m³ after unit resolution, with the 0-50 bound.
- **Short gaps:** interpolate the first 3 days of a missing run, as v1 did.
- **Longer gaps:** fill only inputs, never targets, and only from the training split's
  climatology (same calendar day ±7 days, training years only). Ship that table (§6).
- **Split before filling.** Fix the chronological split on calendar dates first; fit the
  scaler and the climatology on the training split only.

## 4. Windows and splits

- A window is usable only if every station has at most 3 filled input days in its 30 (the
  rule aerocast enforces when serving) and every target day is observed.
- Each split must contain observed days for every station. A proposal that fits the
  archive: train 2019-07 to 2022-10 plus 2025-02 to 2025-09; validate 2025-10 to 2026-03 (a
  full winter); test 2026-04 to the newest month. Adjust it, but record the dates in
  `dataset_info.json`.

## 5. Evaluation

Report on observed targets only, per lead day (1-7) and per station:

- MAE and RMSE of the model;
- the same for a **persistence** baseline (the window's last AQI, repeated for 7 days) and a
  **climatology** baseline (training-split mean AQI for that station and calendar day).

v2 replaces v1 only if it beats persistence on the test split. aerocast's live evaluation
(D13) scores the same three things, so the numbers can be compared.

## 6. Release artifacts

The v1 contract stays: `aqi_model.onnx` (inputs `x` [1, 30, N, 7] and `A0` [N, N], output
`aqi` [1, 7, N], opset 17), `A0_static.npy`, `scaler.json`, `parity_fixture.npz`,
`dataset_info.json`, `baseline_stats.json`, `manifest.json` with SHA-256 hashes. Additions:

- `dataset_info.json`: location ID and coordinates per slot, the split dates, the window
  rule, and the evaluation table of §5.
- `baseline_stats.json`: per feature, the raw p01, p99 and unit, next to mean and std, so
  aerocast's guard (R6) can use the training distribution.
- `training_fill.json`: the training-split climatology, in the format of
  `src/aerocast/core/training_fill.json`, so serving fills exactly as training did.
- `parity_fixture.npz` taken from a test window whose inputs are observed, not filled.

## 7. What aerocast does when v2 is released

1. Bump `models/manifest.json` to the v2 release; `scripts/fetch_model.py` verifies the hashes.
2. Migration `0005` sets each slot's location ID and archive name to §2's table.
3. Replace `core/training_fill.json` with the release's table; drop the CO exception
   (serving-fidelity §5) since v2 learned real CO.
4. The `parity-real` CI job must pass against the new artifact.
5. Remove the limitations v2 fixes from spec §15, the README and `src/aerocast/core/known_limitations.json`.
