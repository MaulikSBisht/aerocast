# Serving fidelity: preparing inputs the way training did

Decision D10 (2026-12-19): the service builds each model input with the same rules
`preprocess.py` used to build training data, so a forecast sees the distribution the
model learned. Where training's rule was wrong, this document copies it anyway and
says so. Fixing it is the v2 retrain's job (PLAN.md step U), not serving's.

Sources: `preprocess.py` and `download_hourly.py` in the research repo
(`MaulikSBisht/delhi-aqi-forecasting`, read 2026-12-19), the raw-data audit (PLAN.md R1),
and the archive audits (`docs/data/unit_rules.md`). Constants below are copied from
`preprocess.py` and the line numbers refer to that file.

## 1. Units

Every archive reading goes through `aerocast.core.units.resolve` first (R3). Unresolved
readings are dropped before anything below.

## 2. Hourly values

Training downloaded hourly values from the v3 API (`/sensors/{id}/hours`, labelled by
hour start in UTC) and converted them to Asia/Kolkata before anything else (l. 199-202).

- An archive reading labelled `t` (end of its interval, IST) belongs to the hour that
  starts at `floor_hour(t - 1 µs)`. A reading at 01:00 belongs to 00:00-01:00; one at
  00:45 too. This fits the 15-minute and the hourly files alike.
- The hour's value is the mean of its readings for that pollutant.
- The day of an hour is the IST calendar date of its start. A file for day D therefore
  fills hours D 00:00 to D 23:00, matching its `(D 00:00, D+1 00:00]` labels.

## 3. Bounds, per hour

A value outside its bound is dropped (set missing), inclusive at both ends (l. 45-53,
208-213):

| pm25 | pm10 | no2 | so2 | o3 | co |
|---|---|---|---|---|---|
| 0-1000 µg/m³ | 0-1000 µg/m³ | 0-500 µg/m³ | 0-500 µg/m³ | 0-500 µg/m³ | 0-50 mg/m³ |

## 4. Daily mean

A pollutant's daily value is the mean of its valid hours if at least 4 hours are valid
(`MIN_HOURLY`, l. 56, 215-218), otherwise missing.

## 5. CO input

Training dropped 86-100% of CO readings for nine stations, because the source reported
µg/m³ against a 0-50 bound meant for mg/m³ (PLAN.md R1). Those stations learned CO only as
the seasonal fill of §6b. The user chose on 2026-12-19 to keep them there:

- **Wazirpur (slot `wazirpur`)**, whose source gave mg/m³ and which learned real CO: CO
  follows §2-§4 and §6 like every other pollutant.
- **The other nine slots:** CO is always the §6b table value for that station and calendar
  day, whatever the archive reports. Such a value is not counted as imputed (§7); each
  forecast reports `co_source: "training_fill"` for these stations and `"observed"` for
  Wazirpur.

## 6. Gap filling, per station and pollutant

Applied in order to the daily series, as training did (l. 250-257):

a. **Short gaps.** In each run of missing days, the first 3 days (`SHORT_GAP`, l. 59) are
   filled by linear interpolation in time between the valid days either side. A run with no
   later valid day holds the last valid value for its first 3 days instead. A run with no
   earlier valid day is not filled here. This is pandas
   `interpolate(method="time", limit=3)` with its default forward direction.
b. **Seasonal fill.** Days still missing take the committed training-fill value for that
   station, pollutant and calendar day (PLAN.md R5). Training's rule was the mean of the same
   calendar day ±7 days over all other years, falling back to the series mean (l. 152-184,
   257). Training had no data in 2023 or 2024, so its 2024 values are that rule applied to all
   training years, which is exactly what the rule gives any later date. The table is those
   2024 values, checked against the parity fixture. 29 February uses the 2024 value.
c. **No days past the data.** The window ends on the latest day with real data (D6), so
   filling never creates days after it.

Short-gap filling looks back up to 3 days before the window, so a gap that starts before
the window is treated as training treated it.

## 7. Imputed days

A station-day is imputed if any of pm25, pm10, no2, so2 or o3, or CO at Wazirpur, was filled
by §6a or §6b. The existing rule stands: more than 3 imputed days of 30 for any station
refuses the forecast (spec §6). The refusal names each offending station by slot, archive
station and location ID, with its last observed day, and is saved as a failed run (D14).
A dark station is never served from the table instead.

## 8. AQI

The AQI input and the AQI target follow `compute_aqi` (l. 123-147), on the filled daily
values of §6:

- sub-index by linear interpolation within the first breakpoint segment that contains the
  value, both ends inclusive, using the breakpoint table copied from l. 71-111;
- a value above the top breakpoint gives 500;
- the AQI is the largest sub-index over pm25, pm10, no2, so2 and o3, so CO never counts and one
  valid pollutant is enough;
- the result is capped at 500 (l. 147, 273).

This is a CPCB-style index from daily means, not the official CPCB AQI, and it is labelled
`aqi_method: "cpcb_style_daily_mean"` in responses.

## 9. Input guard (R6, D11)

Not from training: these checks catch data in the wrong units, which the gap rule cannot.

- **Scale.** For each station and each of pm25, pm10, no2, so2 and o3, plus CO at Wazirpur
  (the only observed CO the model reads, §5), the mean of the window's **observed** days is
  divided by the mean of the §6b table for the same station, pollutant and days. A ratio
  below 0.1 or above 10 refuses the run. Unit errors are factors of about 1000 (F1: CO in
  µg/m³ read as mg/m³), so they land far outside the band, while real departures from the
  season (a smoggy week at three times the usual level) stay inside it. A station-pollutant
  with no observed day is left to §7.
- **Clipping.** No feature may have more than 10% of its window values clipped to the
  training range by normalisation.

Either failure is saved as a failed run with code `input_out_of_range` and returns 422.

## What this copies on purpose

- The CO bound in mg/m³ against µg/m³ data (§5) and the 2024 seasonal fill (§6b): both are
  what the model learned.
- No CO in the AQI, one pollutant enough, and continuous sub-indices instead of CPCB's
  integer bands (§8).
- The station IDs of D8, neighbours included.
