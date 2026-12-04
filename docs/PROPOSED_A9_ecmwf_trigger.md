# Proposed amendment A9 to `docs/PROTOCOL_V2.md`: the E5 trigger on ECMWF's forecasts (descriptive)

Proposed on 29 Nov 2026 by Sudarshan, on the branch `v2-station-fix` (made from `experiments-v2` at 5534094), for the
study's author to accept or reject. It was written before the study's 2019+ hourly file was built here and before any
trigger was computed. It changes no file of the study: it imports the study's functions unchanged. It is post-test
and descriptive. It is not a hypothesis, has no pass rule, and is not in the Holm family.

## Why

- E5's trigger fires on C3-hop's forecast of the daily maximum WBGT. On the test years it keeps its promised miss
  rate, but it does not beat persistence ("same as yesterday") at lead 1 and ties it at leads 2-5 (A3, A3.2).
- ECMWF's forecasts are more accurate than C3-hop's at short leads. P3-1 on the branch `phase3-extras` found WBGT
  from AIFS at 1.68 °C RMSE against C3-hop's 2.26 °C on all days of 2025-2026. Their WBGT was computed from the
  forecast fields with the same Liljegren physics as the study's (`pipeline/build_wbgt_liljegren.py`): the daily
  maximum per cell, then the 9-cell mean. That is the same quantity C3-hop forecasts.
- So the question is whether a better forecast makes a better trigger.

## What is computed

- **Event:** as E5 (A2.1): the target day's rest-hours >= R = 9.0 (moderate work, TLV, sun WBGT, 9-cell mean, hours
  06-20), from the study's `rest_hours` on its hourly files, in season (15 Mar - 30 Sep).
- **The 2019+ hourly file:** `data/raw/era5_v2/_wbgt/delhi_hourly_test.parquet` was not among the received files. It
  is built here with the study's own `v2.build_delhi_hourly.build()`, after `v2.test_lock_v2.require()` passes. Its
  1980-2018 rows must equal the received `delhi_hourly_dev.parquet`, otherwise nothing is computed. The received dev
  file is not overwritten.
- **Scores, each on the target day at leads 1-5:**
  - ECMWF IFS (`IFS` in P3-1's daily extract, 0.25°, from 2024-03), the primary; then IFS HRES 9 km (12 UTC run, from
    2024-03) and AIFS Single (from 2025-02);
  - C3-hop's test-fold forecast (`predictions_test/A2Lr_hw5_C3hop/test.parquet`), the mean over its 10 seeds;
  - persistence: the issue day's observed rest-hours, as in `v2.run_test_v2.persistence_fire`.
- **Days:** in-season target days of 2024-2026 with that ECMWF model's forecast at that lead and an event value.
  C3-hop and persistence are scored on exactly the same days.
- **Threshold:** the study's `crc_threshold`, α = 0.20, by leave-one-season-out. There are no ECMWF forecasts for
  2017-2018, E5's calibration block. Each season's threshold is fitted on the other seasons' days. The same is done
  for C3-hop and persistence, so all three are calibrated alike.
- **Reported, per model and lead:**
  - the miss rate (event days without a trigger);
  - the false-alarm rate (share of non-event in-season days with a trigger, the POFD);
  - the Peirce score (hit rate minus false-alarm rate);
  - the triggers per season;
  - beside them, the registered E5 trigger (C3-hop, calibrated on 2017-2018 per seed, as `v2.run_test_v2.model_fire`)
    on the same days.
- No CI and no test: three seasons give at most 6 year x season clusters. The numbers are counts and rates.

## Code and outputs

- `python -m v2_fix.build_test_hourly`, then `python -m v2_fix.ecmwf_trigger`. Results go to
  `results_v2_fix/ecmwf_trigger/` (JSON and `report.md`).
- P3-1's daily extract is copied into `v2_fix/data/open_meteo_runs_daily.parquet` with its SHA-256 checked.
- The study's functions are imported unchanged: `test_lock_v2.require`, `build_delhi_hourly.build`,
  `run_test_v2.rest_hours` and `model_fire`, `risk_control.crc_threshold`, `calibration_v2.in_season` and `ALPHA`,
  and `run_calibration_v2.R`.
- Tests on hand-made data check the leave-one-season-out threshold, the rates and that all scores use the same days.

## Expected (written now)

- At leads 2-5, ECMWF's trigger has a higher Peirce score than C3-hop's and persistence's, because its forecast is
  more accurate.
- At lead 1, persistence stays hard to beat, as in A3.
- All triggers miss about 20% of event days or fewer, as conformal risk control aims, but with few seasons the
  realised rates can stray from 0.20.

## Note added 29 Nov, after the run (`results_v2_fix/ecmwf_trigger/report.md`)

- **The 2019+ hourly file.** The study's builder reproduced the received 1980-2018 rows (largest difference
  1.1e-13). The 2019+ file runs from 2019-01-01 to 2026-09-06.
- **Peirce scores (miss rate / false-alarm rate in brackets), IFS, 2024-2026: 565-575 days, 231 event days.**
  - Lead 1: ECMWF +0.58 (0.19 / 0.23), C3-hop +0.47, persistence +0.62, the registered E5 trigger +0.48.
  - Leads 2-5: ECMWF +0.56, +0.52, +0.51 and +0.49, against C3-hop's +0.45 to +0.47 and persistence's +0.47 to
    +0.41.
- **IFS HRES 9 km** is much the same: lead 1 +0.60 against persistence's +0.62, then +0.51 to +0.57 at leads 2-5.
- **AIFS Single, 2025-2026** (358-372 days, 141 event days): +0.65, +0.63, +0.62, +0.58 and +0.54 at leads 1-5,
  ahead of persistence (+0.55 to +0.33) and C3-hop (+0.37 to +0.43) at every lead.
- **The expectations.**
  - Held: at leads 2-5 every ECMWF trigger beats C3-hop's and persistence's, though IFS only narrowly at lead 5
    (+0.49 against +0.47).
  - Held for IFS and IFS HRES, but not for AIFS Single: at lead 1 persistence stays ahead.
  - Mostly held: the miss rates are 0.15-0.24, around the 0.20 aimed at.
- **Where the gain comes from:** the triggers miss about the same share of event days (that is what conformal risk
  control sets), so the gain is fewer false alarms. ECMWF's false-alarm rate is 0.13-0.32, against C3-hop's 0.31-0.39.
