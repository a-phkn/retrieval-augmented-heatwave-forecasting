# E5's trigger on ECMWF's forecasts, 2024-2026 (proposed A9, descriptive)

Proposed amendment A9 (`docs/PROPOSED_A9_ecmwf_trigger.md`). Post-test and descriptive: no CI and no test. Event: the target day's rest-hours >= 9.0 (moderate work, TLV, sun WBGT, 9-cell mean), in season. Each trigger fires when its score reaches a threshold set by the study's conformal risk control (alpha = 0.2), fitted leave-one-season-out: each season's threshold comes from the other seasons. The registered E5 trigger keeps its own threshold, fitted per seed on 2017-2018, with its seeds' fires averaged.

Each cell reads miss rate / false-alarm rate / Peirce score. The miss rate is the share of event days with no trigger, the false-alarm rate the share of the other in-season days with one, and Peirce = 1 - miss rate - false-alarm rate (0 = no skill, 1 = perfect).

## IFS

Days: 2024-03-15 to 2026-09-02 (seasons 2024, 2025, 2026).

| Lead | Days (events) | ECMWF | C3-hop | persistence | E5 as registered (C3-hop, 2017-2018 calibration) |
|---|---|---|---|---|---|
| 1 | 565 (231) | 0.19 / 0.23 / +0.58 | 0.21 / 0.32 / +0.47 | 0.19 / 0.19 / +0.62 | 0.20 / 0.33 / +0.48 |
| 2 | 573 (231) | 0.20 / 0.24 / +0.56 | 0.21 / 0.34 / +0.45 | 0.19 / 0.34 / +0.47 | 0.19 / 0.36 / +0.45 |
| 3 | 574 (231) | 0.22 / 0.26 / +0.52 | 0.20 / 0.33 / +0.47 | 0.19 / 0.38 / +0.44 | 0.17 / 0.38 / +0.45 |
| 4 | 575 (231) | 0.21 / 0.28 / +0.51 | 0.20 / 0.33 / +0.47 | 0.20 / 0.38 / +0.42 | 0.17 / 0.38 / +0.45 |
| 5 | 569 (231) | 0.19 / 0.32 / +0.49 | 0.21 / 0.32 / +0.47 | 0.17 / 0.42 / +0.41 | 0.16 / 0.39 / +0.45 |

## IFS HRES 9 km, 12 UTC run

Days: 2024-03-15 to 2026-09-02 (seasons 2024, 2025, 2026).

| Lead | Days (events) | ECMWF | C3-hop | persistence | E5 as registered (C3-hop, 2017-2018 calibration) |
|---|---|---|---|---|---|
| 1 | 571 (231) | 0.20 / 0.20 / +0.60 | 0.21 / 0.31 / +0.48 | 0.19 / 0.18 / +0.62 | 0.20 / 0.32 / +0.48 |
| 2 | 571 (231) | 0.22 / 0.24 / +0.54 | 0.21 / 0.34 / +0.45 | 0.19 / 0.34 / +0.47 | 0.19 / 0.36 / +0.45 |
| 3 | 570 (230) | 0.20 / 0.24 / +0.56 | 0.20 / 0.33 / +0.47 | 0.19 / 0.38 / +0.44 | 0.17 / 0.39 / +0.45 |
| 4 | 570 (230) | 0.19 / 0.24 / +0.57 | 0.20 / 0.33 / +0.46 | 0.20 / 0.39 / +0.41 | 0.17 / 0.38 / +0.45 |
| 5 | 570 (231) | 0.20 / 0.29 / +0.51 | 0.21 / 0.31 / +0.48 | 0.17 / 0.42 / +0.41 | 0.16 / 0.38 / +0.46 |

## AIFS Single

Days: 2025-03-15 to 2026-09-02 (seasons 2025, 2026).

| Lead | Days (events) | ECMWF | C3-hop | persistence | E5 as registered (C3-hop, 2017-2018 calibration) |
|---|---|---|---|---|---|
| 1 | 372 (141) | 0.18 / 0.16 / +0.65 | 0.20 / 0.38 / +0.42 | 0.18 / 0.27 / +0.55 | 0.24 / 0.35 / +0.41 |
| 2 | 358 (141) | 0.24 / 0.13 / +0.63 | 0.23 / 0.39 / +0.37 | 0.16 / 0.39 / +0.45 | 0.23 / 0.40 / +0.37 |
| 3 | 359 (141) | 0.21 / 0.17 / +0.62 | 0.21 / 0.36 / +0.43 | 0.22 / 0.40 / +0.38 | 0.18 / 0.43 / +0.39 |
| 4 | 360 (141) | 0.19 / 0.23 / +0.58 | 0.21 / 0.37 / +0.42 | 0.21 / 0.44 / +0.36 | 0.16 / 0.43 / +0.41 |
| 5 | 361 (141) | 0.19 / 0.27 / +0.54 | 0.23 / 0.35 / +0.42 | 0.20 / 0.47 / +0.33 | 0.15 / 0.44 / +0.41 |

## Notes

- The ECMWF scores are P3-1's daily extract (`v2_fix/data/open_meteo_runs_daily.parquet`): Liljegren WBGT from each model's forecast fields, the daily maximum per cell, then the 9-cell mean.
- C3-hop's score is its test-fold forecast, the mean over its 10 seeds. Persistence's score is the issue day's observed rest-hours.
- With two or three seasons, a single season's weather moves these rates a lot; they are descriptive only.
- The 2019+ hourly file was built with the study's own builder (`python -m v2_fix.build_test_hourly`), its 1980-2018 rows checked against the received development file.

