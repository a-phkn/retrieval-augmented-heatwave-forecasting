# Station records rebuilt from NOAA ISD: the registered numbers, A7 and A8

Proposed amendment A8 (`docs/PROPOSED_A8_isd_station_records.md`). The study's code ran unchanged, reading the station records rebuilt from NOAA ISD (P3-7, branch `phase3-extras`) in place of the GHCN files. Each cell reads registered / A7 / A8: registered = `results_v2/`; A7 = the GHCN files cut at 2010 (`results_v2_fix/station_to_2010/`); A8 = this folder. Full detail is in the JSON files here.

Records used: safdarjung 16025 days, 1980-01-02 to 2025-08-22; ahmedabad 10669 days, 1982-01-01 to 2013-04-30; chennai 10876 days, 1982-01-01 to 2013-04-30.

How to read it:
- "No CI" means fewer than 5 year clusters remain, so no decision is possible. It is not a rejection.
- H-A and A1 test on the alert days of 2007-2018. A7 keeps only 2007-2010. A8 keeps 2007-2018, with Safdarjung's values correctly dated.
- The rebuilt city records end ahmedabad on 2013-04-30 and chennai on 2013-04-30, when their 12-hour readings give way to 24-hour ones.

## H-A, Delhi window test (`h_a_delhi.json`)

| Work / status | Alert days | Best window minus W1 | Supported | Unsafe hours outside 12-4 pm |
|---|---|---|---|---|
| low/acclimatised | 1342 / 1062 / 1355 | +0.036 [+0.021, +0.051] / +0.054 (no CI, 4 clusters) / +0.034 [+0.019, +0.049] | True / no test / True | 0.57 / 0.57 / 0.57 |
| low/unacclimatised | 1342 / 1062 / 1355 | +0.014 [+0.003, +0.024] / +0.030 (no CI, 4 clusters) / +0.013 [+0.002, +0.024] | True / no test / True | 0.60 / 0.60 / 0.60 |
| moderate/acclimatised | 1342 / 1062 / 1355 | +0.003 [-0.000, +0.007] / +0.009 (no CI, 4 clusters) / +0.004 [+0.000, +0.007] | False / no test / True | 0.63 / 0.63 / 0.63 |
| moderate/unacclimatised | 1342 / 1062 / 1355 | +0.000 [-0.000, +0.001] / +0.001 (no CI, 4 clusters) / +0.000 [+0.000, +0.000] | False / no test / False | 0.69 / 0.68 / 0.69 |
| high/acclimatised | 1342 / 1062 / 1355 | +0.000 [-0.000, +0.001] / +0.001 (no CI, 4 clusters) / +0.000 [+0.000, +0.000] | False / no test / False | 0.69 / 0.68 / 0.69 |
| high/unacclimatised | 1342 / 1062 / 1355 | +0.000 [+0.000, +0.000] / +0.000 (no CI, 4 clusters) / +0.000 [+0.000, +0.000] | False / no test / False | 0.72 / 0.72 / 0.72 |
| very_high/acclimatised | 1342 / 1062 / 1355 | +0.000 [+0.000, +0.000] / +0.000 (no CI, 4 clusters) / +0.000 [+0.000, +0.000] | False / no test / False | 0.70 / 0.70 / 0.70 |
| very_high/unacclimatised | 1342 / 1062 / 1355 | +0.000 [+0.000, +0.000] / +0.000 (no CI, 4 clusters) / +0.000 [+0.000, +0.000] | False / no test / False | 0.73 / 0.73 / 0.73 |

The Supported column is each row's 95% CI rule, before the Holm correction. H-A as the study decides it (A2.2 and A2.5: the two-sided jackknife p of the primary row, moderate work acclimatised, Holm-corrected with H-C's and E5's registered p-values): p 0.082, Holm 0.164, supported False / no test / p 0.047, Holm 0.094, supported False.

Alert-population sensitivities:

| Population | Alert days | Best window minus W1 |
|---|---|---|
| S1 IMD (2 days, Safdarjung) | 146 / 108 / 143 | +0.003 [-0.004, +0.009] / +0.007 (no CI, 3 clusters) / +0.003 [-0.004, +0.010] |
| S3 HAP departure >= +4 | 502 / 388 / 519 | +0.015 [-0.010, +0.041] / +0.036 (no CI, 4 clusters) / +0.014 [-0.009, +0.036] |
| ERA5 9-cell Tmax proxy | 582 / 582 / 582 | +0.007 [-0.003, +0.017] / +0.007 [-0.003, +0.017] / +0.007 [-0.003, +0.017] |

## A1, graded analysis (`graded_delhi.json`, h_a1)

| Work / level / WBGT | Alert days | Best window minus W1 | Rest needed outside 12-4 pm |
|---|---|---|---|
| light / TLV / wbgt | 1342 / 1062 / 1355 | +0.087 [+0.053, +0.120] / +0.109 (no CI, 4 clusters) / +0.089 [+0.061, +0.117] | 0.53 / 0.54 / 0.53 |
| light / TLV / wbgt_shade | 1342 / 1062 / 1355 | +0.017 [-0.010, +0.045] / +0.044 (no CI, 3 clusters) / +0.014 [-0.015, +0.043] | 0.36 / 0.36 / 0.36 |
| moderate / TLV / wbgt | 1342 / 1062 / 1355 | +0.025 [+0.014, +0.035] / +0.039 (no CI, 4 clusters) / +0.025 [+0.015, +0.035] | 0.59 / 0.59 / 0.60 |
| moderate / TLV / wbgt_shade | 1342 / 1062 / 1355 | +0.002 [-0.007, +0.010] / +0.011 (no CI, 4 clusters) / +0.003 [-0.004, +0.011] | 0.54 / 0.55 / 0.55 |
| heavy / TLV / wbgt | 1342 / 1062 / 1355 | +0.011 [+0.006, +0.017] / +0.020 (no CI, 4 clusters) / +0.011 [+0.006, +0.016] | 0.65 / 0.65 / 0.65 |
| heavy / TLV / wbgt_shade | 1342 / 1062 / 1355 | +0.001 [-0.003, +0.004] / +0.005 (no CI, 4 clusters) / +0.001 [-0.003, +0.004] | 0.65 / 0.65 / 0.65 |
| very_heavy / TLV / wbgt | 1342 / 1062 / 1355 | +0.006 [+0.004, +0.009] / +0.010 (no CI, 4 clusters) / +0.006 [+0.004, +0.009] | 0.69 / 0.69 / 0.69 |
| very_heavy / TLV / wbgt_shade | 1342 / 1062 / 1355 | +0.001 [-0.001, +0.003] / +0.003 (no CI, 4 clusters) / +0.001 [-0.000, +0.003] | 0.69 / 0.69 / 0.69 |
| light / AL / wbgt | 1342 / 1062 / 1355 | +0.016 [+0.008, +0.023] / +0.028 (no CI, 4 clusters) / +0.015 [+0.007, +0.022] | 0.60 / 0.60 / 0.61 |
| light / AL / wbgt_shade | 1342 / 1062 / 1355 | +0.003 [-0.006, +0.011] / +0.013 (no CI, 4 clusters) / +0.004 [-0.003, +0.012] | 0.55 / 0.55 / 0.55 |
| moderate / AL / wbgt | 1342 / 1062 / 1355 | +0.003 [+0.001, +0.005] / +0.006 (no CI, 4 clusters) / +0.003 [+0.001, +0.005] | 0.67 / 0.67 / 0.67 |
| moderate / AL / wbgt_shade | 1342 / 1062 / 1355 | +0.000 [-0.002, +0.002] / +0.003 (no CI, 4 clusters) / +0.000 [-0.002, +0.002] | 0.64 / 0.64 / 0.64 |
| heavy / AL / wbgt | 1342 / 1062 / 1355 | +0.001 [-0.000, +0.001] / +0.002 (no CI, 4 clusters) / +0.001 [+0.000, +0.002] | 0.70 / 0.70 / 0.70 |
| heavy / AL / wbgt_shade | 1342 / 1062 / 1355 | +0.000 [-0.001, +0.002] / +0.002 (no CI, 4 clusters) / +0.001 [-0.000, +0.002] | 0.69 / 0.69 / 0.69 |
| very_heavy / AL / wbgt | 1342 / 1062 / 1355 | +0.000 [-0.000, +0.000] / +0.000 (no CI, 4 clusters) / +0.000 [-0.000, +0.000] | 0.71 / 0.71 / 0.71 |
| very_heavy / AL / wbgt_shade | 1342 / 1062 / 1355 | -0.001 [-0.002, +0.000] / +0.000 (no CI, 4 clusters) / +0.000 [-0.000, +0.001] | 0.70 / 0.70 / 0.70 |

## A5, station checks (`station_checks.json`)

| City | Days | ERA5 minus station, in season (°C) |
|---|---|---|
| delhi | 7139 / 5855 / 7476 | -0.71 / -0.49 / -0.56 |
| ahmedabad | 5508 / 5229 / 5818 | -1.28 / -1.26 / -1.25 |
| chennai | 6900 / 5601 / 5947 | -1.54 / -1.48 / -1.47 |

| City | Trigger | Station years | Seasons paid, station trigger | Same years, ERA5 trigger |
|---|---|---|---|---|
| delhi | MHT 45.27/1d | 34 / 29 / 36 | 0.38 / 0.31 / 0.33 | 0.22 / 0.25 / 0.20 |
| delhi | MHT 46.53/1d | 34 / 29 / 36 | 0.06 / 0.07 / 0.06 | 0.03 / 0.03 / 0.03 |
| delhi | MHT 47/1d | 34 / 29 / 36 | 0.06 / 0.07 / 0.06 | 0.00 / 0.00 / 0.00 |
| ahmedabad | VimoSEWA 43.2/7d | 10 / 10 / 25 | 0.80 / 0.80 / 0.52 | 0.11 / 0.11 / 0.07 |
| ahmedabad | SEWA 43.6/2c | 10 / 10 / 25 | 0.90 / 0.90 / 0.72 | 0.23 / 0.23 / 0.16 |
| ahmedabad | SEWA 44.1/2c | 10 / 10 / 25 | 0.60 / 0.60 / 0.44 | 0.07 / 0.07 / 0.07 |

Chennai's station H-A (Minambakkam alert days):

| Rule | Alert days, 2007-2018 | Best window minus W1 | Supported |
|---|---|---|---|
| primary: IMD coastal on Minambakkam (Tmax>=37 & dep>=4.5), 2 days | 7 / 0 / 3 | +0.000 (no CI, 3 clusters) / - / +0.000 (no CI, 1 clusters) | no test / None / no test |
| departure only (dep>=4.5), 2 days | 7 / 0 / 3 | +0.000 (no CI, 3 clusters) / - / +0.000 (no CI, 1 clusters) | no test / None / no test |

## Section 18, alert gap (`alert_gap.json`)

| City | Alert days | Any-unsafe-hour days alerted | Rest-heavy days alerted |
|---|---|---|---|
| delhi | 146 / 108 / 143 | 0.021 / 0.016 / 0.021 | 0.051 / 0.036 / 0.048 |
| ahmedabad | 575 / 575 / 575 | 0.078 / 0.078 / 0.078 | 0.223 / 0.223 / 0.223 |
| chennai | 27 / 20 / 22 | 0.003 / 0.003 / 0.003 | 0.017 / 0.012 / 0.014 |

Ahmedabad's alert gap uses the ERA5 rule (no station series), so it does not change.

