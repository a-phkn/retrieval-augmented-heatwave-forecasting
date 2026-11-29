# Retrieval study, step 7: a learned retrieval key (RS-7)

Pre-registered in `context/decisions_retrieval.md` (RS-7, commit 0bde1ab) before anything was run. Development folds only. A key is learned so that past windows with similar 5-day futures lie close together (InfoNCE with in-batch negatives, as in dense retrieval), cross-fitted so that no window is retrieved with an encoder that saw it, and added to the RS-1 ridge testbed. Δ = RMSE change (°C); negative = the first-named is better; [95% CI] from the paired cluster jackknife.

## Does the learned key find the right windows? (RS-1d)

| Key | Oracle rank, median: all / heatwave queries | Key-value Spearman: all / heatwave queries |
|---|---|---|
| Tmax: learned (RL) | 72.3 / 70.5 | 0.296 / 0.325 |
| Tmax: R0 (step 1) | 60.0 / 58.0 | 0.080 / -0.041 |
| Tmax: RAFT (step 1) | 52.4 / 57.0 | 0.018 / 0.026 |
| WBGT: learned (RL) | 75.6 / 74.2 | 0.482 / 0.447 |
| WBGT: R0 (step 1) | 53.7 / 50.9 | 0.023 / 0.034 |
| WBGT: RAFT (step 1) | 55.3 / 58.8 | 0.062 / 0.051 |

The oracle rank is the median percentile, under each key, of the 5 eligible windows whose real next 5 days were closest to the query's (50 = chance, 100 = ranked first).

## The ladder, all days

| Family | Base | RMSE none | RMSE RL | RL vs none | RL vs RL-rand |
|---|---|---|---|---|---|
| Tmax | B0 (own history only) | 2.421 | 2.124 | -0.298 [-0.342, -0.253] **(CI < 0)** | -0.298 [-0.343, -0.253] **(CI < 0)** |
| Tmax | B1 (+ season) | 2.168 | 2.081 | -0.086 [-0.112, -0.060] **(CI < 0)** | -0.087 [-0.113, -0.061] **(CI < 0)** |
| Tmax | B2 (+ all Delhi inputs) | 2.127 | 2.067 | -0.060 [-0.081, -0.039] **(CI < 0)** | -0.060 [-0.082, -0.039] **(CI < 0)** |
| Tmax | B3 (+ region) | 2.069 | 2.056 | -0.014 [-0.021, -0.007] **(CI < 0)** | -0.014 [-0.021, -0.007] **(CI < 0)** |
| WBGT | B0 (own history only) | 2.557 | 2.237 | -0.320 [-0.356, -0.285] **(CI < 0)** | -0.321 [-0.356, -0.285] **(CI < 0)** |
| WBGT | B1 (+ season) | 2.355 | 2.212 | -0.144 [-0.176, -0.112] **(CI < 0)** | -0.144 [-0.176, -0.112] **(CI < 0)** |
| WBGT | B2 (+ all Delhi inputs) | 2.277 | 2.202 | -0.075 [-0.093, -0.057] **(CI < 0)** | -0.075 [-0.093, -0.057] **(CI < 0)** |
| WBGT | B3 (+ region) | 2.161 | 2.156 | -0.005 [-0.010, -0.000] **(CI < 0)** | -0.005 [-0.010, -0.001] **(CI < 0)** |

## The ladder, heatwave days

| Family | Base | RMSE none | RMSE RL | RL vs none | RL vs RL-rand |
|---|---|---|---|---|---|
| Tmax | B0 (own history only) | 2.610 | 2.410 | -0.200 [-0.385, -0.016] **(CI < 0)** | -0.201 [-0.385, -0.016] **(CI < 0)** |
| Tmax | B1 (+ season) | 3.012 | 2.645 | -0.367 [-0.516, -0.217] **(CI < 0)** | -0.367 [-0.517, -0.217] **(CI < 0)** |
| Tmax | B2 (+ all Delhi inputs) | 2.675 | 2.526 | -0.149 [-0.267, -0.031] **(CI < 0)** | -0.148 [-0.267, -0.030] **(CI < 0)** |
| Tmax | B3 (+ region) | 2.542 | 2.508 | -0.033 [-0.091, +0.025] | -0.033 [-0.091, +0.025] |
| WBGT | B0 (own history only) | 4.301 | 4.000 | -0.301 [-0.563, -0.039] **(CI < 0)** | -0.302 [-0.565, -0.040] **(CI < 0)** |
| WBGT | B1 (+ season) | 4.375 | 4.067 | -0.308 [-0.481, -0.135] **(CI < 0)** | -0.308 [-0.481, -0.135] **(CI < 0)** |
| WBGT | B2 (+ all Delhi inputs) | 4.023 | 3.916 | -0.108 [-0.264, +0.048] | -0.109 [-0.265, +0.048] |
| WBGT | B3 (+ region) | 3.917 | 3.904 | -0.013 [-0.040, +0.014] | -0.013 [-0.040, +0.014] |

## Predictions

| Prediction | Tmax | WBGT | Both |
|---|---|---|---|
| P15: the learned key ranks the oracle windows above the 60th percentile, above R0's and RAFT's | True | True | True |
| P16 (decides): on B2 and B3, RL changes the error by less than 0.01 °C and does not beat RL-rand | False | False | False |
| P17: on B0, RL helps (CI below 0) and beats RL-rand | True | True | True |

## Settings

Encoder epochs (early-stopped) per fold and group, and the m chosen for RL on each base, are in `step7.json` (`encoders`, `settings`).

