# Retrieval study, step 9: retrieval 2-3 weeks ahead (RS-9)

Pre-registered in `context/decisions_retrieval.md` (RS-9, commit ea49d9b; CLARIFICATION 2026-12-01 written before any number). Development folds only; the straight-line (ridge) testbed of step 1; no network is trained. Targets: the weekly means over forecast days 1-7, 8-14 and 15-21. RMSE in °C; Δ = RMSE change (negative = the first-named is better); [95% CI] from the paired cluster jackknife, 36 clusters on all days.

## Tmax

### Baselines and information levels (no retrieval)

| Model | Week 1 | Week 2 | Week 3 | Weeks 2-3 | Weeks 2-3 vs climatology |
|---|---|---|---|---|---|
| climatology | 2.041 | 2.025 | 2.023 | 2.024 |  |
| damped persistence | 1.783 | 1.962 | 1.994 | 1.978 | -0.046 [-0.085, -0.007] **(CI < 0)** |
| Ratnam-style | 1.569 | 1.920 | 1.985 | 1.953 | -0.071 [-0.138, -0.005] **(CI < 0)** |
| B0 | 2.062 | 3.043 | 3.775 | 3.428 | +1.404 [+1.227, +1.582] (CI > 0) |
| B1 | 1.666 | 1.957 | 2.003 | 1.980 | -0.044 [-0.096, +0.008] |
| B2 | 1.616 | 1.951 | 2.012 | 1.982 | -0.042 [-0.104, +0.019] |
| B3 | 1.564 | 1.955 | 2.033 | 1.995 | -0.030 [-0.096, +0.037] |
| B4 | 1.515 | 1.918 | 2.009 | 1.964 | -0.060 [-0.138, +0.018] |

### Keys (weeks 2-3, all days; the rule needs both CIs below 0)

| Base | Key | RMSE | vs the base alone | vs its random control | Helps |
|---|---|---|---|---|---|
| B0 | RAFT | 3.417 | -0.011 [-0.023, +0.001] | -0.013 [-0.025, -0.001] **(CI < 0)** | no |
| B0 | Rz | 3.395 | -0.034 [-0.061, -0.006] **(CI < 0)** | -0.034 [-0.062, -0.007] **(CI < 0)** | yes |
| B0 | LW | 3.233 | -0.196 [-0.316, -0.075] **(CI < 0)** | -0.196 [-0.316, -0.076] **(CI < 0)** | yes |
| B1 | RAFT | 1.983 | +0.003 [-0.000, +0.006] | +0.002 [-0.001, +0.005] | no |
| B1 | Rz | 1.978 | -0.002 [-0.007, +0.003] | -0.003 [-0.008, +0.002] | no |
| B1 | LW | 1.984 | +0.004 [-0.002, +0.010] | +0.004 [-0.002, +0.010] | no |
| B2 | RAFT | 1.985 | +0.003 [+0.000, +0.006] (CI > 0) | +0.002 [-0.001, +0.005] | no |
| B2 | Rz | 1.981 | -0.001 [-0.004, +0.002] | -0.001 [-0.004, +0.002] | no |
| B2 | LW | 1.987 | +0.005 [-0.003, +0.013] | +0.005 [-0.003, +0.013] | no |
| B3 | RAFT | 1.997 | +0.002 [-0.000, +0.005] | +0.002 [-0.001, +0.005] | no |
| B3 | Rz | 1.994 | -0.001 [-0.004, +0.002] | -0.002 [-0.004, +0.001] | no |
| B3 | LW | 2.000 | +0.006 [-0.001, +0.013] | +0.005 [-0.002, +0.012] | no |
| B4 | RAFT | 1.965 | +0.001 [-0.001, +0.004] | +0.001 [-0.002, +0.003] | no |
| B4 | Rz | 1.965 | +0.001 [-0.001, +0.003] | +0.001 [-0.001, +0.003] | no |
| B4 | LW | 1.969 | +0.005 [-0.004, +0.014] | +0.005 [-0.005, +0.014] | no |

- B4 (the slow information given directly) vs B3: -0.031 [-0.059, -0.002] **(CI < 0)**.
- B1 + Rz vs the Ratnam-style baseline: +0.025 [-0.002, +0.052].

Descriptive (no rule): each key against its random control at B3, by week and in the hot season (query dates 15 Mar - 31 Jul, weeks 2-3).

| Key | Week 1 | Week 2 | Week 3 | Hot season |
|---|---|---|---|---|
| RAFT | +0.001 [-0.002, +0.003] | +0.001 [-0.003, +0.006] | +0.002 [-0.001, +0.005] | +0.002 [-0.003, +0.006] |
| Rz | -0.002 [-0.007, +0.004] | -0.002 [-0.005, +0.002] | -0.002 [-0.005, +0.001] | +0.000 [-0.004, +0.005] |
| LW | +0.000 [-0.002, +0.002] | +0.007 [+0.001, +0.014] (CI > 0) | +0.003 [-0.007, +0.013] | +0.005 [-0.008, +0.018] |

## WBGT

### Baselines and information levels (no retrieval)

| Model | Week 1 | Week 2 | Week 3 | Weeks 2-3 | Weeks 2-3 vs climatology |
|---|---|---|---|---|---|
| climatology | 1.621 | 1.603 | 1.601 | 1.602 |  |
| damped persistence | 1.532 | 1.586 | 1.592 | 1.589 | -0.013 [-0.025, -0.001] **(CI < 0)** |
| Ratnam-style | 1.259 | 1.518 | 1.549 | 1.534 | -0.068 [-0.109, -0.027] **(CI < 0)** |
| B0 | 1.836 | 2.380 | 2.818 | 2.608 | +1.006 [+0.888, +1.125] (CI > 0) |
| B1 | 1.487 | 1.591 | 1.604 | 1.598 | -0.005 [-0.026, +0.017] |
| B2 | 1.369 | 1.502 | 1.520 | 1.511 | -0.091 [-0.156, -0.026] **(CI < 0)** |
| B3 | 1.234 | 1.494 | 1.546 | 1.520 | -0.082 [-0.154, -0.010] **(CI < 0)** |
| B4 | 1.176 | 1.483 | 1.539 | 1.511 | -0.091 [-0.170, -0.012] **(CI < 0)** |

### Keys (weeks 2-3, all days; the rule needs both CIs below 0)

| Base | Key | RMSE | vs the base alone | vs its random control | Helps |
|---|---|---|---|---|---|
| B0 | RAFT | 2.605 | -0.004 [-0.015, +0.008] | -0.005 [-0.016, +0.007] | no |
| B0 | Rz | 2.595 | -0.013 [-0.026, -0.001] **(CI < 0)** | -0.013 [-0.026, -0.001] **(CI < 0)** | yes |
| B0 | LW | 2.572 | -0.036 [-0.076, +0.004] | -0.037 [-0.077, +0.003] | no |
| B1 | RAFT | 1.598 | +0.001 [-0.002, +0.003] | +0.000 [-0.002, +0.003] | no |
| B1 | Rz | 1.585 | -0.012 [-0.026, +0.002] | -0.013 [-0.027, +0.001] | no |
| B1 | LW | 1.596 | -0.001 [-0.010, +0.008] | -0.001 [-0.010, +0.008] | no |
| B2 | RAFT | 1.512 | +0.001 [-0.000, +0.003] | +0.001 [-0.001, +0.002] | no |
| B2 | Rz | 1.511 | +0.000 [-0.005, +0.005] | -0.000 [-0.005, +0.005] | no |
| B2 | LW | 1.513 | +0.002 [-0.003, +0.006] | +0.001 [-0.003, +0.006] | no |
| B3 | RAFT | 1.520 | +0.001 [-0.001, +0.002] | +0.000 [-0.002, +0.002] | no |
| B3 | Rz | 1.519 | -0.001 [-0.003, +0.002] | -0.001 [-0.003, +0.001] | no |
| B3 | LW | 1.521 | +0.001 [-0.002, +0.004] | +0.001 [-0.003, +0.004] | no |
| B4 | RAFT | 1.512 | +0.001 [-0.001, +0.002] | +0.000 [-0.001, +0.002] | no |
| B4 | Rz | 1.512 | +0.000 [-0.000, +0.001] | +0.000 [-0.001, +0.001] | no |
| B4 | LW | 1.512 | +0.001 [-0.002, +0.003] | +0.001 [-0.002, +0.003] | no |

- B4 (the slow information given directly) vs B3: -0.009 [-0.026, +0.009].
- B1 + Rz vs the Ratnam-style baseline: +0.051 [+0.027, +0.076] (CI > 0).

Descriptive (no rule): each key against its random control at B3, by week and in the hot season (query dates 15 Mar - 31 Jul, weeks 2-3).

| Key | Week 1 | Week 2 | Week 3 | Hot season |
|---|---|---|---|---|
| RAFT | -0.001 [-0.003, +0.000] | -0.000 [-0.003, +0.003] | +0.000 [-0.002, +0.002] | +0.001 [-0.001, +0.004] |
| Rz | -0.008 [-0.016, +0.001] | -0.000 [-0.003, +0.003] | -0.002 [-0.005, +0.001] | +0.001 [-0.003, +0.005] |
| LW | +0.001 [-0.002, +0.003] | -0.000 [-0.004, +0.004] | +0.001 [-0.002, +0.005] | +0.002 [-0.004, +0.008] |

## The predictions

- P20 (RAFT helps at none of B1-B3, in either family): held (RAFT helps at: {'Tmax': [], 'WBGT': []}).
- P21 (B4 beats B3 in at least one family): held ({'Tmax': True, 'WBGT': False}).
- P22 (Rz helps at B3 in at least one family and at B4 in neither): failed (B3: {'Tmax': False, 'WBGT': False}; B4: {'Tmax': False, 'WBGT': False}).
- P23 (B1 + Rz does not beat the Ratnam-style baseline, in either family): held ({'Tmax': False, 'WBGT': False}).
- P24 (no model's week-3 RMSE is more than 10% below climatology's): held (Tmax: best Ratnam-style, 1.9% below; WBGT: best B2, 5.1% below).
- LW (exploratory, no prediction) helps at: {'Tmax': ['B0'], 'WBGT': []}.

