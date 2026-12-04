# P3-2: a corrector on top of a global forecast, and the blend with C3-hop

Pre-registered 2026-11-05 in `context/decisions_phase3.md` (variant (a) dropped 2026-11-21; CLARIFICATION 2026-12-01, written before any number). Post-test and descriptive: 2024-2026 are test years. RMSE in °C; Δ = new minus old (negative = better); [95% CI] from the paired cluster jackknife (none below 5 clusters, fragile below 10). (b) = running bias correction over the previous 60 days; (c) = (b) plus a separate correction on forecast-hot rows; (d) = the blend of the (b)-corrected global forecast with the (b)-corrected C3-hop forecast.

## Tmax

C3-hop's own (b) over every test row (2019-2026, 24 clusters): all days 2.187 -> 2.219, Δ +0.031 [+0.011, +0.052].

### IFS

Query dates 2024-02-05 to 2026-09-02; 4705 rows, 9 clusters; 210 forecast-hot rows.

| Forecast | All days | Heat season | Heatwave days | Forecast-hot rows | Bias, all days | R-point ETS | Brier |
|---|---|---|---|---|---|---|---|
| raw | 1.763 | 1.752 | 1.584 | 2.509 | -0.651 | 0.331 | 0.101 |
| (b) | 1.679 | 1.763 | 1.415 | 2.358 | -0.024 | 0.415 | 0.093 |
| (c) | 1.672 | 1.748 | 1.520 | 2.244 | -0.058 | 0.400 | 0.087 |
| (d) | 1.613 | 1.692 | 1.425 | 2.074 | -0.053 | 0.431 | 0.083 |
| C3-hop | 2.126 | 2.476 | 2.384 | 2.361 | +0.174 | 0.216 | 0.104 |
| C3-hop (b) | 2.169 | 2.523 | 2.462 | 2.349 | -0.037 | 0.262 | 0.102 |

| Comparison | All days | Heatwave days (RMSE difference) | Reading |
|---|---|---|---|
| (b) vs raw | -0.084 [-0.231, +0.064] | -0.169 | does not improve |
| (c) vs raw | -0.091 [-0.230, +0.048] | -0.064 | does not improve |
| (d) vs raw | -0.150 [-0.324, +0.025] | -0.159 | does not improve |
| (d) vs (b) | -0.066 [-0.173, +0.041] | +0.010 | does not improve |
| C3-hop (b) vs C3-hop | +0.043 [+0.019, +0.067] | +0.078 | does not improve |

Mean blend weight on C3-hop by lead 1-5: 0.27, 0.22, 0.24, 0.27, 0.32.

### AIFS

Query dates 2024-03-15 to 2025-03-10; 1795 rows, 3 clusters; 67 forecast-hot rows.

| Forecast | All days | Heat season | Heatwave days | Forecast-hot rows | Bias, all days | R-point ETS | Brier |
|---|---|---|---|---|---|---|---|
| raw | 2.116 | 1.694 | 2.506 | 1.322 | -1.503 | 0.460 | 0.091 |
| (b) | 1.439 | 1.365 | 1.548 | 0.584 | -0.056 | 0.611 | 0.069 |
| (c) | 1.439 | 1.366 | 1.552 | 0.606 | -0.058 | 0.611 | 0.069 |
| (d) | 1.382 | 1.336 | 1.429 | 0.641 | -0.055 | 0.623 | 0.066 |
| C3-hop | 1.894 | 2.036 | 2.220 | 2.265 | -0.146 | 0.362 | 0.121 |
| C3-hop (b) | 1.947 | 2.064 | 1.921 | 1.938 | -0.060 | 0.447 | 0.109 |

| Comparison | All days | Heatwave days (RMSE difference) | Reading |
|---|---|---|---|
| (b) vs raw | -0.677 (no CI) | -0.958 | descriptive |
| (c) vs raw | -0.677 (no CI) | -0.954 | descriptive |
| (d) vs raw | -0.735 (no CI) | -1.077 | descriptive |
| (d) vs (b) | -0.057 (no CI) | -0.119 | descriptive |
| C3-hop (b) vs C3-hop | +0.053 (no CI) | -0.299 | descriptive |

Mean blend weight on C3-hop by lead 1-5: 0.25, 0.22, 0.20, 0.21, 0.23.

### GFS

Query dates 2024-01-20 to 2026-09-02; 4785 rows, 9 clusters; 932 forecast-hot rows.

| Forecast | All days | Heat season | Heatwave days | Forecast-hot rows | Bias, all days | R-point ETS | Brier |
|---|---|---|---|---|---|---|---|
| raw | 3.730 | 4.418 | 2.574 | 4.933 | +2.888 | 0.176 | 0.322 |
| (b) | 2.356 | 2.540 | 1.612 | 2.574 | +0.077 | 0.315 | 0.108 |
| (c) | 2.361 | 2.551 | 1.844 | 2.599 | +0.052 | 0.239 | 0.117 |
| (d) | 2.030 | 2.274 | 1.623 | 2.389 | +0.084 | 0.280 | 0.106 |
| C3-hop | 2.120 | 2.476 | 2.384 | 2.430 | +0.184 | 0.216 | 0.104 |
| C3-hop (b) | 2.161 | 2.523 | 2.462 | 2.516 | -0.041 | 0.262 | 0.102 |

| Comparison | All days | Heatwave days (RMSE difference) | Reading |
|---|---|---|---|
| (b) vs raw | -1.375 [-1.980, -0.770] | -0.962 | improves |
| (c) vs raw | -1.370 [-1.968, -0.772] | -0.730 | improves |
| (d) vs raw | -1.700 [-2.191, -1.210] | -0.950 | improves |
| (d) vs (b) | -0.325 [-0.510, -0.141] | +0.012 | improves |
| C3-hop (b) vs C3-hop | +0.041 [+0.017, +0.065] | +0.078 | does not improve |

Mean blend weight on C3-hop by lead 1-5: 0.63, 0.52, 0.50, 0.47, 0.47.

### AIFS Single (added after P3-1's first results)

Query dates 2025-02-19 to 2026-09-02; 2775 rows, 6 clusters; 1 forecast-hot rows.

| Forecast | All days | Heat season | Heatwave days | Forecast-hot rows | Bias, all days | R-point ETS | Brier |
|---|---|---|---|---|---|---|---|
| raw | 1.889 | 2.018 | 2.635 | 0.322 | -1.309 | 0.007 | 0.090 |
| (b) | 1.390 | 1.560 | 1.228 | 1.212 | -0.027 | 0.289 | 0.066 |
| (c) | 1.390 | 1.560 | 1.228 | 1.212 | -0.027 | 0.289 | 0.066 |
| (d) | 1.313 | 1.471 | 1.459 | 1.051 | -0.032 | 0.165 | 0.074 |
| C3-hop | 2.274 | 2.660 | 2.492 | 0.197 | +0.373 | 0.066 | 0.088 |
| C3-hop (b) | 2.311 | 2.718 | 2.945 | 0.012 | +0.037 | 0.074 | 0.090 |

| Comparison | All days | Heatwave days (RMSE difference) | Reading |
|---|---|---|---|
| (b) vs raw | -0.498 [-0.735, -0.261] | -1.407 | improves |
| (c) vs raw | -0.498 [-0.735, -0.261] | -1.407 | improves |
| (d) vs raw | -0.575 [-0.731, -0.419] | -1.176 | improves |
| (d) vs (b) | -0.077 [-0.188, +0.034] | +0.231 | does not improve |
| C3-hop (b) vs C3-hop | +0.036 [-0.008, +0.081] | +0.453 | does not improve |

Mean blend weight on C3-hop by lead 1-5: 0.28, 0.22, 0.21, 0.21, 0.23.

## WBGT (physical)

C3-hop's own (b) over every test row (2019-2026, 24 clusters): all days 2.232 -> 2.240, Δ +0.008 [-0.009, +0.025].

### IFS

Query dates 2024-03-07 to 2026-09-02; 4533 rows, 9 clusters; 129 forecast-hot rows.

| Forecast | All days | Heat season | Heatwave days | Forecast-hot rows | Bias, all days | R-point ETS | Brier |
|---|---|---|---|---|---|---|---|
| raw | 1.969 | 2.001 | 3.277 | 2.948 | -0.687 | 0.076 | 0.091 |
| (b) | 1.861 | 1.876 | 2.718 | 3.423 | +0.027 | 0.107 | 0.109 |
| (c) | 1.839 | 1.841 | 2.810 | 2.976 | -0.004 | 0.114 | 0.096 |
| (d) | 1.770 | 1.770 | 3.115 | 2.573 | -0.010 | 0.069 | 0.083 |
| C3-hop | 2.217 | 2.195 | 3.077 | 2.433 | +0.361 | 0.048 | 0.077 |
| C3-hop (b) | 2.223 | 2.177 | 3.943 | 2.779 | -0.026 | 0.004 | 0.071 |

| Comparison | All days | Heatwave days (RMSE difference) | Reading |
|---|---|---|---|
| (b) vs raw | -0.108 [-0.222, +0.007] | -0.559 | does not improve |
| (c) vs raw | -0.130 [-0.237, -0.022] | -0.467 | improves |
| (d) vs raw | -0.199 [-0.334, -0.064] | -0.163 | improves |
| (d) vs (b) | -0.091 [-0.134, -0.049] | +0.396 | does not improve |
| C3-hop (b) vs C3-hop | +0.005 [-0.030, +0.041] | +0.866 | does not improve |

Mean blend weight on C3-hop by lead 1-5: 0.24, 0.26, 0.28, 0.33, 0.37.

### GFS

Query dates 2024-01-20 to 2026-09-02; 4781 rows, 9 clusters; 28 forecast-hot rows.

| Forecast | All days | Heat season | Heatwave days | Forecast-hot rows | Bias, all days | R-point ETS | Brier |
|---|---|---|---|---|---|---|---|
| raw | 2.646 | 2.552 | 4.967 | 2.433 | -1.644 | 0.025 | 0.071 |
| (b) | 2.120 | 2.076 | 3.583 | 3.560 | -0.033 | 0.066 | 0.100 |
| (c) | 2.120 | 2.076 | 3.583 | 3.560 | -0.033 | 0.066 | 0.100 |
| (d) | 1.986 | 1.943 | 3.688 | 2.492 | -0.065 | 0.012 | 0.076 |
| C3-hop | 2.209 | 2.193 | 3.077 | 2.353 | +0.363 | 0.048 | 0.076 |
| C3-hop (b) | 2.213 | 2.176 | 3.943 | 2.728 | -0.011 | 0.004 | 0.071 |

| Comparison | All days | Heatwave days (RMSE difference) | Reading |
|---|---|---|---|
| (b) vs raw | -0.526 [-0.687, -0.365] | -1.385 | improves |
| (c) vs raw | -0.526 [-0.687, -0.365] | -1.385 | improves |
| (d) vs raw | -0.660 [-0.871, -0.448] | -1.280 | improves |
| (d) vs (b) | -0.134 [-0.217, -0.050] | +0.105 | does not improve |
| C3-hop (b) vs C3-hop | +0.003 [-0.029, +0.036] | +0.866 | does not improve |

Mean blend weight on C3-hop by lead 1-5: 0.44, 0.38, 0.42, 0.42, 0.42.

### AIFS Single (added after P3-1's first results)

Query dates 2025-02-19 to 2026-09-02; 2745 rows, 6 clusters; 108 forecast-hot rows.

| Forecast | All days | Heat season | Heatwave days | Forecast-hot rows | Bias, all days | R-point ETS | Brier |
|---|---|---|---|---|---|---|---|
| raw | 1.678 | 1.684 | 2.692 | 2.596 | -0.254 | 0.174 | 0.080 |
| (b) | 1.689 | 1.700 | 2.475 | 2.720 | +0.002 | 0.201 | 0.080 |
| (c) | 1.664 | 1.662 | 2.450 | 2.294 | -0.030 | 0.227 | 0.065 |
| (d) | 1.556 | 1.546 | 2.745 | 2.092 | -0.005 | 0.176 | 0.065 |
| C3-hop | 2.260 | 2.243 | 3.081 | 2.586 | +0.487 | 0.071 | 0.062 |
| C3-hop (b) | 2.243 | 2.201 | 4.020 | 3.173 | -0.008 | -0.001 | 0.062 |

| Comparison | All days | Heatwave days (RMSE difference) | Reading |
|---|---|---|---|
| (b) vs raw | +0.011 [-0.004, +0.026] | -0.217 | does not improve |
| (c) vs raw | -0.014 [-0.060, +0.031] | -0.242 | does not improve |
| (d) vs raw | -0.123 [-0.165, -0.081] | +0.053 | does not improve |
| (d) vs (b) | -0.134 [-0.186, -0.081] | +0.269 | does not improve |
| C3-hop (b) vs C3-hop | -0.017 [-0.062, +0.029] | +0.939 | does not improve |

Mean blend weight on C3-hop by lead 1-5: 0.29, 0.24, 0.26, 0.28, 0.33.

