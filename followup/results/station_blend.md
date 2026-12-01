# P3-3 (iii), second step: the P3-2 variants against the station (Tmax)

Pre-registered 2026-11-05 in `context/decisions_phase3.md` (P3-3, with the clarifications of 2026-11-10 and 2026-12-01). Post-test and descriptive. The forecasts are P3-2's (`followup/results/corrector.md`), on the days the station observed (to August 2025). RMSE in °C; Δ = new minus old (negative = better); [95% CI] from the paired cluster jackknife (none below 5 clusters, fragile below 10). Station heatwave days: the label rule (normal + 3) on the station's own record.

Reproduction check: every all-day RMSE against ERA5 equals `corrector.json`'s (largest difference 2.2e-16).

## Safdarjung, rebuilt

### IFS

Target days 2024-02-05 to 2025-08-22; 2650 rows, 6 clusters.

| Forecast | All days vs ERA5 | All days vs station | Station-mapped | Station heatwave days vs ERA5 | Station heatwave days vs station | Cold bias there (forecast - station) |
|---|---|---|---|---|---|---|
| raw | 1.824 | 2.697 | 2.253 | 1.312 | 1.353 | -0.46 |
| (b) | 1.764 | 2.426 | 2.060 | 1.426 | 1.391 | -0.30 |
| (c) | 1.749 | 2.429 | 2.064 | 1.447 | 1.600 | -0.82 |
| (d) | 1.659 | 2.319 | 1.991 | 1.323 | 1.400 | -0.79 |
| C3-hop | 2.004 | 2.488 | 2.262 | 2.276 | 2.506 | -2.20 |
| C3-hop (b) | 2.047 | 2.580 | 2.334 | 2.224 | 2.424 | -1.95 |

| P3-2's comparison | All days, vs ERA5 | All days, vs station | Station heatwave days, vs station |
|---|---|---|---|
| (b) vs raw | -0.061 [-0.276, +0.155] | -0.271 [-0.681, +0.139] | +0.038 (no CI) |
| (c) vs raw | -0.075 [-0.274, +0.123] | -0.268 [-0.683, +0.147] | +0.247 (no CI) |
| (d) vs raw | -0.165 [-0.390, +0.059] | -0.378 [-0.834, +0.078] | +0.046 (no CI) |
| (d) vs (b) | -0.105 [-0.277, +0.067] | -0.107 [-0.296, +0.081] | +0.009 (no CI) |

| Against C3-hop | All days, vs ERA5 | All days, vs station | Clear change of order? |
|---|---|---|---|
| raw | -0.180 [-0.727, +0.366] | +0.209 [-0.393, +0.811] | no |
| (b) | -0.241 [-0.708, +0.226] | -0.062 [-0.424, +0.300] | no |
| (c) | -0.256 [-0.739, +0.227] | -0.059 [-0.420, +0.302] | no |
| (d) | -0.346 [-0.691, +0.000] | -0.169 [-0.486, +0.147] | no |

### AIFS

Target days 2024-03-15 to 2025-03-10; 1675 rows, 3 clusters.

| Forecast | All days vs ERA5 | All days vs station | Station-mapped | Station heatwave days vs ERA5 | Station heatwave days vs station | Cold bias there (forecast - station) |
|---|---|---|---|---|---|---|
| raw | 2.133 | 3.212 | 2.836 | 2.417 | 2.700 | -2.20 |
| (b) | 1.452 | 2.083 | 1.830 | 1.491 | 1.703 | -0.87 |
| (c) | 1.452 | 2.084 | 1.831 | 1.496 | 1.712 | -0.90 |
| (d) | 1.392 | 2.043 | 1.778 | 1.387 | 1.592 | -1.06 |
| C3-hop | 1.908 | 2.452 | 2.178 | 2.193 | 2.309 | -2.01 |
| C3-hop (b) | 1.948 | 2.443 | 2.200 | 1.911 | 1.963 | -1.55 |

| P3-2's comparison | All days, vs ERA5 | All days, vs station | Station heatwave days, vs station |
|---|---|---|---|
| (b) vs raw | -0.682 (no CI) | -1.129 (no CI) | no test |
| (c) vs raw | -0.682 (no CI) | -1.128 (no CI) | no test |
| (d) vs raw | -0.742 (no CI) | -1.169 (no CI) | no test |
| (d) vs (b) | -0.060 (no CI) | -0.040 (no CI) | no test |

| Against C3-hop | All days, vs ERA5 | All days, vs station | Clear change of order? |
|---|---|---|---|
| raw | +0.226 (no CI) | +0.761 (no CI) | no |
| (b) | -0.456 (no CI) | -0.368 (no CI) | no |
| (c) | -0.456 (no CI) | -0.368 (no CI) | no |
| (d) | -0.516 (no CI) | -0.408 (no CI) | no |

### GFS

Target days 2024-01-20 to 2025-08-22; 2730 rows, 6 clusters.

| Forecast | All days vs ERA5 | All days vs station | Station-mapped | Station heatwave days vs ERA5 | Station heatwave days vs station | Cold bias there (forecast - station) |
|---|---|---|---|---|---|---|
| raw | 3.672 | 3.103 | 3.230 | 2.793 | 2.435 | +2.06 |
| (b) | 2.446 | 2.847 | 2.497 | 1.591 | 1.738 | -1.12 |
| (c) | 2.448 | 2.856 | 2.505 | 1.789 | 1.994 | -1.48 |
| (d) | 2.037 | 2.479 | 2.238 | 1.547 | 1.734 | -1.40 |
| C3-hop | 1.996 | 2.477 | 2.257 | 2.276 | 2.506 | -2.20 |
| C3-hop (b) | 2.035 | 2.577 | 2.333 | 2.224 | 2.424 | -1.95 |

| P3-2's comparison | All days, vs ERA5 | All days, vs station | Station heatwave days, vs station |
|---|---|---|---|
| (b) vs raw | -1.226 [-2.048, -0.404] | -0.256 [-1.170, +0.658] | -0.697 (no CI) |
| (c) vs raw | -1.224 [-2.042, -0.406] | -0.247 [-1.153, +0.658] | -0.441 (no CI) |
| (d) vs raw | -1.636 [-2.360, -0.911] | -0.624 [-1.449, +0.201] | -0.701 (no CI) |
| (d) vs (b) | -0.410 [-0.650, -0.170] | -0.368 [-0.685, -0.051] | -0.004 (no CI) |

| Against C3-hop | All days, vs ERA5 | All days, vs station | Clear change of order? |
|---|---|---|---|
| raw | +1.676 [+0.947, +2.406] | +0.626 [-0.291, +1.544] | no |
| (b) | +0.450 [+0.160, +0.741] | +0.370 [+0.112, +0.629] | no |
| (c) | +0.452 [+0.168, +0.736] | +0.379 [+0.125, +0.633] | no |
| (d) | +0.041 [-0.297, +0.378] | +0.002 [-0.286, +0.291] | no |

### AIFS Single (added after P3-1's first results)

Target days 2025-02-19 to 2025-08-22; 870 rows, 3 clusters.

| Forecast | All days vs ERA5 | All days vs station | Station-mapped | Station heatwave days vs ERA5 | Station heatwave days vs station | Cold bias there (forecast - station) |
|---|---|---|---|---|---|---|
| raw | 1.842 | 2.574 | 2.206 | 2.134 | 2.661 | -2.53 |
| (b) | 1.592 | 1.937 | 1.797 | 0.943 | 1.438 | -1.21 |
| (c) | 1.592 | 1.937 | 1.797 | 0.943 | 1.438 | -1.21 |
| (d) | 1.494 | 2.027 | 1.842 | 1.336 | 1.844 | -1.71 |
| C3-hop | 2.242 | 2.681 | 2.531 | 2.446 | 2.886 | -2.61 |
| C3-hop (b) | 2.283 | 2.808 | 2.596 | 2.784 | 3.203 | -2.81 |

| P3-2's comparison | All days, vs ERA5 | All days, vs station | Station heatwave days, vs station |
|---|---|---|---|
| (b) vs raw | -0.250 (no CI) | -0.637 (no CI) | no test |
| (c) vs raw | -0.250 (no CI) | -0.637 (no CI) | no test |
| (d) vs raw | -0.348 (no CI) | -0.547 (no CI) | no test |
| (d) vs (b) | -0.098 (no CI) | +0.090 (no CI) | no test |

| Against C3-hop | All days, vs ERA5 | All days, vs station | Clear change of order? |
|---|---|---|---|
| raw | -0.400 (no CI) | -0.107 (no CI) | no |
| (b) | -0.650 (no CI) | -0.744 (no CI) | no |
| (c) | -0.650 (no CI) | -0.744 (no CI) | no |
| (d) | -0.748 (no CI) | -0.654 (no CI) | no |

## Palam, hourly maximum

### IFS

Target days 2024-02-05 to 2025-08-24; 2620 rows, 6 clusters.

| Forecast | All days vs ERA5 | All days vs station | Station-mapped | Station heatwave days vs ERA5 | Station heatwave days vs station | Cold bias there (forecast - station) |
|---|---|---|---|---|---|---|
| raw | 1.767 | 1.958 | 1.928 | 1.283 | 1.473 | -0.61 |
| (b) | 1.715 | 1.995 | 2.077 | 1.335 | 1.534 | -0.62 |
| (c) | 1.703 | 1.982 | 2.034 | 1.432 | 1.700 | -1.01 |
| (d) | 1.601 | 1.866 | 1.942 | 1.329 | 1.589 | -1.00 |
| C3-hop | 1.949 | 2.133 | 2.197 | 2.279 | 2.574 | -2.28 |
| C3-hop (b) | 1.984 | 2.175 | 2.242 | 2.164 | 2.429 | -1.94 |

| P3-2's comparison | All days, vs ERA5 | All days, vs station | Station heatwave days, vs station |
|---|---|---|---|
| (b) vs raw | -0.051 [-0.277, +0.175] | +0.037 [-0.129, +0.202] | +0.061 (no CI) |
| (c) vs raw | -0.063 [-0.278, +0.152] | +0.024 [-0.141, +0.189] | +0.227 (no CI) |
| (d) vs raw | -0.165 [-0.416, +0.086] | -0.092 [-0.289, +0.105] | +0.116 (no CI) |
| (d) vs (b) | -0.114 [-0.294, +0.067] | -0.128 [-0.316, +0.059] | +0.055 (no CI) |

| Against C3-hop | All days, vs ERA5 | All days, vs station | Clear change of order? |
|---|---|---|---|
| raw | -0.183 [-0.742, +0.376] | -0.175 [-0.629, +0.280] | no |
| (b) | -0.234 [-0.697, +0.229] | -0.138 [-0.538, +0.262] | no |
| (c) | -0.246 [-0.729, +0.238] | -0.151 [-0.590, +0.288] | no |
| (d) | -0.348 [-0.681, -0.015] | -0.266 [-0.528, -0.005] | no |

### AIFS

Target days 2024-03-15 to 2025-03-10; 1650 rows, 3 clusters.

| Forecast | All days vs ERA5 | All days vs station | Station-mapped | Station heatwave days vs ERA5 | Station heatwave days vs station | Cold bias there (forecast - station) |
|---|---|---|---|---|---|---|
| raw | 2.121 | 2.115 | 2.126 | 2.416 | 2.722 | -2.33 |
| (b) | 1.431 | 1.633 | 1.696 | 1.438 | 1.626 | -0.97 |
| (c) | 1.432 | 1.634 | 1.695 | 1.444 | 1.641 | -1.01 |
| (d) | 1.358 | 1.573 | 1.595 | 1.355 | 1.589 | -1.17 |
| C3-hop | 1.824 | 2.011 | 1.982 | 2.196 | 2.465 | -2.21 |
| C3-hop (b) | 1.854 | 2.029 | 2.060 | 1.873 | 2.103 | -1.71 |

| P3-2's comparison | All days, vs ERA5 | All days, vs station | Station heatwave days, vs station |
|---|---|---|---|
| (b) vs raw | -0.690 (no CI) | -0.482 (no CI) | no test |
| (c) vs raw | -0.689 (no CI) | -0.481 (no CI) | no test |
| (d) vs raw | -0.763 (no CI) | -0.542 (no CI) | no test |
| (d) vs (b) | -0.073 (no CI) | -0.060 (no CI) | no test |

| Against C3-hop | All days, vs ERA5 | All days, vs station | Clear change of order? |
|---|---|---|---|
| raw | +0.296 (no CI) | +0.104 (no CI) | no |
| (b) | -0.393 (no CI) | -0.378 (no CI) | no |
| (c) | -0.393 (no CI) | -0.378 (no CI) | no |
| (d) | -0.467 (no CI) | -0.439 (no CI) | no |

### GFS

Target days 2024-01-20 to 2025-08-24; 2700 rows, 6 clusters.

| Forecast | All days vs ERA5 | All days vs station | Station-mapped | Station heatwave days vs ERA5 | Station heatwave days vs station | Cold bias there (forecast - station) |
|---|---|---|---|---|---|---|
| raw | 3.583 | 3.779 | 4.325 | 2.337 | 2.047 | +1.71 |
| (b) | 2.384 | 2.619 | 2.629 | 1.443 | 1.749 | -1.34 |
| (c) | 2.388 | 2.622 | 2.615 | 1.745 | 2.066 | -1.73 |
| (d) | 1.965 | 2.202 | 2.270 | 1.468 | 1.783 | -1.53 |
| C3-hop | 1.942 | 2.145 | 2.206 | 2.279 | 2.574 | -2.28 |
| C3-hop (b) | 1.974 | 2.179 | 2.249 | 2.164 | 2.429 | -1.94 |

| P3-2's comparison | All days, vs ERA5 | All days, vs station | Station heatwave days, vs station |
|---|---|---|---|
| (b) vs raw | -1.199 [-2.012, -0.385] | -1.160 [-1.875, -0.444] | -0.298 (no CI) |
| (c) vs raw | -1.195 [-2.002, -0.387] | -1.157 [-1.875, -0.438] | +0.019 (no CI) |
| (d) vs raw | -1.619 [-2.318, -0.920] | -1.577 [-2.205, -0.949] | -0.264 (no CI) |
| (d) vs (b) | -0.420 [-0.677, -0.163] | -0.417 [-0.671, -0.164] | +0.033 (no CI) |

| Against C3-hop | All days, vs ERA5 | All days, vs station | Clear change of order? |
|---|---|---|---|
| raw | +1.641 [+0.979, +2.303] | +1.634 [+1.069, +2.199] | no |
| (b) | +0.442 [+0.136, +0.749] | +0.474 [+0.232, +0.717] | no |
| (c) | +0.446 [+0.145, +0.747] | +0.477 [+0.231, +0.724] | no |
| (d) | +0.022 [-0.334, +0.379] | +0.057 [-0.306, +0.420] | no |

### AIFS Single (added after P3-1's first results)

Target days 2025-02-19 to 2025-08-24; 860 rows, 3 clusters.

| Forecast | All days vs ERA5 | All days vs station | Station-mapped | Station heatwave days vs ERA5 | Station heatwave days vs station | Cold bias there (forecast - station) |
|---|---|---|---|---|---|---|
| raw | 1.889 | 1.802 | 1.626 | 2.581 | 2.965 | -2.92 |
| (b) | 1.626 | 1.556 | 1.790 | 0.973 | 1.242 | -1.19 |
| (c) | 1.626 | 1.556 | 1.790 | 0.973 | 1.242 | -1.19 |
| (d) | 1.504 | 1.542 | 1.706 | 1.453 | 1.828 | -1.76 |
| C3-hop | 2.222 | 2.416 | 2.618 | 2.675 | 3.080 | -2.69 |
| C3-hop (b) | 2.260 | 2.487 | 2.631 | 3.295 | 3.695 | -3.14 |

| P3-2's comparison | All days, vs ERA5 | All days, vs station | Station heatwave days, vs station |
|---|---|---|---|
| (b) vs raw | -0.263 (no CI) | -0.246 (no CI) | no test |
| (c) vs raw | -0.263 (no CI) | -0.246 (no CI) | no test |
| (d) vs raw | -0.385 (no CI) | -0.260 (no CI) | no test |
| (d) vs (b) | -0.122 (no CI) | -0.014 (no CI) | no test |

| Against C3-hop | All days, vs ERA5 | All days, vs station | Clear change of order? |
|---|---|---|---|
| raw | -0.333 (no CI) | -0.614 (no CI) | no |
| (b) | -0.596 (no CI) | -0.860 (no CI) | no |
| (c) | -0.596 (no CI) | -0.860 (no CI) | no |
| (d) | -0.718 (no CI) | -0.874 (no CI) | no |

## Notes

- GraphCast 2020 is not run: P3-2a and its download were dropped (2026-11-21).
- WBGT is not part of the station check (no humidity in the station's daily maximum).
- Global-model values: `followup/data/open_meteo_runs_daily.parquet`, SHA-256 58ceaaaca724b4dbffbd79ea21717d9aa322efddc4ec5cec8b9d6e64660c4ccd.
