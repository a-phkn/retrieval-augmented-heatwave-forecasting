| Model | WBGT, all days | WBGT, heatwave days | Tmax, all days | Tmax, heatwave days |
|---|---|---|---|---|
| C3-hop (ours) | 2.258 | 3.023 | 2.234 | 2.307 |
| C3-hop + Rg | 2.255 | 3.101 | 2.230 | 2.426 |
| Delhi-only LSTM | 2.386 | 3.103 | 2.361 | 2.548 |
| LSTM + Rg | 2.344 | 3.279 | 2.337 | 2.647 |
| Ridge | 2.293 | 4.151 | 2.276 | 2.889 |
| Ridge, hot days weighted | 2.299 | 3.740 | 2.317 | 2.528 |
| Chronos-2, zero-shot | 2.387 | 3.822 | 2.409 | 3.101 |
| TimesFM 3.0, zero-shot | 2.396 | 3.828 | 2.411 | 3.053 |
| Persistence | 3.043 | 3.775 | 2.772 | 2.555 |
| Climatology | 2.568 | 4.749 | 2.868 | 4.447 |

| Hypothesis | Comparison (WBGT) | Days | ΔRMSE (°C) [95% CI] | p | Holm p | Supported |
|---|---|---|---|---|---|---|
| H1 | C3-hop vs the Delhi-only LSTM | all days | −0.127 [−0.180, −0.075] | < 0.001 | < 0.001 | yes |
| H2 | C3-hop vs the Delhi-only LSTM | heatwave days | −0.081 [−0.261, +0.100] | 0.337 | 0.337 | no |
| H3 | C3-hop vs the hot-day-weighted ridge | heatwave days | −0.718 [−0.895, −0.540] | < 0.001 | < 0.001 | yes |
| H4 | LSTM + Rg vs the Delhi-only LSTM | all days | −0.042 [−0.080, −0.004] | 0.033 | 0.066 | no |
