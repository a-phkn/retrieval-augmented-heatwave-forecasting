# Retrieval study, step 8: the learned key with C3-hop (RS-8)

Pre-registered in `context/decisions_retrieval.md` (RS-8, commit 8b4d950) before anything was run. Development folds only.

## Stage 1: a relevance screen (no network is trained)

A ridge maps the learned key's retrieved values (m = 20) to C3-hop's error, fitted on C3-hop's saved forecasts for each fold's last 2 training years, and the same is done with random windows. Δ = RMSE change (°C); negative = the first-named is better; [95% CI] from the paired cluster jackknife.

| Family | Stratum | C3-hop alone | + RL | + RL vs + RL-rand (decides) | + RL vs alone | + RL-rand vs alone |
|---|---|---|---|---|---|---|
| Tmax | all days | 2.012 | 2.005 | -0.002 [-0.005, -0.000] **(CI < 0)** | -0.007 [-0.025, +0.012] | -0.004 [-0.022, +0.013] |
| Tmax | heatwave days | 1.740 | 1.877 | +0.003 [-0.011, +0.018] | +0.138 [+0.042, +0.234] (CI > 0) | +0.134 [+0.049, +0.219] (CI > 0) |
| WBGT | all days | 2.216 | 2.188 | -0.001 [-0.003, +0.001] | -0.028 [-0.062, +0.006] | -0.027 [-0.060, +0.007] |
| WBGT | heatwave days | 2.991 | 3.430 | +0.009 [-0.001, +0.019] | +0.440 [+0.364, +0.516] (CI > 0) | +0.431 [+0.360, +0.501] (CI > 0) |

### The rule and the prediction

Stage 1 passes for a family when + RL beats + RL-rand on all days with the CI below 0; only then does stage 2 (C3-hop trained with the learned key) run for that family.

- Tmax: passes, so stage 2 is due (-0.0024 [-0.0046, -0.0001], p = 0.043, 36 clusters).
- WBGT: fails, so stage 2 does not run (-0.0008 [-0.0027, +0.0011], p = 0.375, 36 clusters).
- P18 (stage 1 fails in both families): failed.

On heatwave days both add-ons, real and random alike, raise C3-hop's error: a correction fitted on all of 2 years' days pulls the forecasts toward typical days (RS-1c). Only the comparison with the random add-on isolates what the learned key itself carries.

### Reproduction check

The learned key was rebuilt with RS-7's seeds. Its B3 setting matches RS-7's in every fold: yes.

## Stage 2: C3-hop trained with the learned key (Tmax)

C3-hop as frozen, plus the key's 5 values (m = 20, standardised on the training windows) as extra Delhi channels on its 14 input days; 10 seeds x 4 folds. Compared with C3-hop's saved forecasts for the same seeds, folds and windows. RMSE in °C (mean of the seeds' RMSE); Δ = new minus old (negative = the key helps).

| Compared with | Days | Its RMSE | RMSE with the key | Δ [95% CI] |
|---|---|---|---|---|
| C3-hop | all days | 2.065 | 2.071 | +0.006 [-0.017, +0.028] |
| C3-hop | heatwave days | 1.827 | 1.764 | -0.063 [-0.216, +0.091] |

| Lead | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| C3-hop | 1.443 | 1.859 | 2.120 | 2.318 | 2.433 |
| C3-hop + the learned key | 1.453 | 1.863 | 2.121 | 2.317 | 2.447 |

- The rule (all-days CI against C3-hop below 0): it does not help (+0.0055 [-0.0167, +0.0278]).
- The RL-rand control: not needed.
- P19 (a gain smaller than RS-7's on B3, 0.014 °C): held.

