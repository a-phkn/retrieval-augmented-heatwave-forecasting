# Retrieval study, step 8, stage 1: the learned key as an add-on to C3-hop (RS-8)

Pre-registered in `context/decisions_retrieval.md` (RS-8, commit 8b4d950) before anything was run. Development folds only; no network is trained. A ridge maps the learned key's retrieved values (m = 20) to C3-hop's error, fitted on C3-hop's saved forecasts for each fold's last 2 training years, and the same is done with random windows. Δ = RMSE change (°C); negative = the first-named is better; [95% CI] from the paired cluster jackknife.

| Family | Stratum | C3-hop alone | + RL | + RL vs + RL-rand (decides) | + RL vs alone | + RL-rand vs alone |
|---|---|---|---|---|---|---|
| Tmax | all days | 2.012 | 2.005 | -0.002 [-0.005, -0.000] **(CI < 0)** | -0.007 [-0.025, +0.012] | -0.004 [-0.022, +0.013] |
| Tmax | heatwave days | 1.740 | 1.877 | +0.003 [-0.011, +0.018] | +0.138 [+0.042, +0.234] (CI > 0) | +0.134 [+0.049, +0.219] (CI > 0) |
| WBGT | all days | 2.216 | 2.188 | -0.001 [-0.003, +0.001] | -0.028 [-0.062, +0.006] | -0.027 [-0.060, +0.007] |
| WBGT | heatwave days | 2.991 | 3.430 | +0.009 [-0.001, +0.019] | +0.440 [+0.364, +0.516] (CI > 0) | +0.431 [+0.360, +0.501] (CI > 0) |

## The rule and the prediction

Stage 1 passes for a family when + RL beats + RL-rand on all days with the CI below 0; only then does stage 2 (C3-hop trained with the learned key) run for that family.

- Tmax: passes, so stage 2 is due (-0.0024 [-0.0046, -0.0001], p = 0.043, 36 clusters).
- WBGT: fails, so stage 2 does not run (-0.0008 [-0.0027, +0.0011], p = 0.375, 36 clusters).
- P18 (stage 1 fails in both families): failed.

On heatwave days both add-ons, real and random alike, raise C3-hop's error: a correction fitted on all of 2 years' days pulls the forecasts toward typical days (RS-1c). Only the comparison with the random add-on isolates what the learned key itself carries.

## Reproduction check

The learned key was rebuilt with RS-7's seeds. Its B3 setting matches RS-7's in every fold: yes.

