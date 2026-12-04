# Decision Log: retrieval improvements (branch `retrieval-improvements`)

Why this branch: the mentor's feedback (meeting 2026-11-09, relayed 2026-11-11). Our retrieval never helped, while the
papers we based it on report gains: RAFT (Han et al. 2025, arXiv 2505.04163) and resolution-aware retrieval (Deznabi,
Kumar & Fiterau 2025, arXiv 2510.16695). She asked us to find out *why* (the inner workings, not only "the analogues
are too cold on heatwave days"), to look at other types of retrieval, and to try to make retrieval work. The plan
(Step 1 explains, Step 2 tries to improve) was approved by the user on 2026-11-11.

Rules for this file:
- An entry is **PRE-REGISTERED** once committed and pushed, before anything it describes is run. GitHub's push time is
  the timestamp.
- Frozen entries are never edited. A later change is a new dated **DEVIATION** line under the entry; results are added
  as dated **RESULT** lines.
- Everything computed is reported, including results that go against us.
- The user allowed (2026-11-11) skipping a step that does not look promising. A skipped step gets a dated **SKIPPED**
  line with the numbers that decided it.

**Common to every entry below. PRE-REGISTERED 2026-11-11 (plan approved by the user).**
- Data: development folds only. f1-f4 have validation blocks 2007-2009, 2010-2012, 2013-2015 and 2016-2018; each fold
  trains on all earlier years from 1980. Nothing from 2019 onwards is read. A later look at the test years would be its
  own entry, labelled post-test and descriptive. Nothing here changes the frozen models, H1-H4 or the advisory.
- These validation blocks already chose the project's models (G3, G-R*, ...). Results here are exploratory evidence
  about mechanisms, not confirmation. The clean test of anything new is a prospective season.
- Code: new files only, in `retrieval_study/` (results in `retrieval_study/results/`, tests in
  `tests/test_retrieval_study_*.py`). No file under training/ models/ pipeline/ retrieval/ evaluation/ configs/
  changes, so the test lock stays valid. New code may import the frozen modules. No new dependencies.
- Families: Tmax (`t_max`, labels v2) and WBGT (`wbgt_lj_max`, labels wbgt), as in the project.
- Statistics: the paired cluster jackknife (`evaluation/compare_v2.compare`), with year x season clusters on the
  target date. The 4 folds' validation blocks are pooled: 36 clusters on all days, 12 on heatwave days. "Helps" means
  the 95% CI of the RMSE difference is below 0. Strata: all days, and the extreme stratum (heatwave days by the
  family's label rule).

**RS-1: Why retrieval did not help here. PRE-REGISTERED 2026-11-11 (plan approved by the user).**
- Question: is the reference method (RAFT) any better on our data? Does retrieval help only when it carries
  information the base model lacks?
- **RS-1a/b, the testbed** (`retrieval_study/testbed.py`):
  - Model: ridge regression (multi-output, standardised columns, unpenalised intercept). It predicts the next 5 days
    of the target minus its last input day.
    - Ridge strength from {0.1, 1, 10, 100, 1000} and, for RAFT, the number of neighbours m from {1, 5, 10, 20}. Both
      are chosen together by all-days RMSE on the fold's last 2 training years, after fitting on the earlier training
      windows whose forecast ends before them.
    - The model is then refitted on all training windows (as the project's ridge baselines are) and scored on the
      validation block.
    - RAFT trains a linear model with Adam on the squared error. A ridge reaches the same family of forecasts (any
      linear map of the inputs) in closed form. Stated difference.
  - Bases (what the model knows), from the window's input days only:
    - **B0, own history only:** the target's 14 input days minus the last one (RAFT's input normalisation).
    - **B1, + season:** B0, plus sine and cosine of the first forecast day's day of year, plus the target's normal
      (the fold's training-year climatology) on each of the 5 forecast days minus the last input value.
    - **B2, + all Delhi inputs:** B1 plus every Delhi input channel of the project's models (the 10 base features and
      the target's own channels) on all 14 input days.
    - **B3, + region:** B2 plus the regional readings Rg matches on. These are standardised anomalies on the last 3
      input days of Tmax at the 27 upstream points and at Delhi; for WBGT also the 27 points' dew point and Delhi's
      relative humidity.
  - Retrieval arms, added to each base as extra inputs:
    - **none.**
    - **RAFT, as published** (Han et al. 2025, Sec. 3; `retrieval_study/raft.py`):
      - Key: the target's 14 input days. Similarity: Pearson correlation. Values: the 5 days after each candidate's
        window minus that window's last value.
      - The top m are weighted by softmax(rho / 0.1).
      - Retrieval is done separately on windows average-pooled over p = 1, 2 and 4 days. Keys are pooled from the
        window's end (14, 7 and 3 values); values from the first forecast day (5, 2 and 1 values). The 8 values enter
        the ridge.
      - Pool: the fold's training windows. A candidate whose 19-day window overlaps the query's is excluded (RAFT's
        rule). For validation queries every candidate lies in the past.
    - **RAFT-rand:** the same machinery with m random eligible candidates (RAFT's m; 10 seeds).
    - **R0:** the project's retrieval exactly as in the runs (`FoldRetriever`, mode "sim", K = 5). It matches on v1's
      17 window features by cosine similarity, with the chronological, episode and spacing rules. Values: the mean
      raw level of the 5 analogues' next 5 days minus the query's last input value. The roughly 60 earliest training
      windows (early 1980) have fewer than 5 analogues and are left out of R0's fitting.
    - **R0-rand:** the project's random control (mode "rand", K = 5, 10 seeds).
  - Comparisons: each arm vs none, and each real arm vs its random version, per base, family and stratum.
- **RS-1c, RAFT's add-on mode on our networks:**
  - For C3-hop and the Delhi-only LSTM of each family (`{A1prime,A2Lr}_hw5_C3hop`, `{A1prime,A2Lr}_hw5`), the network
    forecast is the 10-seed ensemble mean.
  - A ridge maps RAFT's 8 values to the network's error (truth minus forecast). It is fitted on the networks' saved
    forecasts for the last 2 training years, which the networks never trained on
    (`predictions_v2/inner/`). Its strength and m are chosen leave-one-year-out within those 2 years.
  - The correction is added to the validation forecasts. RAFT-rand gets the same setting.
  - Comparisons: corrected vs network alone, and corrected vs RAFT-rand-corrected.
- **RS-1d, diagnostics (descriptive):**
  - (i) Does a similar past mean a similar future?
    - For each validation query, 200 random eligible candidates (fixed seed).
    - Spearman correlation, pooled over the pairs, between key similarity and value similarity. Value similarity is
      minus the RMSE between the candidate's 5-day change and the query's actual 5-day change.
    - Computed for the RAFT key (Pearson of the 14 days) and the R0 key (cosine of the 17 features), on all queries
      and on queries whose 5 target days include a heatwave day.
    - RAFT reports 0.60 on its ETTh1 data. Its exact definition is not given, so the comparison is rough.
  - (ii) Can the key find the right analogues?
    - The oracle analogues are the 5 eligible candidates whose actual 5-day changes are closest to the query's
      (RMSE).
    - Reported: their median percentile rank under each key (50% = no better than chance, 100% = ranked first), and
      the error of the oracle forecast (last value plus the oracle mean change) next to the real retrieval's.
  - (iii) "Cold days", on heatwave-day rows (extreme stratum), by lead:
    - the bias of the R0 analogues' mean raw level against the truth;
    - the bias of RAFT's change-based forecast (last value plus the weighted change, p = 1, the m chosen on B2);
    - the gap between the query's last input value and the mean of its R0 analogues' last input values;
    - the share of rows where no eligible candidate's raw future at that lead is as hot as the truth.
- **Predictions (written now):**
  - **P1.** RAFT does not help B2 or B3 on all days (CI includes 0 or is above it) and does not beat RAFT-rand there,
    in either family. On B0 and B1 it may help a little; this is uncertain, because RAFT's key ignores both the time
    of year and the temperature level.
  - **P2 (the information principle).**
    - R0 helps B0 on all days, with a CI below 0, and beats R0-rand there: its analogues carry the time of year and
      the level that B0 lacks.
    - Its gain shrinks from B0 to B1, and on B2 and B3 its CI includes 0.
  - **P3.** On B2 and B3 every retrieval arm's all-days change is smaller than 0.01 °C in size.
  - **P4.** The RAFT add-on gives no all-days gain for either network (CI includes 0).
  - **P5.** The key-value Spearman correlation is well below RAFT's 0.60 for both keys, and lower on heatwave-day
    queries.
  - **P6.** The oracle analogues' median percentile rank under either key is below 90%, and not higher on
    heatwave-day queries.
  - **P7.** On heatwave days the R0 analogues' mean raw level is more than 1 °C below the truth, averaged over
    leads. RAFT's change-based forecast is less cold.
- **Reading rule:** the information principle counts as supported if P2 holds in both families. P1 and P3-P7 are
  descriptive. If P2 fails, the explanation offered to the mentor has to change, and that is reported as it comes out.
- Outputs: `retrieval_study/results/step1.{md,json}`.
- **RESULT 2026-11-11** (`retrieval_study/results/step1.md`). All-days numbers unless stated. Δ = RMSE change; negative
  = retrieval helps.
  - **P2, the information principle, holds in both families.**
    - Our own retrieval (R0) cuts the error of the model that knows only the target's last 14 days (B0): Tmax by
      0.148 °C (CI -0.170 to -0.126), WBGT by 0.143 °C. It beats random retrieval by 0.13 °C in both families.
    - Give that model the season directly (B1) and the gain is gone for Tmax (+0.003, CI includes 0). For WBGT a
      trace remains (-0.009, CI below 0), equal to its margin over random. R0's features include humidity, which B1
      still lacks.
    - With all Delhi inputs (B2) or the region as well (B3), R0 changes nothing: |Δ| < 0.002 °C in both families.
  - **P1: RAFT as published adds nothing at any level, B0 included**: |Δ| ≤ 0.003 °C in both families, and it is
    never better than its random control. Its key ignores the level, and the shape of the last 14 days says nothing
    usable about the next 5 days' changes.
  - **P3 holds** (every retrieval on B2 and B3: |Δ| < 0.002 °C).
  - **P4, RAFT's add-on mode on our networks:**
    - It fails as written for the Delhi-only WBGT LSTM: -0.041 °C on all days (CI -0.080 to -0.002).
    - But the random-retrieval add-on does the same: the difference is +0.001. In every fold the add-on chose the
      strongest ridge penalty (1000), which shrinks the retrieved values to almost nothing. What is left is a
      constant shift, a bias correction learned on the inner years. It is not retrieval.
    - Every add-on makes heatwave days worse (+0.15 to +0.51 °C), because it corrects towards the average, as the
      earlier analogue correction did.
  - **P5 holds. A similar past barely means a similar future here.** The key-value correlations are 0.02 to 0.08
    against RAFT's 0.60. On heatwave queries they are -0.04 to +0.05.
  - **P6 holds.**
    - The 5 past windows whose next 5 days really matched the query's (the oracle analogues) rank only at the 52nd
      to 60th percentile under either key, against 50 for chance; on heatwave queries, 51st to 59th.
    - The pool does contain them: the oracle's own forecast has an RMSE of 0.29 °C (Tmax) and 0.37 °C (WBGT). Nothing
      in the last 14 days points to them.
  - **P7 holds, and it changes the "cold days" explanation.**
    - On heatwave days the R0 analogues' futures are 1.6 to 3.6 °C (Tmax, lead 1 to 5) and 4.4 to 4.9 °C (WBGT)
      colder than the truth. RAFT's change-based version is less cold (0.6 to 3.0 °C, and 2.8 to 4.2 °C).
    - The pool is not short of hot days: every heatwave-day value is matched or beaten by some past future (0% of
      rows without one).
    - The analogues also do not start much cooler: the query's last value is above its analogues' by 0.25 °C (Tmax)
      and 1.35 °C (WBGT) for heatwave-bound queries.
    - So the cold bias comes mainly from what follows: windows that look like today were usually followed by ordinary
      days. Nothing in the last 14 days at Delhi tells the coming heatwaves apart (regression to the mean). It is not
      that hot examples are missing.
  - **Reading.**
    - Retrieval adds what the model's inputs lack, and nothing else.
    - Our models' inputs already contain everything Delhi-only analogues could add: the season, the level, all
      Delhi variables and the region.
    - The reference method's key carries no information about the next 5 days' changes in our data.
    - The RS-1e positive control (hourly) tests whether this is about the setting or our code.
- **CORRECTION 2026-12-03 (rounding only; no conclusion changes).** Found by checking the paper draft against
  `step1.json`; three numbers in the RESULT above were corrected in place:
  - the largest |Δ| on B2 and B3 is 0.0012 °C (R0, Tmax, B3), so "|Δ| ≤ 0.001 °C" now reads "|Δ| < 0.002 °C". P3
    (under 0.01 °C) holds either way. RS-2 and RS-7 quote the old "≤ 0.001 °C" in their frozen text;
  - on all queries the oracle analogues rank at the 52nd to 60th percentile (lowest median 52.4), not the 51st;
  - RAFT's WBGT heatwave-day bias starts at 2.8 °C (-2.847; `step1.md` prints -2.85), not 2.9.

**RS-1e: RAFT in its own kind of setting, on our data (a positive control). PRE-REGISTERED 2026-11-11, written while
RS-1 was running and before any of its results were seen.**
- Why: if RAFT gives nothing on our daily task, a sceptic could blame our implementation. RAFT's gains come from
  high-frequency data with daily cycles. A July 2026 study (Cakiroglu et al., arXiv 2609.20193, abstract) finds
  retrieval's benefit depends on the input window relative to the dominant cycle. So the same code is run where those
  conditions hold: hourly temperature with a short window.
- Data: Delhi's hourly 2 m temperature, the 9-cell mean, IST hours (`pipeline.hourly_features.load_cell_hourly`).
  Rows from 2019 on are dropped right after reading and never used. Training 1980-2015, validation 2016-2018 (fold
  f4's years); the settings are chosen on 2014-2015 after fitting on the earlier years.
- Queries: issue times every 6 hours (00, 06, 12 and 18 IST). Training queries are 15,000 issue times drawn at random
  (fixed seed) from 1980-2013 plus every issue time in 2014-2015. Validation queries are every issue time in
  2016-2018.
- Candidates: windows starting every 3 hours that end within 1980-2015. A candidate whose window overlaps the
  query's is excluded.
- Window S = 12 or 96 hours; horizon 48 hours (the next 48 hourly values).
- Bases: **H0**, the S hours minus the last one (RAFT's input normalisation); **H1**, H0 plus sine and cosine of the
  issue hour and of the day of year (the phase given directly).
- Arms: none; RAFT as in RS-1 (Pearson; top m from {1, 5, 10, 20}; softmax(rho / 0.1); periods of 1, 2 and 4 hours,
  keys pooled from the end and values from the start: 48 + 24 + 12 values); RAFT-rand (3 seeds; the same m).
- Model and selection as in RS-1a. Score: RMSE over the 48 hourly values.
- Clusters: year x season of the issue date. There are 9 on validation, so the CIs are fragile and the result is
  descriptive.
- **Predictions (written now):**
  - **P8.** At S = 12 hours, RAFT helps H0 (CI below 0) and beats RAFT-rand.
  - **P9.** RAFT's gain on H0 is at least twice as large at S = 12 as at S = 96. On H1 it is smaller than on H0 at
    the same S.
- Reading: if P8 holds, our RAFT code works where the published conditions hold, and the daily null result is about
  the setting, not the code. If P8 fails, that is reported, and the RS-1 explanation has to lean on RS-1a-d alone.
- Code: `retrieval_study/hourly.py`; outputs `retrieval_study/results/step1e.{md,json}`.
- **RESULT 2026-11-11** (`retrieval_study/results/step1e.md`). 9 clusters, so the CIs are fragile; descriptive.
  RMSE over the next 48 hours.
  - **P8 holds: our RAFT code works where the published conditions hold.**
    - With a 12-hour window, RAFT cuts the error of the window-only model (H0) from 1.978 to 1.833 °C (-0.145, CI
      -0.194 to -0.097; 7%). It beats its random control by 0.106 °C (CI -0.137 to -0.075).
    - Random retrieval also helps a little (-0.039 °C): any past windows add the average shape of the daily cycle,
      which a straight-line model fed 12 hours cannot produce.
  - **P9 holds.**
    - With a 96-hour window, RAFT's gain on H0 is 0.029 °C (CI -0.046 to -0.012), five times smaller. Random retrieval
      adds nothing there.
    - Given the phase directly (H1), RAFT's gain shrinks: from 0.145 to 0.079 °C at 12 hours, and from 0.029 to
      0.019 °C at 96 hours. The sine and cosine of the hour are not the whole daily shape, so part of the gain
      remains.
  - **Reading.**
    - On the same data source, RAFT gives the kind of gain its paper reports when the input window does not contain
      the cycle that repeats. The gain shrinks as the window covers the cycle, and again when the model is told the
      phase.
    - On our daily task, the cycle that matters (the season) is given to the model directly, so there is nothing
      left for RAFT to supply (RS-1a: |Δ| ≤ 0.003 °C).
    - This agrees with Cakiroglu et al. 2026 (arXiv 2609.20193; we read its abstract only): retrieval's benefit
      follows the input window relative to the dominant cycle.

**RS-2 (written after RS-1's results, as its own entry before anything in it runs).** Candidates named now, in no
order. A candidate runs only if RS-1 gives a reason to expect it to help.
- RAFT-style retrieval inside C3-hop.
- A cross-site analogue pool: the 27 upstream points' own histories, to find more examples as hot as Delhi's
  heatwaves.
- Retrieval keyed on the 500 hPa pattern (1980-2018 data exist; Rz).
- Retrieval for forecast ranges: neighbours' past errors.
- A learned similarity.

**RS-2: Screens for retrieval that could help our best model. PRE-REGISTERED 2026-11-11, after RS-1's results and
before any screen was run.**
- **SKIPPED, with RS-1's numbers** (the user allowed skipping unpromising steps):
  - **RAFT-style retrieval inside C3-hop.** RAFT added nothing at any information level (|Δ| ≤ 0.003 °C) and never
    beat its random control. Its add-on to C3-hop was no better than random.
  - **A cross-site analogue pool.** It would fix a shortage of hot examples, and RS-1 found none: 0% of heatwave-day
    values lack an equally hot past future. The failure is that the key cannot pick out the right analogues (oracle
    ranks 51st to 60th percentile). A larger pool does not change that.
  - **A learned similarity on the same inputs.** On B2 and B3 every retrieval added nothing (|Δ| ≤ 0.001 °C). A
    learned key over the same information cannot add information the model does not already use.
- **Run: the two candidates that bring information C3-hop does not see, and retrieval for ranges.**
  - **Rz**, the 500 hPa pattern (the project's own retrieval, `FoldRetriever` mode "synoptic", K = 5, 1980-2018 data).
    - Signal: the mean standardised anomaly of the analogues' next 5 days. Random control: R0-rand, as in the runs.
    - Direct version: the 20 principal-component scores of the same 3-day 500 hPa anomaly fields that Rz matches on.
  - **LW, season-to-date analogues.**
    - Key: the target's standardised anomaly over the last 60 days. Distance: RMS. The m = 10 nearest training
      windows that do not overlap the query.
    - Signal: their mean standardised anomaly over the next 5 days. Random control: 10 random eligible windows (10
      seeds).
    - Direct version: the mean standardised anomaly over days -60 to -46, -45 to -31 and -30 to -15.
  - **KR, retrieval for ranges.** 80% ranges around C3-hop's 10-seed forecast, from its inner-block errors.
    - "knn" uses the 50 inner-block situations most similar to the query (R0's key) and the 10th and 90th
      percentiles of their errors per lead.
    - "global" uses all inner-block errors. "random" uses 50 random inner-block situations (10 seeds).
- **Two screens for Rz and LW, in both families:**
  - **Information screen** (the RS-1 testbed):
    - Arms: B3 alone; B3 + the signal; B3 + its random control; B3 + the direct version.
    - Ridge as in RS-1a; scored on the 4 validation blocks.
    - B3 stands in for what C3-hop sees; C3-hop sees more upstream variables, so this screen is generous.
  - **Relevance screen** (the add-on, `retrieval_study/screens.py`):
    - A ridge maps the signal to C3-hop's error. It is fitted on C3-hop's inner-block forecasts, with its strength
      chosen leave-one-year-out; the random control gets the same strength.
    - RS-1c showed that the add-on's constant shift alone changes the scores. So the decisive comparison is against
      the random control.
- **Pass rule (fixed now):**
  - A signal passes when both of these hold:
    - In the information screen, B3 + signal beats B3 alone and B3 + random, with both CIs below 0, either on all
      days, or on heatwave days without being worse on all days by more than 0.005 °C.
    - In the relevance screen, + signal beats + random, with the CI below 0, on the same stratum.
  - A signal that passes gets an end-to-end C3-hop run, written as its own entry (RS-3) before it runs. If none
    passes, step 2 ends here.
  - KR passes if its interval score (Gneiting & Raftery 2007) on heatwave days is below that of both the global
    ranges and the random-50 ranges (paired cluster jackknife on the mean score, CIs below 0), and its all-days
    interval score is not more than 2% above the global ranges'. Coverage and mean width are reported.
- **Predictions (written now):**
  - **P10.** Rz adds a little information on B3 for WBGT (the earlier screen found about -0.004 °C) and nothing for
    Tmax, and nothing on heatwave days. The direct version adds at least as much as Rz.
  - **P11.** LW adds nothing on B3 (|Δ| < 0.005 °C) in either family.
  - **P12.** KR covers heatwave days better than the global ranges. Whether its interval score is better is open.
- Outputs: `retrieval_study/results/step2.{md,json}`.
- **RESULT 2026-11-11** (`retrieval_study/results/step2.md`).
  - **Rz passes for WBGT and fails for Tmax.**
    - WBGT information screen: -0.011 °C on all days against B3 alone and against its random control (both CIs
      below 0). On heatwave days -0.034 °C (CI includes 0).
    - WBGT relevance screen: it beats the random add-on by 0.012 °C on all days (CI -0.020 to -0.005) and by 0.080 °C
      on heatwave days (CI -0.155 to -0.005).
    - As in RS-1c, every add-on is worse than C3-hop alone on heatwave days (+0.35 °C), because of its constant shift.
    - Tmax: -0.004 °C against B3 (CI includes 0) and no relevance.
  - **The information beats retrieval of it.** The direct version (the 20 PC scores of the 500 hPa fields) helps B3
    far more than Rz does:
    - Tmax: -0.038 °C on all days and -0.120 °C on heatwave days (both CIs below 0);
    - WBGT: -0.046 °C on all days.
    - Retrieval delivers about a quarter of that for WBGT and none of it for Tmax. Rz is worse than the direct
      version by 0.034 °C (Tmax) and 0.036 °C (WBGT) on all days, both CIs above 0.
  - **P10 holds:** a little for WBGT, nothing for Tmax, nothing on heatwave days, and the direct version adds at least
    as much.
  - **P11 holds. LW adds nothing** (|Δ| < 0.005 °C, every CI includes 0), and neither does its direct version.
    Weather beyond the last 14 days is not missing information.
  - **P12 fails, the wrong way. KR's ranges are worse on heatwave days.**
    - They hold the truth less often than the plain ranges: Tmax 70% vs 79%, WBGT 15% vs 41%.
    - The interval score is worse by 1.3 and 8.0 (CIs above 0).
    - The most similar past situations were mostly ordinary days with small errors, so the ranges narrow exactly
      where they should widen. This is the same regression to the mean as for the forecasts.
  - **Reading.**
    - The only retrieval that helps our best model is keyed on information the model lacks: the upper air. It helps
      only on ordinary WBGT days.
    - Giving the model that information directly does more, including on Tmax heatwave days in the linear screen.
    - Retrieval is a weak channel for information, not a source of it.
- **DEVIATION 2026-11-11 (written after the RS-2 result):** RS-3 is not run.
  - The end-to-end run the pass rule calls for, C3-hop + Rz for WBGT, already exists. It is `A2Lr_hw5_C3hop_Rz`,
    trained 2026-10-18 under its own pre-registered rule (`evaluation_v2/rz_gate.md`), with the same retrieval
    (`FoldRetriever` mode "synoptic", K = 5) and the same backbone.
  - Its development result stands in for RS-3:
    - all days -0.023 °C (CI -0.041 to -0.005); against random retrieval -0.020 °C (CI -0.040 to -0.000);
    - heatwave days +0.004 °C (CI -0.120 to +0.128).
  - Training it again would repeat that run. For Tmax, nothing passed.

**RS-4: C3-hop with the 500 hPa pattern as a direct input (not retrieval). PRE-REGISTERED 2026-11-11, after RS-2 and
before any run (user approved).**
- **Why.** RS-2's linear screen found the upper-air information worth more given directly than through retrieval:
  -0.038 °C (Tmax) and -0.046 °C (WBGT) on all days, and -0.120 °C on Tmax heatwave days. This tests it in our best
  model. It is the information principle's next step, not a retrieval method.
- **Model.** C3-hop exactly as frozen (`configs/{A1prime,A2Lr}_hw5_C3hop.json`), trained by the frozen
  `training.train_unified.train_one_seed_graph`.
  - Unchanged: graph, hops, hidden size, learning rate, dropout, hot-day weight 5, early stopping on the last 2
    training years, seeds 0-9.
  - The only change: 10 extra Delhi input channels on each of the 14 input days. They are that day's 500 hPa anomaly
    field scored on its first 10 principal components.
  - The fields come from `retrieval.fold_retrieval.synoptic_daily`: South Asia 10-45° N, 40-100° E, 12 UTC,
    standardised anomalies against the fold's training-year climatology, weighted by sqrt(cos lat).
  - The PCA uses the fold's training days only. Scores are divided by their training-day SD.
- **Runs:** 10 seeds x 4 folds, both families (`{A1prime,A2Lr}_hw5_C3hop_Z500d`). Predictions go in
  `retrieval_study/predictions/`; checkpoints in `retrieval_study/checkpoints/` (not committed).
- **Comparison:**
  - against C3-hop's saved forecasts (same seeds, folds and windows), paired cluster jackknife with 10 seeds each, on
    all days and heatwave days;
  - for WBGT, also against C3-hop + Rz (descriptive).
- **Rule:** the direct input helps if its all-days CI is below 0. Heatwave days are reported with their CI (12
  clusters).
- **Control (conditional):**
  - If it helps, the same run is repeated with each day's 500 hPa scores taken from a random other day (within the
    fold's years, within ±30 days of the same day of year). This rules out "more inputs" as the cause.
  - The direct input must then also beat that control on all days.
- **Predictions:**
  - It helps on all days in both families, but by less than in the linear screen (-0.01 to -0.04 °C), because C3-hop
    already sees 27 upstream points.
  - Heatwave days: no detectable gain for WBGT; open for Tmax.
- **DEVIATION 2026-11-11 (a clarification of the control, written before the control ran and before the main runs
  finished):**
  - Each year's dates take the scores of the same calendar dates in another of the fold's training years. There is
    one random donor year per year, never the year itself, with a fixed seed; 29 February takes 28 February.
  - Why this form of "a random other day": each 14-day sequence stays a coherent upper-air sequence, and the season
    is kept. Only the link to the right day is broken.
  - Code: `retrieval_study/z500_direct.py --control` (`*_Z500shuf`).
  - It runs for a family only if that family's main comparison helps (CI below 0 on all days).
- **RESULT, WBGT, 2026-11-11** (`retrieval_study/results/step4.md`; Tmax still training).
  - **It helps, by more than predicted.** All days: 2.248 -> 2.165 °C (-0.083, CI -0.108 to -0.057; about 4%). The
    prediction was -0.01 to -0.04.
  - The gain appears at every lead: day 1 -0.023, then -0.085, -0.102, -0.110 and -0.085 °C on days 2 to 5.
  - Heatwave days: -0.069 °C (CI -0.208 to +0.071), no detectable gain, as predicted.
  - **Direct input beats retrieval of the same information.** Against C3-hop + Rz (the 500 hPa pattern through
    retrieval, October): -0.059 °C on all days (CI -0.083 to -0.035).
  - The rule says it helps, so the WBGT shuffled-year control was started on 2026-11-11, after this result.
- **RESULT, WBGT control, 2026-11-12** (`retrieval_study/results/step4.md`).
  - **It passes.** Against the shuffled-year control: -0.080 °C on all days (CI -0.108 to -0.052). Heatwave days:
    -0.127 °C (CI -0.257 to +0.003; 14 clusters).
  - The control itself is no better than C3-hop: 2.245 vs 2.248 °C on all days, and the same at every lead. The gain
    comes from the right day's upper air, not from having extra input channels.
  - Bias on heatwave days (descriptive): -2.69 °C (C3-hop), -2.59 °C (with the input), -2.76 °C (the control).
- **RESULT, Tmax, 2026-11-12** (`retrieval_study/results/step4.md`).
  - **It helps.** All days: 2.065 -> 2.008 °C (-0.057, CI -0.091 to -0.024; about 3%).
  - The gain grows with lead: day 1 -0.013, then -0.051, -0.061, -0.081 and -0.066 °C on days 2 to 5.
  - **Heatwave days: 1.827 -> 1.603 °C (-0.224, CI -0.409 to -0.038; about 12%).** The prediction left this open.
    - It rests on 11 year x season clusters, so the CI is fragile. The rule decides on all days only.
    - It is one of many comparisons in this study, so its real test is new data (the 2027 season).
  - Bias on heatwave days (descriptive): the cold bias shrinks from -1.25 to -0.98 °C.
  - The rule says it helps, so the Tmax shuffled-year control was started on 2026-11-12, after this result.
- **RESULT, Tmax control, 2026-11-12** (`retrieval_study/results/step4.md`). The first start was paused overnight
  before any fold was saved; the control then ran once in full, from scratch.
  - **It passes.** Against the shuffled-year control: -0.077 °C on all days (CI -0.112 to -0.042). Heatwave days:
    -0.218 °C (CI -0.402 to -0.034; 11 clusters, so fragile).
  - The control itself is no better than C3-hop: 2.085 vs 2.065 °C on all days (+0.020, CI -0.004 to +0.044) and
    1.821 vs 1.827 °C on heatwave days (CI -0.160 to +0.148). It is 0.01 to 0.03 °C worse at every lead. Extra
    channels that carry the wrong day's upper air add nothing.
  - The same check for WBGT, now in the report (descriptive): -0.003 °C on all days (CI -0.019 to +0.014).
  - Bias on heatwave days (descriptive): -1.25 °C (C3-hop), -0.98 °C (with the input), -1.20 °C (the control). The
    smaller cold bias also needs the right day's upper air.
  - Both families now pass the rule and its control. RS-4 is complete.
- **Predictions checked:**
  - "It helps on all days in both families": held.
  - "By less than in the linear screen": failed in both families. The network gains more than the straight-line screen
    did: Tmax -0.057 vs -0.038 °C, WBGT -0.083 vs -0.046 °C.
  - "No detectable heatwave-day gain for WBGT": held. Tmax, left open: a gain, with the caveats above.

**RS-5: retrieval keyed on a global model's forecast, an analogue ensemble (Tmax only). PRE-REGISTERED 2026-11-11, after
RS-2 and before any forecast value was downloaded (user approved).**
- **Why.** This is the textbook case where retrieval works in weather forecasting (the analogue ensemble, Delle Monache
  et al. 2013). Its key is a numerical forecast, which carries information about the future that past observations do
  not. By RS-1's principle it should work here, unlike same-site analogues.
- **Data:**
  - ECMWF IFS HRES operational forecasts from WeatherBench 2
    (`datasets/hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr`, 1.5°), 2 m temperature only. The
    store has no surface humidity or radiation, so there is no WBGT.
  - Runs started 12 UTC on q - 1 (the GraphCast yardstick's timing), 2016-01-01 12 UTC to 2018-12-26 12 UTC. Lead
    hours 12 to 126, every 6 hours.
  - About 3,300 chunks (~2 GB), streamed. Only the Delhi-box means are kept, in
    `retrieval_study/data/hres_2016_2018_delhi_t2m.parquet` (committed).
  - Nothing from 2019 on is downloaded.
- **Box:** the area-weighted mean over the 1.5° cells overlapping the 9-cell Delhi box
  (`evaluation.graphcast_yardstick.overlap_weights`).
- **Queries:** fold f4's validation windows with query dates 2016-01-02 to 2018-12-27 (2016-01-01 has no 12 UTC run
  the day before), leads 1-5.
- **Key:** the four 6-hourly HRES values (00, 06, 12 and 18 UTC) on the target day, standardised per lead over the
  archive.
- **Archive, leave-one-year-out:** the same lead's forecasts for target days in the other two years, within ±45 days
  of the same day of year. Each member's value is the ERA5 9-cell Tmax of its target day.
- **Forecast:** the mean value of the K = 20 nearest members (Euclidean). Random control: 20 random archive members (10
  seeds).
- **Compared with, on the same rows:**
  - C3-hop (10-seed ensemble mean, fold f4);
  - HRES's own daily maximum after the yardstick's per-month correction (fitted on ERA5 1980-2015);
  - the random control.
- **Diagnostic:** the key-value Spearman correlation of the forecast key, as in RS-1d.
- **Statistics:** paired cluster jackknife over year x season clusters. There are 9 on all days (fragile) and at most 3
  on heatwave days (no CI; descriptive). This is one fold and 3 years, so RS-5 is descriptive.
- **Predictions:**
  - The analogue ensemble beats C3-hop and its random control on all days (CIs below 0).
  - Its key-value correlation is far above RS-1's 0.02-0.08.
  - On heatwave days it is less cold than C3-hop (descriptive).
  - Against corrected HRES: open.
- **RESULT 2026-11-11** (`retrieval_study/results/step5.md`; extract SHA-256
  14a98de55ee84ef2c7d9b6f600a3840384df1b92b4544a7392a570bed1109024). Descriptive: one fold, 3 years, 9 clusters on
  all days and 3 on heatwave days.
  - **Retrieval works when its key carries forecast information.**
    - The analogue ensemble cuts the error from C3-hop's 1.971 to 1.465 °C on all days (-0.506, CI -0.819 to -0.192;
      26%). It wins at every lead: day 1 1.22 vs 1.36 °C, day 5 1.66 vs 2.31 °C.
    - It beats its random control by 1.19 °C (CI -1.50 to -0.88).
    - Heatwave days: 1.54 vs 2.02 °C (no CI), and less cold (bias -1.27 vs -1.57 °C).
  - **The information comes from the forecast, not from the retrieval.**
    - Against HRES's own corrected daily maximum: -0.124 °C on all days (CI -0.297 to +0.049, includes 0), and
      slightly worse on heatwave days (1.54 vs 1.44 °C, no CI).
    - What the retrieval adds is mainly a bias correction (bias +0.04 vs -0.65 °C).
  - **The key-value prediction fails as written.** The forecast key's key-value correlation is 0.16 (day 1) to 0.09
    (day 5): above the past-based keys' 0.02-0.08, but not far above. Yet this key works.
    - So the pairwise correlation is a coarse measure of a key's usefulness.
    - RS-1's explanation rests on the information ladder, the positive control and the oracle ranks. This correlation
      is supporting evidence only.
  - **The other predictions hold:** it beats C3-hop and its random control on all days, and it is less cold on heatwave
    days. Against corrected HRES it ties.
  - **Reading.** The retrieval machinery that adds nothing with Delhi's past as the key gives a 26% gain when the key
    is a numerical forecast: the information principle again. The gain belongs to the forecast; retrieval is a way to
    correct it.

**RS-6: the upper-air input on 2019-2021 (post-test, descriptive). PRE-REGISTERED 2026-11-24 (user approved; drafted
2026-11-21): nothing has run.**
- **Why.** RS-4 found that the direct 500 hPa input helps C3-hop on the development years: -0.083 °C (WBGT) and
  -0.057 °C (Tmax) on all days, -0.224 °C on Tmax heatwave days. The journal plan (2026-11-20) asks whether that holds
  on later years. The 500 hPa fields exist for 2019-2021 (`data/external/era5_z500_southasia_2019_2021.parquet`,
  downloaded for the Rz side-check in October). Later years need a new download and are not part of this entry.
- **Status.** A look at the test years, so post-test and descriptive, as "Common to every entry" requires. C3-hop's
  test results are already known, and the upper-air model was designed after them. Nothing here changes H1-H4 or a
  frozen model.
- **Model.** RS-4's model unchanged (`retrieval_study/z500_direct.py`): C3-hop as frozen plus 10 daily 500 hPa
  principal-component scores as extra Delhi channels on the 14 input days. The PCA and the scaling use the fold's
  training days (1980-2018).
- **Fold.** `test2021` (`training.folds.TEST_FOLDS`): fit 1980-2016, early stopping on 2017-2018, forecasts for the
  windows from 2019-01-01 whose 5 days end by 2021-12-31. Reading these years goes through
  `training.test_lock.require()`, which refuses unless the locked folders are unchanged since the tag `test-lock`.
- **Runs.** 10 seeds, both families (`{A1prime,A2Lr}_hw5_C3hop_Z500d`, fold `test2021`). Predictions go to
  `retrieval_study/predictions/<run>/test2021.parquet`; checkpoints are not committed.
- **Comparison.**
  - Against C3-hop's committed test forecasts (`predictions_test/{A1prime,A2Lr}_hw5_C3hop/test.parquet`) on the same
    windows: same training years, same seeds. Paired cluster jackknife, all days and heatwave days.
  - For WBGT, also against the Rz side-check (`predictions_test/A2Lr_hw5_C3hop_Rz/test2021.parquet`), as in RS-4.
  - Bias (forecast minus truth) on all days and heatwave days, descriptive.
  - The shuffled-year control is not repeated: RS-4 settled that question on 36 clusters, and 9 more would add little.
- **Reading rule (fixed now).** Three years give about 9 year x season clusters on all days and about 3 on heatwave
  days (as in RS-5).
  - All days: "consistent with RS-4" if the difference is below 0 in a family. Its 95% CI is reported and called
    fragile (fewer than 10 clusters). A difference above 0 is reported as a failure to replicate.
  - Heatwave days: no CI below 5 clusters, and no conclusion.
- **Predictions (written now).**
  - P13. All days: below 0 in both families.
  - P14. Smaller than in development in both families (between -0.083 and 0 °C for WBGT, between -0.057 and 0 °C for
    Tmax): a gain measured on the years that chose a method usually shrinks on new years.
  - No prediction for heatwave days.
- Outputs: `retrieval_study/results/step6.{md,json}`. Code: `retrieval_study/z500_direct.py` gains a `--fold test2021`
  option for the same training and a step 6 report, with tests.
- **DEVIATION 2026-11-24 (a clarification of the command; no design change):** the option is the existing `--folds`
  argument given `test2021` (`--fold test2021` works too, as an abbreviation), plus `--step6-report` (commit 34a0b6c).
- **RESULT 2026-11-24** (`retrieval_study/results/step6.md`; post-test, descriptive). 10 seeds, 1092 windows x 5
  leads per family.
  - All days, against C3-hop on the same windows (9 clusters each, so fragile):
    - WBGT -0.089 °C [-0.158, -0.020];
    - Tmax -0.083 °C [-0.158, -0.008].
    - Consistent with RS-4 in both families.
  - P13 (all days below 0 in both families) held.
  - P14 (smaller than in development) failed: the gain did not shrink. WBGT -0.089 vs RS-4's -0.083; Tmax -0.083 vs
    -0.057.
  - Heatwave days, no conclusion:
    - Tmax -0.389 °C (3 clusters, no CI);
    - WBGT -0.161 °C [-0.717, +0.395] (5 clusters).
  - WBGT against the Rz side-check: -0.085 °C [-0.137, -0.032] on all days.
  - Descriptive:
    - lower error at every lead in both families;
    - the heatwave-day cold bias is slightly smaller: Tmax -1.86 -> -1.50 °C, WBGT -2.67 -> -2.53 °C.
  - **Reading.** On years not used to design it, the direct upper-air input keeps its all-day gain, about 4% in both
    families.
    - It stays descriptive: the one-time test used these years, and 9 clusters make the CIs fragile.
    - Only new years could confirm it: the 2027 season, or 2022-2026 with fresh 500 hPa data.

**RS-7: a learned retrieval key (a trained dense retriever). DRAFT 2026-11-29: nothing has run. It becomes
PRE-REGISTERED when committed and pushed with the user's OK.**
- **Why.**
  - The mentor (2026-11-29) asked for the retrieval techniques behind the paper. The standard one we have not tried is a
    learned retriever: a key trained so that past windows with similar futures lie close together (dense retrieval,
    Karpukhin et al. 2020).
  - RS-2 skipped it with an argument, not a measurement. On B2 and B3 every retrieval added nothing (|Δ| ≤ 0.001 °C),
    and a key learned over the same information cannot add information the model does not already use. This entry
    measures that.
- **Testbed.** RS-1a unchanged:
  - the ridge, the bases B0-B3, both families;
  - the 4 development folds (validation 2007-2018), with the stop block (the last 2 training years) for selection;
  - RS-1's statistics.
  - Nothing from 2019 on is read.
- **The key.**
  - **Encoder:** a small network. Its input is the window's B3 inputs, standardised on the encoder's training rows. It
    has one hidden layer of 64 units (ReLU) and outputs 16 numbers, scaled to unit length. The similarity of two
    windows is the dot product of their outputs (cosine).
  - **What it is trained to find:** each training window's 5 oracle candidates, as in RS-1d (ii). These are the
    eligible windows whose actual 5-day changes (future minus the last input value) are closest by RMSE. Eligible
    means RS-1's rule: no candidate whose 19-day window overlaps the query's.
  - **Loss:** InfoNCE with in-batch negatives, as in DPR. Batches hold 256 windows, each paired with one of its 5 oracle
    candidates drawn at random; temperature 0.1; Adam, learning rate 0.001; fixed seeds.
  - **Early stopping:** on the InfoNCE loss of the last 2 of the encoder's own training years; at most 50 epochs,
    patience 5.
- **No window is retrieved with an encoder that saw it (cross-fitting).**
  - The fold's training years are split into 3 groups by year (year mod 3). Encoder g is trained on the other two
    groups' windows, with their oracle candidates found among those windows.
  - A training window's retrieval uses its own group's encoder, which never trained on it. A validation window uses
    the encoder of its year's group; validation years are never in any encoder's training.
- **The arm RL** (added to each base, like RAFT):
  - the m most similar eligible training windows under the learned key, with m from {1, 5, 10, 20};
  - weights softmax(similarity / 0.1) over the m;
  - the value: the weighted mean of their 5-day changes (5 numbers).
  - m and the ridge strength are chosen together on the stop block, as for RAFT.
- **Random control RL-rand:** m random eligible training windows with equal weights, with RL's chosen m; 10 seeds.
- **Comparisons:** RL against none, and RL against RL-rand, per base and family. Paired cluster jackknife, on all days
  and heatwave days.
- **Diagnostics,** on validation queries, as RS-1d (i) and (ii): the key-value Spearman correlation, and the oracle
  analogues' median percentile rank under the learned key. They are set beside R0's and RAFT's from step 1.
- **Predictions (written now):**
  - **P15.** The learned key ranks the oracle analogues above the 60th percentile in both families, higher than R0's
    and RAFT's keys did (51st-60th): it is trained to find them.
  - **P16.** On B2 and B3, RL adds nothing on all days. Its change against none is smaller than 0.01 °C in size, and it
    does not beat RL-rand with a CI below 0, in either family.
  - **P17.** On B0, RL helps on all days (CI below 0) and beats RL-rand, as R0 did: the key carries the season and the
    level that the base lacks.
- **Reading rule. P16 decides.**
  - If P16 holds in both families, RS-2's argument is measured, not just argued. A key learned on the inputs finds
    better-matching windows, but their futures add nothing the model does not already use.
  - If RL beats both none and RL-rand with CIs below 0 on B2 or B3 in a family, the argument is wrong for learned keys.
    That is reported, and a test inside C3-hop is written as its own entry before it runs.
  - Heatwave days (12 clusters) are reported, with no rule.
- **Code and outputs:**
  - `retrieval_study/learned_key.py`, new; it imports the testbed unchanged.
  - Tests in `tests/test_retrieval_study_learned_key.py`, on synthetic data: the cross-fitting, the oracle candidates
    and the arm's eligibility.
  - Results in `retrieval_study/results/step7.{md,json}`.
  - PyTorch, already a project dependency; CPU only; no new dependency.
- **RESULT 2026-11-29** (`retrieval_study/results/step7.{md,json}`; code `retrieval_study/learned_key.py`, 5 tests).
  The 4 development folds, both families: 36 clusters on all days, 11-14 on heatwave days.
  - **P15 held: the learned key finds windows whose futures match.**
    - It ranks the oracle windows at the 72nd (Tmax) and 76th (WBGT) percentile (median), against the 52nd-60th for
      RAFT's and R0's keys.
    - Its key-value Spearman correlation is 0.30 (Tmax) and 0.48 (WBGT), against 0.02-0.08.
  - **P16, the deciding prediction, failed in both families.** On B2 and B3, RL beats both no retrieval and RL-rand,
    with CIs below 0 (all days):
    - B2: Tmax -0.060 [-0.081, -0.039], WBGT -0.075 [-0.093, -0.057];
    - B3: Tmax -0.014 [-0.021, -0.007], WBGT -0.005 [-0.010, -0.000].
    - Heatwave days on B3 show no gain: Tmax -0.033 [-0.091, +0.025], WBGT -0.013 [-0.040, +0.014].
  - **P17 held.** On B0: Tmax -0.298 [-0.342, -0.253], WBGT -0.320 [-0.356, -0.285], both also beating RL-rand.
  - **Checks:**
    - RL-rand changes nothing: +0.0003 to +0.0004 °C on every base.
    - The encoders stopped after 18-50 epochs.
    - RL chose m = 20 on B0-B2 in every fold.
  - **Reading.**
    - RS-2's argument fails as written. A key learned on the same inputs finds windows whose futures match, and their
      futures improve the ridge even when it sees everything (B3).
    - The gain shrinks as the ridge is given more: from B2 to B3, -0.060 to -0.014 (Tmax) and -0.075 to -0.005 (WBGT).
    - **One explanation, not tested here:** the learned key, averaged over the 20 nearest windows, is a nonlinear
      function of the inputs, which a straight-line model cannot build. A network that sees the same inputs may
      already have it.
    - By the reading rule, a test inside C3-hop is written as its own entry before it runs.

**RS-8: the learned key with C3-hop (a screen, then training). DRAFT 2026-11-29: nothing has run. It becomes
PRE-REGISTERED when committed and pushed with the user's OK.**
- **Why.**
  - RS-7's deciding prediction (P16) failed: the learned key improves the ridge even with every input (B3: Tmax
    -0.014, WBGT -0.005 °C).
  - By RS-7's reading rule, a test inside C3-hop is written before it runs.
  - The likely mechanism, a nonlinear function of the inputs, predicts that C3-hop, a network, already has it.
- **The key:** RS-7's, rebuilt identically (`retrieval_study/learned_key.py`: same encoders, seeds and cross-fitting).
  The value is the softmax-weighted mean 5-day change of the m = 20 most similar eligible training windows. m is fixed
  now at RS-7's choice on B0-B2 in every fold; it is not chosen again.
- **Stage 1, a relevance screen** (as RS-2, decided against a random add-on; no network is trained):
  - For C3-hop of each family (the 10-seed ensemble mean), a ridge maps the 5 RL values to C3-hop's error (truth minus
    forecast).
  - It is fitted on C3-hop's saved forecasts for the last 2 training years (`predictions_v2/inner/`), which C3-hop
    never trained on. Its strength is chosen leave-one-year-out within those 2 years, as in RS-1c.
  - The random control uses RL-rand values (m random eligible windows, equal weights, 10 seeds) with the same
    strength.
  - **Pass, per family:** + RL beats + RL-rand on all days with the CI below 0 (paired cluster jackknife, the 4
    validation blocks pooled). + RL against C3-hop alone is reported beside it: RS-1c showed that an add-on's constant
    shift changes the scores by itself.
- **Stage 2, only for a family that passes stage 1: C3-hop trained with the learned key.**
  - C3-hop exactly as frozen (`configs/{A1prime,A2Lr}_hw5_C3hop.json`), trained by the frozen
    `training.train_unified.train_one_seed_graph`.
  - The one change: 5 extra Delhi input channels, the window's 5 RL values, repeated on each of the 14 input days.
    They are appended to the arrays as RS-4 appended its 500 hPa channels, so no frozen file changes.
  - Training windows get their values from the cross-fitted encoders, so no window's own future reaches its input.
  - Runs: 10 seeds x 4 folds (`{A1prime,A2Lr}_hw5_C3hop_RL`). Predictions go to `retrieval_study/predictions/`;
    checkpoints are not committed.
  - **Rule:** it helps if its all-days CI against C3-hop's saved forecasts (same seeds, folds and windows) is below 0.
  - **Control,** only if it helps (as RS-4): the same run with RL-rand values, one random draw per seed. The learned key
    must also beat that control on all days.
- **Predictions (written now):**
  - **P18.** Stage 1 fails in both families: + RL does not beat + RL-rand with a CI below 0. C3-hop already computes
    what the learned key adds to a straight-line model.
  - **P19.** If stage 2 runs, its all-days gain is smaller than RS-7's on B3: below 0.014 °C (Tmax) and 0.005 °C (WBGT)
    in size.
  - Heatwave days (11-14 clusters) are reported, with no rule.
- **Reading rule.**
  - If stage 1 fails in both families, the learned key adds nothing to our best model. For the paper: a learned key
    fixes the search, but the network already has what the search finds.
  - If stage 2 helps and passes its control, the learned key is a second working retrieval for C3-hop. It is reported
    as exploratory: development folds, not the locked test.
- **Code and outputs:**
  - `retrieval_study/learned_key.py` gains a stage 1 mode (`--screen`) and a stage 2 mode (`--train`), with tests on
    synthetic data.
  - Results go to `retrieval_study/results/step8.{md,json}`.
  - Nothing under the locked folders changes, and there is no new dependency.
  - Time: stage 1 about 20 minutes; stage 2 about 4 hours of CPU per family (ten C3-hop runs took about an hour).
- **RESULT 2026-11-29, stage 1** (`retrieval_study/results/step8.{md,json}`; code `retrieval_study/learned_key.py`
  `--screen`, 6 tests). It ran after the entry was committed and pushed (8b4d950). The 4 development folds, both
  families: 36 clusters on all days, 11 (Tmax) and 14 (WBGT) on heatwave days.
  - **Tmax passes, by the smallest margin.** + RL beats + RL-rand on all days: -0.0024 °C [-0.0046, -0.0001],
    p = 0.043, about 0.1% of C3-hop's error. Against C3-hop alone: -0.007 [-0.025, +0.012].
  - **WBGT fails.** + RL against + RL-rand: -0.0008 [-0.0027, +0.0011]. Against C3-hop alone: -0.028 [-0.062, +0.006],
    the same as the random add-on's -0.027.
  - **P18 failed:** it predicted that both families fail.
  - Heatwave days (no rule):
    - both add-ons, real and random, raise the error, as in RS-1c: Tmax +0.138 and +0.134 °C, WBGT +0.440 and
      +0.431 °C (CIs above 0);
    - + RL against + RL-rand: Tmax +0.003 [-0.011, +0.018], WBGT +0.009 [-0.001, +0.019].
  - **Check:** the rebuilt key reproduces RS-7 exactly: the same m and stop-block error on B3 in all 4 folds of both
    families.
  - **Reading.**
    - By the rule, stage 2 is due for Tmax and does not run for WBGT.
    - The Tmax pass is as small as a pass can be. The CI ends at -0.0001, and a correction for testing two families
      (not part of the rule) would remove it: Holm needs p below 0.025.
    - For scale: Rz passed its screen for WBGT by 0.012 °C (RS-2), five times this, and gained 0.023 °C inside C3-hop
      (the RS-3 deviation).
    - P19 predicts that a stage 2 gain, if any, is below 0.014 °C.
- **CLARIFICATION 2026-11-30 (two details the entry left open; no design change).** Written after stage 2 for Tmax
  had started, with one seed's validation RMSE seen in the log (f1, seed 0: 2.054; C3-hop's seeds span 2.017-2.177 on
  f1).
  - The 5 values are standardised with the training windows' mean and SD before they are appended. C3-hop's inputs
    are z-scores, and RS-4 scaled its 500 hPa scores the same way.
  - The control's random draw for network seed s is RL-rand draw s, the draws RS-7 and stage 1 used.
  - Before training, each fold rebuilds the key and repeats stage 1's reproduction check; the run stops if it fails.
- **RESULT 2026-12-01, stage 2 for Tmax** (`retrieval_study/results/step8.{md,json}`; code `retrieval_study/learned_key.py`
  `--train`, 8 tests; predictions `retrieval_study/predictions/A1prime_hw5_C3hop_RL/`). 40 networks (10 seeds x 4
  folds) in about 4.3 hours. Every fold rebuilt the key and passed the reproduction check, and every seed trained to a
  finite loss.
  - **It does not help.** All days against C3-hop's saved forecasts: 2.065 -> 2.071 °C, +0.006 [-0.017, +0.028],
    p = 0.62, 36 clusters.
  - The RL-rand control is not needed (the rule runs it only if the key helps), so it was not run.
  - **P19 held:** there is no gain, so it is below RS-7's 0.014 °C.
  - By lead: within 0.015 °C of C3-hop at every lead (lead 1: 1.453 against 1.443; lead 5: 2.447 against 2.433).
  - Heatwave days (no rule; 11 clusters): 1.827 -> 1.764, -0.063 [-0.216, +0.091], p = 0.38. The forecasts are a
    little less cold on those days (mean error -1.25 -> -1.18 °C), but the CI is wide and spans 0: not evidence of a
    gain.
  - **Reading.**
    - The reading rule names two outcomes and this is neither exactly: Tmax passed the screen, but training with the
      key did not help. The nearest is the first: the learned key adds nothing to our best model, in either family
      (WBGT failed the screen).
    - For the paper: a learned key fixes the search (RS-7: it ranks the matching windows higher and improves the
      ridge), but C3-hop already has what the search finds.
    - Stage 1's Tmax pass was the smallest possible (p = 0.043); stage 2 is the stronger test, and it found nothing.
    - RS-8 is complete; nothing further runs under it.

**RS-9: retrieval 2-3 weeks ahead (the longer-lead prediction). DRAFT 2026-12-01: nothing has run. It becomes
PRE-REGISTERED when committed and pushed with the user's OK.**
- **Why.**
  - The study's finding so far: retrieval helps only when the retrieved examples carry information the model's inputs
    lack. GNA (Uhse 2026, arXiv 2609.36281) states a similar principle on benchmark data (retrieval helps most where
    the lookback says least) and reports gains that grow with the horizon on some datasets.
  - The journal plan (Claude Docs, "Research Positioning and Journal Plan", innovation 3) asks for this prediction to
    be written down before it is tested: weekly-mean anomalies 2-3 weeks ahead, against climatology, damped persistence
    and a "Ratnam-style" baseline. Its heading says 1-2 weeks and its text 2-3 weeks; this entry uses weeks 2 and 3,
    with week 1 as the short-lead reference.
  - Two or three weeks ahead the 14 input days say little, and what is predictable is slow: the large-scale
    circulation and the season so far. The principle then separates two kinds of key: one built from the inputs, which
    still carries nothing new, and one built from slow information the inputs lack.
- **Targets:** the weekly mean of the target (Tmax; WBGT, physical) over days 1-7 (week 1), 8-14 (week 2) and 15-21
  (week 3) after the last input day. Scored as RMSE in °C, which is the same for anomalies. Climatology is the weekly
  mean of the fold's training-year day-of-year climatology.
- **Setup:** RS-1's ridge testbed (`retrieval_study/testbed.py`); no network is trained.
  - Windows: the testbed's, kept only when all 21 forecast days stay inside their block (training windows end by the
    training end, validation windows by the block end). Development folds only: nothing from 2019 on is read.
  - The ridge predicts the three weekly means minus the last input value. Its strength (and RAFT's m) is chosen on the
    fold's last 2 training years, then it is refitted on all training windows, as in RS-1.
  - Overlap rule for every key: a candidate is eligible only if its input and forecast days do not overlap the
    query's (14 + 21 = 35 days; LW 60 + 21 = 81). Validation queries meet this by construction.
- **Baselines:**
  - climatology;
  - damped persistence: the mean anomaly of the last 7 input days times one factor per week, fitted on the fold's
    training windows;
  - "Ratnam-style": a ridge on the season (B1's terms) and the 500 hPa pattern of the last 3 input days (10 PCs per
    day, as RS-4). Ratnam et al. (2016) tie Indian heatwaves to the upper-level circulation. The plan names this
    baseline without defining it, so this definition is ours.
- **Information levels (bases):** B0-B3 as in RS-1 (own history; + season; + all Delhi inputs; + region), and a new
  **B4 = B3 + the slow information given directly**: the 500 hPa PCs of the last 3 input days and the standardised
  anomaly of the last 60 days.
- **Keys (arms),** each with a random control (as many random eligible windows, equal weights, 10 seeds):
  - RAFT: the shape of the last 14 days, as in RS-1 (built from the inputs);
  - Rz: the 500 hPa pattern of the last 3 input days, as in the Rz entry (K = 5, cosine);
  - LW: the last 60 days' standardised anomaly, as in RS-2 (m = 10, RMS distance).
  - Values: the analogues' weekly means (RAFT: minus the query's last value; Rz and LW: standardised anomalies).
- **Rule:** a key helps at a base when it beats both the base alone and its random control on all days, weeks 2 and 3
  pooled, with the CI below 0 (paired cluster jackknife, the 4 validation blocks pooled, clusters = year x season of
  the query date: 36).
- **Predictions (written now):**
  - **P20. The horizon alone creates no gain:** RAFT does not help at B1, B2 or B3, in either family. There is no
    correction for these 6 tests, so a single narrow pass would be weak evidence; it is reported with its p-value.
  - **P21. The slow information exists:** B4 beats B3 on all days (weeks 2 and 3 pooled, CI below 0) in at least one
    family.
  - **P22. Retrieval delivers it only where it is missing:** Rz helps at B3 in at least one family, and at B4 in
    neither.
  - **P23. The direct route is at least as good:** B1 + Rz does not beat the Ratnam-style baseline (CI not below 0),
    in either family.
  - **P24. Little is predictable at week 3:** no model's week-3 RMSE is more than 10% below climatology's, in either
    family.
  - LW has no prediction (exploratory; it gave nothing at 1-5 days).
  - Reported with no rule: week 1, each week alone, and the hot season (Mar 15-Jul 31, 12 clusters). GNA's "gains
    grow with the horizon" is read from week 1 to week 3, descriptively.
- **Reading rule.**
  - P20-P22 hold: the principle predicts where retrieval helps at longer leads, and the horizon alone does not. This
    is the paper's test of the principle outside the setting it was found in.
  - P20 fails: a key built from the inputs helps at 2-3 weeks, as GNA's horizon finding suggests and against our
    principle as stated. Reported as such.
  - P21 fails: there is no slow information to deliver in this form, so P22 cannot test the principle (reported,
    not read).
  - P21 holds but Rz does not help at B3: retrieval is a weak channel for information that exists, as RS-4 found at
    1-5 days.
- **Code and outputs:**
  - `retrieval_study/long_lead.py` (new; reuses the testbed, RAFT, the Rz key and LW), with tests on synthetic data.
  - Results go to `retrieval_study/results/step9.{md,json}`.
  - Nothing under the locked folders changes, there is no new dependency, and nothing is downloaded (the 500 hPa data
    for 1980-2018 are on disk).
  - Time: well under an hour.
- **CLARIFICATION 2026-12-01 (written with the code, before any RS-9 number was computed; no design change).**
  - RAFT's values are RS-1's, as "as in RS-1" says: each analogue's weekly means minus that analogue's own last input
    value (RAFT's offset). "Minus the query's last value" in the Values line was a slip; it is R0's form in RS-1.
  - RAFT keeps its three key periods (1, 2 and 4 days). The values are already weekly, so nothing is pooled: 3 values
    per period, 9 in all. Its random control draws its windows independently for each period, so it has as many.
  - "B1's terms" in the Ratnam-style baseline means all of B1's inputs (the last 14 days and the season). So P23
    compares retrieval and direct use of the 500 hPa pattern on the same base.
  - Every key uses the overlap rule alone. The Rz entry's episode and spacing rules are not applied, as for RAFT and
    LW; the key itself (20 PCs of the last 3 days' fields, cosine, K = 5) is the Rz entry's.
  - Every window needs the 60 days before its first forecast day (for LW and B4), so the first weeks of 1980 drop out
    of the training windows. Each validation window is scored once, with clusters by its query date.
- **RESULT 2026-12-01** (`retrieval_study/results/step9.{md,json}`, per family `step9_{Tmax,WBGT}.json`; code
  `retrieval_study/long_lead.py`, 6 tests). It ran after the entry was committed and pushed (ea49d9b) and after the
  CLARIFICATION. 4 development folds, both families, 36 clusters; about 15 minutes per family.
  - **P20 held: the horizon alone creates no gain.** RAFT helps at none of B1-B3 in either family (at B3 against its
    random control: Tmax +0.002, WBGT +0.000 °C, CIs include 0). Week by week, no key's gain against its random
    control grows from week 1 to week 3 (descriptive).
  - **P21 held, in Tmax only and narrowly:** B4 beats B3 by -0.031 [-0.059, -0.002], p = 0.037. WBGT: -0.009
    [-0.026, +0.009].
  - **P22 failed:** Rz helps at B3 in neither family (against B3 alone: Tmax -0.001 [-0.004, +0.002], WBGT -0.001
    [-0.003, +0.002]), nor at B4.
  - **P23 held, and the direct route is better:** B1 + Rz against the Ratnam-style baseline: Tmax +0.025 [-0.002,
    +0.052], WBGT +0.051 [+0.027, +0.076].
  - **P24 held: little is predictable at week 3.** The best week-3 RMSE is 1.9% below climatology's in Tmax (the
    Ratnam-style baseline) and 5.1% in WBGT (B2).
  - Weeks 2-3 against climatology (Tmax 2.024, WBGT 1.602 °C): damped persistence -0.046 [-0.085, -0.007] and -0.013
    [-0.025, -0.001]; the Ratnam-style baseline -0.071 [-0.138, -0.005] and -0.068 [-0.109, -0.027]. The
    Ratnam-style baseline is the best Tmax model at weeks 2-3 (1.953 °C). B1-B4 are not clearly better than
    climatology in Tmax; in WBGT B2-B4 are (B2 -0.091 [-0.156, -0.026]).
  - Retrieval helps only B0, the base without the season: Rz in both families (against B0: Tmax -0.034, WBGT -0.013;
    both CIs below 0, and the same against its random control) and LW in Tmax (-0.196). LW (exploratory) helps
    nowhere else.
  - **Reading.**
    - The reading rule's case "P21 holds but Rz does not help at B3" applies: retrieval is a weak channel for
      information that exists, as RS-4 found at 1-5 days. The slow information helps Tmax at 2-3 weeks when given
      directly (B4; the Ratnam-style baseline), and retrieval on the same 500 hPa pattern delivers none of it once the
      model knows the season.
    - A longer horizon does not by itself create a retrieval gain (P20), against a naive reading of GNA's horizon
      finding.
    - As at 1-5 days (RS-1), retrieval helps only the model that lacks the information (here, the season).
    - Caveats: P21 rests on one family and a narrow CI, and every model's skill at weeks 2-3 is small (at most 6%
      below climatology).
- **CORRECTION 2026-12-03 (rounding only).** The WBGT interval for B4 against B3 in P21's line is [-0.026, +0.009]:
  its low end is -0.02650 (printed -0.0265 in `step9.md`), so it was corrected in place. e0a18fe fixed the Tmax
  interval in the same sentence.
