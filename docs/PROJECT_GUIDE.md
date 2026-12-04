# Project Guide: Retrieval-Augmented Heatwave Forecasting for Delhi

> **Living document.** Read this first. It explains the whole project in plain language:
> what we build, how every part works, what the results are so far, and what comes next.
> It is updated whenever a result, a design decision or the plan changes. See the change
> log at the end. Short forms are explained in [`GLOSSARY.md`](GLOSSARY.md); the original
> plan is in [`PLAN_REVIEW_v5.md`](PLAN_REVIEW_v5.md) (historical).
>
> **Last updated:** 2026-12-04 (the lead paper drafted and moved to Overleaf, §12). Earlier: steps 7–9 of the
> retrieval study and the blend with ECMWF's forecasts (2026-11-29 to 2026-12-01).

## Final state at a glance (2026-10-25)

- **Final model:** C3-hop, a graph network over Delhi and 27 upstream points, with fixed distance rings (not wind
  edges). Controls: the Delhi-only LSTM and two ridge regressions. Tested once on 2019-01-01 to 2026-09-06.
- **Confirmed:** H1 (beats the Delhi-only LSTM on WBGT all days, −0.13 °C) and H3 (beats the hot-day-weighted ridge
  on WBGT heatwave days, −0.72 °C, mostly a smaller cold bias; that ridge sees fewer inputs).
- **Not confirmed:** H2 (heatwave days vs the LSTM, −0.08 °C; the test could detect ~0.25 °C, so the development gain
  did not reproduce) and H4 (retrieval on the LSTM, −0.04 °C, Holm p 0.066).
- **Ties:** C3-hop ties the plain ridge on all days; the graph without edges (C2) ties C3-hop, so no claim that the
  graph structure helps.
- **Heatwave days are the weak spot:** all models forecast them too cold; the 80% ranges hold the truth only 29%
  (WBGT) and 54% (Tmax) of the time there, and a yes/no WBGT warning catches about 9% of heatwave days. A warning
  on the probability, at a level set on 2007–2018, catches about 47% (vs 6% when counting isolated hot days too), at
  the cost of about 4 false alarms in 5.
- **Retrieval** was never adopted: no variant beat its random control on heatwave days. **Why** (retrieval study,
  2026-11-11, §9.2): retrieval only helps when it brings information the model's inputs lack, and our models already
  have everything Delhi's own past could add. On heatwave days the analogues regress to the mean. The upper-air
  pattern, which the models lacked, helps when given directly (2007–2018: 3–4% on all days; Tmax heatwave days 12%,
  still to be confirmed on new data).
- **Known issues** in the frozen code and protocol: [`KNOWN_DEVIATIONS.md`](KNOWN_DEVIATIONS.md).
- §8 and §9 below record the work **as it happened**, week by week; text there written in the future tense is
  historical. The current results are §9.0 and the README.

---

## 1. The project in one paragraph

We forecast **heat stress in Delhi for the next 5 days**, using the previous 14 days of
weather. The twist is **retrieval**: before forecasting, the model looks up similar
situations from the past ("analogues": 14-day stretches of weather that looked like
today) and sees what happened after them. The question is whether this helps, especially
on heatwave days. The project then grows in two directions:
- a better forecaster, using a graph model over upstream regions and/or physics built
  into the model;
- an **advisory generator**, which turns the forecast into a risk level and a short
  advisory that may only recommend actions found in official documents (IMD, NDMA, WHO).

**Output:** a research paper plus a capstone demo.

**Team:** 4 people, 8 weeks. There is one role per person:

| Role | Owns |
|---|---|
| **P1** | Data and labels |
| **P2** | Forecasting models |
| **P3** | Retrieval |
| **P4** | Advisory and demo |

---

## 2. The data

| What | Details |
|---|---|
| Source | **ERA5** reanalysis (ECMWF's reconstruction of past weather), downloaded through the free **Open-Meteo** archive API. |
| Area | **9 grid cells** on a 0.25° grid over Delhi (28.25–28.75 °N, 77.00–77.50 °E). Each cell is about 25 km wide. |
| Time | Hourly, **1980-01-01 to 2026-09-06**, local time (IST). 17,051 days. |
| v1 variables (already downloaded) | Hourly temperature, relative humidity, wind speed and surface pressure. Daily values (max/min/mean T, mean RH, ...) are computed from these. |
| v2 variables (downloaded and verified, 2026-10-05) | Dew point, wind direction, solar radiation (total, direct, diffuse), cloud cover and soil moisture. See §8.2 for why. |
| Upstream points (downloaded and verified) | **Daily** values at 27 points on a 2° grid over north-west India and Pakistan (24–32 °N, 68–78 °E; 3 mountain points above 1,000 m dropped): max/min/mean temperature, dew point, humidity, wind speed and direction, sunshine, soil moisture, pressure. These are the nodes of the regional graph model (§9). Script: `pipeline/download_era5_upstream.py`. |
| Daily table | `datasets/all_daily.parquet` (v1) and `datasets_v2/all_daily_v2.parquet` (v2, adds heat-stress measures). Values are the **average over the 9 cells**. |

**Training examples ("windows").** Each example has:
- **input:** 14 consecutive days;
- **target:** the next 5 days.

The date of the first forecast day is the **query date**. There are 17,025 windows,
listed in a frozen index (`splits/window_index_v1.parquet`), so every model uses the
exact same examples.

**Splits.**

| Split | Years | Windows |
|---|---|---|
| Train | 1980–2015 | 13,131 |
| Validation (val) | 2016–2018 | 1,092 |
| Test | 2019 onwards | 2,802 |

The **test split is locked**: it was opened once, on 2026-10-19, after the evaluation rules were frozen. That is the
only way the final numbers are honest.

---

## 3. What we forecast and how we score it

**v1 target:** daily **maximum temperature (Tmax)**, for each of the next 5 days
("lead 1" to "lead 5").

**Score: RMSE** (root mean squared error, in °C). It is roughly the typical size of a
forecast error, and lower is better.

**Strata.** Because heatwaves are rare, every forecast day is also put in one of three
groups ("strata"), and RMSE is reported for each group:

| Stratum | v1 rule (Tmax anomaly measured in standard deviations, σ) | Val forecast-days |
|---|---|---|
| normal | anomaly ≤ 1.0 σ | 4,575 |
| unusual | 1.0–1.5 σ, or > 1.5 σ but not part of a heatwave episode | 731 |
| extreme | > 1.5 σ **and** part of an episode (≥ 3-day span) | 154 |

- "Anomaly" means how far Tmax is above the normal for that calendar day. "Normal" is
  the climatology, explained in §4.
- In v1, a **hot day** is anomaly > 1.5 σ, at any time of year, so unusually warm winter
  days count too. v2 changes this (§8.3).

**Weighted loss (hot_weight = 20).** During training, errors on hot days count **20×**
more than errors on other days. This pushes the model to get heatwaves right. The
side-effect is that the model learns to **forecast too warm in general** (see §6).

---

## 4. The simple reference forecasts (baselines)

A fancy model is only worth something if it beats simple rules. None of these is a public
dataset or a public model. **We compute all of them ourselves** from our own training
data, in a few lines of code.

| Baseline | How it forecasts | Why it matters |
|---|---|---|
| **Persistence** | "Tomorrow and the next 4 days = today's Tmax." | The most naive forecast. Good at lead 1, bad at lead 5. |
| **Climatology** | "Each day = the normal Tmax for that calendar date." The normal (mean and spread) for each day of the year is computed over the **training years only (1980–2015)**, using all dates within ±7 days of that calendar day. Example: the normal for 20 May is the average Tmax of 13–27 May over 1980–2015. | Hard to beat at long leads. Weather forgets the past after a few days, so the seasonal normal becomes the best guess. |
| **Damped persistence** | Take today's anomaly (in σ), shrink it a bit more for each lead, and add it back to the normal. The shrink factors φ were fitted on training data: **0.81, 0.64, 0.51, 0.43, 0.37** for leads 1–5. Example: today is 3 °C above normal, so lead 1 is about 2.4 °C above normal and lead 5 about 1.1 °C above. | Combines the best of the two above: it starts like persistence and fades to climatology. **It is currently the strongest baseline**, and our credibility floor. |
| **AnEn** (analogue ensemble) | Find the 5 most similar past windows (the same retrieval as the RA model, §5.2) and average what happened after them. No training. | Tests whether retrieval carries information *without* any neural network. |

---

## 5. The two v1 models

Both were built in v1, then **retrained locally** (the original files were lost) and
**frozen** (fingerprinted so they can't change unnoticed). Each was trained with 5 random
seeds; results are the average over seeds.

### 5.1 Baseline LSTM (A1): `models/lstm.py`, `training/train_lstm.py`

An **LSTM** is a neural network that reads a sequence one step at a time and keeps a
memory of what it has seen.
- **Input:** 14 days × 13 features. The 13 features are 10 weather and calendar values
  (Tmax, Tmin, Tmean, humidity, wind, pressure, solar radiation, two day-of-year
  signals, years since 1980), plus the Tmax normal, its spread and today's anomaly. All
  are rescaled to a common scale ("z-normalised").
- **Network:** 2 LSTM layers with 64 units and 20% dropout, then a small head
  (64 → 32 → 5).
- **Output:** 5 numbers, Tmax for days 1–5.
- **Training:** Adam optimiser, learning rate 0.001, batches of 64, up to 100 passes over
  the data. It stops when the validation loss hasn't improved for 10 passes. Loss is
  weighted MSE with hot_weight 20.

### 5.2 Retrieval-augmented LSTM (RA-v1): `models/retrieval_lstm.py`

The same LSTM, plus a look-up step.

1. **Describe every window by 17 summary numbers** (`retrieval/features.py`): average,
   last-day and trend of the anomaly; number of hot days; Tmax level and trend; humidity
   level and trend; wind; pressure level and trend; and so on.
2. **Search** (`retrieval/query.py`): a **FAISS** index (a fast similarity search
   library) finds the past windows whose summaries are closest to today's. Three rules
   decide which past windows may be used:
   - (a) no future information: the analogue must be completely finished before today's
     forecast starts;
   - (b) a validation query may only use training-period analogues;
   - (c) no analogue from the same ongoing heatwave.

   Two more rules keep the analogues varied: at most 2 per heatwave episode, and at least
   10 days apart. The model gets the top **K = 5**.
3. **Fuse:** the same LSTM encodes today's window and each analogue. An **attention**
   layer weighs the analogues by how similar they look to the model, and passes along
   **what actually happened after each analogue**, i.e. its real 5-day outcome. The head
   then forecasts from today's encoding plus this "context".

**The idea:** when a heatwave is building, the model can see "the last 5 times it looked
like this, the next days went to 44–46 °C", and use that, instead of shrinking towards
average values as neural networks tend to do.

---

## 6. Results so far (validation 2016–2018, v1 labels)

RMSE in °C (lower is better). Neural models are averaged over 5 seeds.

| Model | All days | Normal | Unusual | Extreme |
|---|---|---|---|---|
| Persistence | 2.615 | 2.614 | 2.705 | 2.179 |
| Climatology | 2.344 | **1.940** | 3.486 | 5.031 |
| **Damped persistence** | **2.134** | 1.992 | 2.660 | 3.162 |
| AnEn (retrieval, no network) | 2.327 | 2.159 | 2.832 | 3.930 |
| **LSTM (A1)** | 2.401 | 2.524 | **1.682** | 1.285 |
| **LSTM + retrieval (RA-v1)** | 2.420 | 2.543 | 1.713 | **1.201** |

RMSE by lead day (all days):

| Model | Lead 1 | Lead 2 | Lead 3 | Lead 4 | Lead 5 |
|---|---|---|---|---|---|
| Damped persistence | **1.58** | **2.05** | **2.26** | 2.34 | 2.34 |
| Climatology | 2.35 | 2.35 | 2.35 | 2.34 | 2.34 |
| LSTM (A1) | 1.71 | 2.17 | 2.51 | 2.67 | 2.79 |
| LSTM + retrieval (RA-v1) | 1.73 | 2.23 | 2.54 | 2.69 | 2.76 |

### What this means, in plain words

1. **The LSTM is great on hot days, poor on normal days.** On extreme days its error is
   about 1.3 °C, against 3.2 °C for damped persistence and 5.0 °C for climatology. But on
   normal days it forecasts on average **1.1 °C too warm**, because hot_weight = 20 taught
   it to lean warm. Over all days it is **worse than damped persistence** (2.40 vs 2.13,
   a clear difference, p = 0.003) and no better than climatology.
2. **Careful: judging a model only on observed-extreme days rewards a warm bias.** A model
   that always forecasts hot looks great on hot days. This is known as the "forecaster's
   dilemma" (Lerch et al. 2017). So we also require models to beat the simple baselines
   over **all** days.
3. **Retrieval did not clearly help yet.**
   - RA-v1 minus A1: all days **+0.02 °C** (95% range −0.11 to +0.15), extreme days
     **−0.09 °C** (95% range −0.58 to +0.41).
   - Both ranges include zero, so the result is **inconclusive**.
   - The attention spreads almost evenly over the 5 analogues, so RA-v1 basically averages
     them.
4. **The analogues do carry information.** AnEn (pure retrieval) beats random past
   windows easily, and beats climatology on unusual and extreme days. Its skill is mostly
   in leads 1–2.
5. **Why "inconclusive" is expected:** the validation years contain only 9 season
   clusters (5 for extreme days). With that little data, only very large improvements
   (> 50% on extreme days) could be detected. This is why v2 uses **rolling folds** (§8.4).

How we test differences: a **paired cluster-jackknife t-test** (`evaluation/stats.py`). It
treats each year-and-season block as one unit, because neighbouring days are not
independent. Full table: `evaluation_v2/g0_val_comparison.md`.

---

## 7. Other things we found (Week 1)

- **Humid heat is rising in Delhi; dry heat (Tmax) is not detectably rising.** These are
  heat-season trends over 1980–2015, per decade:

  | Measure | Trend per decade | 95% range |
  |---|---|---|
  | Tmax | +0.14 °C | −0.19 to +0.48, not significant |
  | Wet-bulb temperature | +0.35 °C | significant |
  | BoM WBGT | +0.38 °C | significant |
  | Heat Index | +0.47 °C | significant |

  This is why we move to a heat-stress target, and why Tmax works as a natural
  "control". Caveat: ERA5 humidity may have a data artefact around 2000–01, so we still
  need to cross-check against weather-station data.
- **The BoM WBGT formula is an index, not a true WBGT.** It uses only temperature and
  humidity. Against the physical outdoor WBGT (built in Week 3, §8.2) it reads **2–3 °C
  too high in the humid monsoon months (Jun–Sep)** and about right otherwise. (An earlier
  rough estimate of "~6 °C" compared it with a *shade* WBGT; corrected 2026-10-05.) So we
  never apply official absolute WBGT thresholds to it.
- **Retrieval ranking is weak:** within the top 20 analogues, the more similar ones are
  barely better than the less similar ones.
- **Seeds matter:** different random seeds of the same model differ by about 0.2 °C on
  extreme days. So decision runs use **10 seeds**.

Reports: `evaluation_v2/premise_report.md`, `evaluation_v2/mde.md`.

---

## 8. v2: what changes and why

### 8.1 Why a new target (WBGT)

**WBGT** (Wet-Bulb Globe Temperature) measures heat stress on the human body. It combines
temperature, humidity, sun and wind. Tmax alone misses humid heat, and humid heat is what
is rising (§7).

### 8.2 Which WBGT needs which data (v1 vs v2 download)

There are two ways to compute WBGT, and they need different data:

| Version | Needs | Data source | Status |
|---|---|---|---|
| **BoM approximation** (`wbgt_bom_max`) | Temperature + humidity only | **v1 raw files** (already have them) | ✅ Built in Week 2. This is the target of A2/A2r. |
| **Liljegren (physical) WBGT** (`wbgt_lj_max`) | Temperature, humidity, **solar radiation**, **wind**, pressure | **v2 download** (radiation) + v1 files | ✅ Built in Week 3 (`pipeline/wbgt_liljegren.py`, `datasets_v2/wbgt_liljegren_daily.parquet`) |

**How the physical WBGT is computed, and who we credit:**
- **WBGT = 0.7 × natural wet-bulb + 0.2 × black-globe + 0.1 × air temperature.** The wet-bulb
  and globe temperatures come from heat-balance equations for a wet wick and a black globe
  in sun and wind (Liljegren et al. 2008).
- **Code:** ported from **Liljegren's original C program** (Argonne National Laboratory,
  open-source licence; the notice is kept in the file).
- **Method for reanalysis data:** follows **Kong & Huber (2022), *Earth's Future***, and their
  reference implementation **PyWBGT**. We use their approach for:
  - hourly-mean radiation (average sun angle over the sunlit part of each hour);
  - the direct-sunlight fraction taken from the reanalysis;
  - converting 10 m wind to 2 m;
  - solving the equations with a bracketed root finder.

  We did not copy their code (it is licensed CC BY-NC-SA). We used it as an independent
  reference to check ours.
- **Checks** (`tests/test_wbgt_liljegren.py`):
  - matches Liljegren's original algorithm within its own 0.02 K tolerance;
  - matches Kong & Huber's implementation to within **0.007 °C** on 3,000 real Delhi hours;
  - correct sun positions at the solstices;
  - basic physics: more sun → higher WBGT, more wind in sun → lower WBGT.

**What it showed (1980–2018):**
- The BoM index is 2–3 °C too high in Jun–Sep and about right in other months.
- It tracks the physical WBGT only partly (correlation 0.74, Apr–Sep).
- The **humid-heat trend holds with physical WBGT: +0.32 °C/decade** [+0.16, +0.48], while
  Tmax shows no detectable trend.

The v2 download also brings **wind direction** (for the upstream/graph model) and **soil
moisture** (dry soil amplifies heatwaves), which are physics inputs for later models.

**Is comparing v2 models with the v1 LSTM unfair?** No. v2 models are never compared with
the frozen v1 LSTM. Every v2 model is compared with an LSTM **retrained on exactly the
same data, target, labels and folds** (A1′, A2, A2r below). The frozen v1 models stay as
a historical reference.

### 8.3 New heatwave labels (labels v2), `pipeline/labels_v2.py`

- A **hot day** must fall in the heat season (15 Mar – 31 Jul) and meet one of:
  - Tmax ≥ 40 °C **and** anomaly ≥ 3 °C; or
  - Tmax ≥ 45 °C.
- An anomaly of 4.5 °C or more is marked **severe**, which is IMD's heatwave departure.
- **Why 3 °C and not IMD's 4.5 °C?** ERA5 averages over 25 km cells, which smooths station
  peaks. With 4.5 °C there would be only 1 heatwave episode in the validation years, too
  few to learn or test anything. The rule was chosen by a pre-agreed minimum-sample rule
  (≥ 25 episodes over the fold years; we get 30).
- **Episode:** hot days at most 2 days apart join one episode, and an episode must span
  ≥ 2 days.
- **Labels are always defined from Tmax,** even when the model predicts WBGT, because
  official warnings are Tmax-based.
- **Acceptance test:** the labels must flag 4 documented pre-2019 heatwaves, each with at
  least 2 "extreme" days. The windows come from the sources, never from the labels:

  | Event | Window | Evidence |
  |---|---|---|
  | 1998 | 22 May – 3 Jun | IMD sub-division spell (Haryana, Chandigarh & Delhi), Pai et al. 2004 |
  | 2002 | 10 – 20 May | Safdarjung station only (≥ 40 °C every day, peak 46.0 °C) |
  | 2010 | 8 – 20 Apr | IMD north-west India heat wave (IMD monograph) |
  | 2015 | 22 – 26 May | IMD 2015 summary (severe heat, second half of May) + Safdarjung station |

  IMD records heatwaves by region, not by city, so **none of these is an IMD-declared Delhi
  heatwave**. Say "checked against IMD regional/sub-division spells and Safdarjung station
  records", never "validated against IMD for Delhi". Details: `sources/PHASE6_PART_C_RESULT.md`.

**WBGT heatwave label** (humid heat):
- **Rule:** a day in **15 Mar – 30 Sep** whose daily max WBGT is at or above a percentile of
  in-season values from the fold's training years.
- **Why a longer season:** humid heat peaks in the Jul–Sep monsoon.
- **Choosing the percentile:** the highest of 99 / 98 / 97.5 / 95 / 92.5 / 90 that gives
  ≥ 25 episodes, the same rule as for Tmax. Result (the label in use, physical WBGT since
  2026-10-05): **95th percentile ≈ 36.2 °C → 29 episodes**, spread over May–Sep (sun and
  humidity) (`configs/wbgt_label.json`, `evaluation/select_wbgt_label.py`).
- **Key finding: dry and humid heatwaves are mostly different events.** Tmax heatwaves fall in
  Apr–Jun; BoM-WBGT heatwaves in Jun–Aug. Only 27 days are hot under both (1980–2018). A
  Tmax-only warning system would miss most humid heatwaves.
- **Sensitivity:** with the BoM index the same rule picks the 97.5th percentile (≈ 37.7,
  28 episodes). Its days overlap the physical-WBGT label days only partly (54 shared).

### 8.4 Rolling folds, `training/folds.py`

Instead of one validation block (2016–18), we use **four**, and each fold trains only on
the years before its block:

| Fold | Trains on | Validates on |
|---|---|---|
| f1 | 1980–2006 | 2007–2009 |
| f2 | 1980–2009 | 2010–2012 |
| f3 | 1980–2012 | 2013–2015 |
| f4 | 1980–2015 | 2016–2018 (= the v1 split) |

- That gives 12 validation years instead of 3, so 4× more evidence.
- Everything that depends on "training years" is **recomputed per fold**: the normal
  (climatology), anomalies, labels and scaling. So no fold can peek at its validation
  years. This is checked by a test that changes all later data and confirms that nothing
  in training changes.
- **Early stopping** (choosing when to stop training) now uses the **last 2 training
  years**, never the validation block that is scored. v1 stopped on the scored block,
  which flatters the model.

### 8.5 The v2 control chain: one change at a time

| Run | What it is | Change from parent |
|---|---|---|
| A1 | Frozen v1 LSTM (Tmax, v1 labels) | — |
| A1′ | LSTM on Tmax with **labels v2** | labels, early stopping, 2 fewer fitting years (see note) |
| A2 | LSTM predicting **BoM WBGT** | target only |
| A2r | A2 predicting the **anomaly** (WBGT minus its normal) | target form only |

Note: A1′ vs A1 mixes three effects. The A1′ → A2 → A2r chain is clean, because all three
use the same early-stopping rule.

- Configs are in `configs/*.json`; the trainer is `training/train_unified.py`.
- Configured as A1, the new trainer reproduces the frozen A1 **bit-for-bit**, so the new
  machinery is proven not to change results by itself.
- **A2r is expected to fix the warm bias.** By predicting the departure from normal, the
  model falls back to the normal when it has no signal.

**Week 3 results** (gate G2; out-of-fold 2007–2018, 10 seeds, `evaluation_v2/week3_controls.md`).
RMSE in °C; Δ is model minus baseline, so negative = model better.

| Model | All days | Δ vs climatology | Δ vs damped persistence | Extreme days | Δ vs damped persistence |
|---|---|---|---|---|---|
| A1′ (Tmax) | 2.29 | −0.30 ✅ | **+0.11 ❌** | 1.58 | −1.51 ✅ |
| A2 (WBGT) | 1.55 | −0.32 ✅ | −0.04 (n.s.) | 1.28 | −0.47 ✅ |
| A2r (WBGT anomaly) | 1.54 | −0.33 ✅ | **−0.06 ✅** (p = 0.02) | 1.34 | −0.41 ✅ |

- **Averaging the 10 seeds** (an ensemble) improves all three: A2 −0.074 and A2r −0.077 vs damped
  persistence (both significant); A1′ +0.070 (still worse).
- **A1′ over-forecasts heatwaves** (the forecaster's dilemma). It forecasts a heatwave on about
  1,200 forecast-days per seed, against about 730 real ones, with a +1.7 °C bias on those days.
- **Next:** try to bring A1′ (and the others) above the floor with a pre-set candidate list:
  - seed ensemble;
  - `hot_weight` re-sweep;
  - Tmax anomaly target;
  - learning a correction on top of damped persistence.

  The control model is chosen after these runs.

**Decision 2026-10-05: the WBGT models now forecast the *physical* WBGT and use the WBGT label.**
- The new chain, still one change per step:

  | Run | Change from parent |
  |---|---|
  | A1′ | — |
  | A2L_t | target → physical WBGT (still the Tmax label) |
  | A2L | label → WBGT label |
  | A2Lr | target → anomaly |

  The BoM-index runs A2/A2r stay as historical results.
- WBGT models are also scored on the Tmax label, so the two kinds of heat stay comparable.
- **Two conditions:**
  - Official alert tiers stay Tmax-based. Humid heat is a separate, clearly labelled heat-stress
    note, never an official "heatwave" declaration.
  - The final model must output both Tmax and WBGT. (Planned via the physics head, §9; the head was dropped on
    2026-10-12 by its keep rule, so two direct models, one per target, meet this condition.)
- **Pre-registered improvement runs** (15 runs, all finished 2026-10-06):
  - Tmax anomaly target (A1prime_r);
  - learning a correction to damped persistence (A1prime_dp, A2L_dp);
  - `hot_weight` 1 / 5 / 10 for A1′, A2L and A2Lr.
- **How the control was to be chosen** (rule fixed *before* the runs, `context/decisions.md`):
  among runs not significantly worse than damped persistence, take the lowest all-days error;
  near-ties go to the simpler run.
- The 10-seed average stays a reported extra, as decided on 2026-10-04.

**Improvement results** (`evaluation_v2/week3_controls.md`). The one lever that matters is
`hot_weight` (how much extra weight hot days get in training). The other two ideas (anomaly
target for Tmax, correction to damped persistence) did not help.

| Run | hot_weight | All days | Δ vs damped persistence | Extreme days | Δ vs damped persistence | Hot days it forecasts (per seed) |
|---|---|---|---|---|---|---|
| A1′ (Tmax) | 1 | 2.14 | −0.04 ✅ | 3.05 | −0.03 (no gain) | 115 (real: 730) |
| **A1′ (Tmax)** | **5** | **2.18** | **−0.01 (tie) ✅** | **2.15** | **−0.93** | 512 |
| A1′ (Tmax) | 10 | 2.23 | +0.04 (borderline) ✅ | 1.83 | −1.25 | 885 |
| A1′ (Tmax) | 20 | 2.29 | +0.11 ❌ | 1.58 | −1.51 | 1,198 |
| A2Lr (WBGT) | 1 | 2.29 | −0.08 ✅ | 4.17 | −0.31 | **0** |
| **A2Lr (WBGT)** | **5** | **2.37** | **+0.00 (tie) ✅** | **3.27** | **−1.20** | 54 |
| A2Lr (WBGT) | 10 | 2.52 | +0.15 ❌ | 2.70 | −1.77 | 378 |
| A2Lr (WBGT) | 20 | 2.76 | +0.39 ❌ | 2.27 | −2.21 | 1,615 |

This is a trade-off: less weight on hot days gives a better all-days score but worse heatwave
forecasts.

- **Raw RMSE across targets is not comparable.** Physical WBGT is harder to forecast than the BoM
  index because it includes sun and wind: even climatology scores 2.50 against 1.87. A2r (BoM)
  and A2Lr_hw1 (physical) both beat damped persistence by about 3.5 %.
- **Decision 2026-10-06: the controls are `A1prime_hw5` (Tmax) and `A2Lr_hw5` (WBGT).** This
  departs from the pre-registered rule, which picks hot_weight 1. That model brings no heatwave
  gain for Tmax, and for WBGT it **never forecasts a hot day**, so it is useless for heat warnings.
  - hot_weight is fixed at 5; the rule picks everything else unchanged.
  - The decision was made on development data only; the test years are still locked.
  - The paper must report the change and show the rule's own choice alongside.
  - hw5 ties damped persistence on all days and beats it by about 1 °C on extreme days.
  - Lesson: later selection rules (e.g. for retrieval) must score both all days and heat days.

---

## 9. The plan and how it went (history; current results in §9.0)

> The week plan below was written in early October 2026 and is kept as the record. What actually happened: the final model
> is C3-hop (not the full wind-edge DSTGNN), the physics head was dropped, no retrieval step was adopted, and the
> test was run once on 2026-10-19.

| Week | P1: data and labels | P2: models | P3: retrieval | P4: advisory and demo |
|---|---|---|---|---|
| 3 | Upstream-region download; check that upstream heat leads Delhi | Run A1′, A2, A2r (10 seeds × 4 folds) vs damped persistence; hot_weight re-sweep; DSTGNN skeleton + unit tests | R0 / R0-rand / R1 on the folds | Action-library schema from the official sources |
| 4 | Liljegren WBGT from the v2 download; check the BoM index against it | DSTGNN controls; physics head | R2 (diversity), R3 (drift gate), R4 (climate-shift correction) | Rule engine (forecast → risk tier) |
| 5 | Dry vs humid heatwave analysis | **Choose the final model ("BB\*")**; attach the best retrieval step | Analogue-age analysis | Verifier (checks every action against the library) + tests |
| 6 | Pre-registration document | Uncertainty bands (conformal); **test lock** | Retrieval mechanism figures | Constrained LLM advisory on mock forecasts; adversarial tests |
| 7 | Case studies 2019, 2022, 2024 | **One test-set run (10 seeds)** | Retrieval results on test | Advisory on real forecasts; human evaluation |
| 8 | Paper: data and labels | Paper: models and results | Paper: retrieval | Demo + reproducibility pack |

**The final model has three parts, used together:**
- **Backbone (reads the inputs): the regional DSTGNN** (graph neural network). Its nodes
  are 27 points over north-west India and Pakistan, plus Delhi. Delhi's heatwaves are often
  hot dry air blown in from the north-west over 1–3 days, so a graph that follows the wind
  can see them coming.
- **Physics head (the output layer, on top of the backbone; design fixed 2026-10-07; run 2026-10-12 and DROPPED by
  the keep rule below, so the final models predict WBGT and Tmax directly):**
  - For each forecast day and each of Delhi's 9 grid cells, the model predicts the weather
    "ingredients" at that cell's hottest hour: temperature, humidity, pressure, wind, sunshine,
    the share of direct sun, and the sun's angle.
  - It then computes that cell's WBGT with the **exact** physical (Liljegren) formula, built into
    the model, and averages the 9 cells. That is exactly how the WBGT target is defined, so
    perfect ingredients give the perfect answer.
  - It also outputs **Tmax**: per cell, the temperature at the hottest hour plus a gap that can't
    be negative (the day's maximum is never below any hour's), averaged over the cells. So Tmax
    and WBGT are always physically consistent, as the 2026-10-05 condition requires.
  - **Trained on:** WBGT and Tmax errors, equally, plus a small penalty (weight 0.1) for
    ingredients that differ from the real ones, so the ingredients stay meaningful (e.g. "this
    heat stress is humidity-driven").
  - **Why exact, not a learned imitation:** the imitation was 0.40 °C off on hot-day peaks, more
    than any gain we are chasing.
  - **Stays unless clearly worse:** kept unless, on all days, it is more than 0.05 °C worse than
    separate direct models (for WBGT or for Tmax). Otherwise: two separate models, disclosed.
- **Retrieval:** whichever retrieval step earns its place. So far G3 selected none; Rg (regional
  matching) helped WBGT on all days and R2 (varied analogues) passed its screen; G-R* tests them on
  the chosen backbone.

The backbone is decided by G-D3 at the end of Week 5 ("BB\*"): the graph, only if it is not
worse than both the plain LSTM and U1 (the LSTM given the same upstream data) by more than
0.05 °C; otherwise the plain LSTM, or U1 if the data, not the graph, is what helps.

**DSTGNN skeleton (built 2026-10-06; `models/dstgnn.py`, `pipeline/graph.py`):**
- **Nodes:** Delhi (node 0) plus the 27 upstream points.
- **Edges:** each day a node sends information only to its **neighbours** (points within
  370 km: the 8 surrounding points, for Delhi too), and only to those
  **downwind** of it. The edge is stronger when the wind is stronger and the nodes are
  closer, and it uses the previous day's wind, the wind that actually carried the air.
  Optionally, the network also learns extra edges of its own, but only between the same
  neighbours, so it can't invent a 1,000 km jump in one day. (An independent review caught
  that the first version allowed exactly that.)
- **Through time:** a graph GRU steps through the 14 input days, and each day a node takes
  in its neighbours' state from the day before. So information moves one node (about
  220 km) per day, about the speed of a typical pre-monsoon north-westerly wind.
- **The forecast** is read from Delhi's final state. Upstream data can reach Delhi *only*
  along the edges, which is what lets us measure what the graph adds.
- **Gate G-D1 passed** (17 tests; synthetic inputs on the real 28-node graph):
  - output shapes are right and gradients reach every part of the model;
  - day t never sees later days;
  - no edges means upstream data has no effect;
  - information moves exactly one node per day. On the real graph, heat at the farthest
    point (24 N 68 E, 5 hops away) reaches Delhi only if it happened at least 5 days
    earlier;
  - edges point downwind, use the previous day's wind and stay between neighbours;
  - reordering the upstream nodes changes nothing.
- **Gate G-D0 passed (2026-10-07): upstream heat does help.** The upstream download is
  complete and verified: 27 points × 47 years, every day present, no missing values.
  - **The check:** a simple linear forecast using Delhi's own recent heat *plus* the 27 points'
    heat on the last 3 days, compared with damped persistence on 2007–2018, fitted fold by fold.
  - **The result:** it cut Delhi's Tmax error over leads 1–3 from 2.009 to 1.898 °C (−0.11 °C,
    95% CI −0.14 to −0.08). That's bigger than any LSTM improvement so far. On heatwave days
    the gain was −0.23 °C.
  - **Where the signal comes from:** most from the west and south-west (Thar desert, Kutch,
    500–1000 km away), least from points next to Delhi. Map:
    `evaluation_v2/figures/gd0_upstream_map.png`.
  - **How it compares** (Tmax, 2007–2018, all 5 leads). The linear upstream forecast (2.104 °C)
    beats every Delhi-only LSTM on all days, our control included (2.175; 0.07 °C better, a
    real difference). On heatwave days, the LSTMs trained with extra weight on hot days win by far
    (control 2.153 vs linear 2.908). The same holds for WBGT. Nothing yet does both; that is the
    graph network's job. It hasn't been trained yet: the G-D0 forecast is a linear formula, not
    the graph.
  - **What it doesn't show:** a delay that grows with distance. Almost every point helps most
    with yesterday's value, which looks like the large-scale heat pattern rather than air seen
    moving point to point. Whether the graph structure itself adds anything is tested in G-D3,
    against an LSTM given the same upstream data.
- **G-D3 result (2026-10-08): U1 for now, and the edges hurt.** All 10 graph runs are done
  (`evaluation_v2/graph_gates.md`). Error on all days, °C (lower is better):

  | Model | Tmax | WBGT |
  |---|---|---|
  | Plain LSTM (control) | 2.175 | 2.373 |
  | U1 (LSTM + flattened upstream data) | 2.199 | 2.270 |
  | C2 (graph code, **no edges**: the forecast reads every upstream point directly) | **2.051** | **2.254** |
  | C3 (fixed geographic edges) | 2.147 | 2.346 |
  | C4 / C4a (wind edges / + learned edges) | 2.142 / 2.138 | 2.338 / 2.334 |

  - Every graph model trains cleanly (G-D2) and beats the plain LSTM.
  - The chosen graph, C3, is not worse than U1 for Tmax but is 0.08 °C worse for WBGT, past the
    0.05 margin, so the rule we agreed says **U1**.
  - Adding edges makes the model about 0.09 °C *worse* than C2 in both families. Our best guess:
    with edges, the forecast reads only Delhi's node, so upstream information has to squeeze
    through Delhi's neighbours one hop a day and gets diluted at every hop ("over-squashing").
    C2 avoids this by reading every upstream point directly.
- **The tuning round (decided 2026-10-08, running now).** As agreed, one fair tuning round
  runs before any fallback. Tuning is picked only on each fold's last 2 training years, never the
  2007–2018 years we report:
  - tuned **C3** (the agreed candidate) and tuned **U1**, so the comparison stays fair;
  - one extra arm, **C3-pool**: C3's edges plus C2's direct view of the upstream points. It was
    added *after* seeing the result, which is disclosed; the locked 2019+ test years would confirm
    it if it is chosen.
  - Order of choice: tuned C3 if it passes, else tuned C3-pool, else the agreed fallback.
  - Check: the first tuning combination equals the original C3 and reproduced its result exactly.
- **Independent ML review (2026-10-08) and what changed.** An outside-style reviewer went through all the
  ML and found no leakage, but several weak spots in what we compare and claim. The decisions taken are
  in decisions.md (2026-10-08). What came out of it:
  - **A simple linear model is a serious baseline** (`evaluation_v2/ridge_baselines.md`). The G-D0
    ridge regression (Delhi plus upstream heat, no neural network) beats the control LSTM on all days
    (Tmax 2.104 vs 2.175; WBGT 2.217 vs 2.373). C2 beats it on Tmax and ties it on WBGT. On heatwave
    days, though, every neural model is far better (e.g. WBGT: C2 2.93 vs ridge 4.37). So the neural
    models earn their place on extremes, not on ordinary days.
  - **Heatwave-day scores are mostly bias.** On WBGT heatwave days the control forecasts about 3 °C too
    cold. A model that simply forecasts warmer looks better there (the "forecaster's dilemma"). So
    every extreme-day result now comes with its bias split out, and with a version where each model's
    forecasts are linearly corrected on its own training years (`evaluation_v2/calibration_check.md`).
    - C2's lead over the control survives the correction (−0.13 °C all days and −0.35 to −0.39 °C on
      heatwave days, both families). So it is real skill, not just warmth.
    - The correction helps all days but makes heatwave days *worse*. A single forecast can't be best
      for both, which is why a probability forecast is the better product for warnings.
  - **Hot-day probabilities:** Tmax hot days can be forecast with real skill (Brier skill +0.29 to +0.35;
    C2 best). WBGT hot days cannot yet: skill is about 0 (+0.03 after correction) for every model. This
    matters for the advisory.
  - **Backbone rule amended (your decision):** after the tuning round, the final backbone is the most
    accurate model that is not worse than the control and tuned U1 in both families. C2 is eligible,
    named honestly as a "regional node model (no edges)". The ridge is shown next to it. **Nothing is
    final until you approve it.**
  - **Tuning wasn't fully blind:** 6 of the 8 selection years lie inside 2007–2018. So the backbone
    tests are also reported on the years never used for selection (2007, 2010, 2013, 2016–18).
  - **Physics head:** two robustness fixes go in before it runs: skip a training step if the loss
    becomes NaN, and use smooth limits instead of hard clamps. The design is unchanged.
  - **Why the edges hurt, found while building a fix:** in our graph the forecast is read from Delhi's
    node, and news travels one neighbour per day *from the day before*. So the upstream points' most
    recent day, exactly the day G-D0 found useful, never reaches the forecast. C2 reads every point
    directly, so it sees that day.
  - **New arm C3-hop (your decision; added after the results, disclosed):** news reaches Delhi from up
    to 4 hops away in one day (enough to cover the whole region), plus one final pass from the last
    input day into Delhi. Tests confirm every point's last day now reaches the forecast. It runs after
    the tuning round, with tuned C3's settings, and competes under the same backbone rule.
  - **A second, focused review (2026-10-10)** checked this new code before it runs. No bugs that would
    block it, but one design flaw: the first version passed news hop by hop, diluting it at each hop, so
    a point 4 hops away arrived ~40× weaker than a neighbour, which is exactly the far-away signal we
    wanted to test. **C3-hop now uses "rings":** Delhi averages all points exactly 1, 2, 3 and 4 hops
    away, each distance with its own weight, so far points get a fair say. Other fixes: the physics
    head's NaN guard now also checks gradients and stops the run if bad batches aren't rare; the
    backbone report works with or without C3-hop and shows both; hot-day probabilities are scored only
    in season.
  - **Results (2026-10-12) and the final backbone: C3-hop (your decision).**
    - C3-hop fixed the flaw: it beats the old graph C3 by ~0.08–0.10 °C, so the lost "last day" was the
      problem. But it only *ties* C2 (the same network with no edges). So the honest finding is: the
      upstream regional data helps a lot, and the graph's edges don't add measurable skill on top.
    - Four models tied on WBGT ordinary days (U1, C2, C3-pool, C3-hop: 2.247–2.254). The written rule's
      tie-break would pick U1, but the graph models beat U1 on Tmax ordinary days and on WBGT heatwave
      days. You chose C3-hop: a genuine GNN, as good as the best, with the best Tmax hot-day warnings.
      This is disclosed (chosen after results); the 2019+ test years will confirm it.
    - C3-hop is our own PyTorch model (no graph library), built from two published designs: a recurrent
      graph network over the 14 days (like DCRNN) and "ring" messages from points 1–4 hops away
      (shortest-path message passing). About 76k parameters for Tmax, 21k for WBGT (the plain LSTM: 56k).
    - Why not C4 (wind-based edges)? It scored the same as C3 and had the same flaw; the pre-agreed rule
      picked C3 as the simplest of the tied graphs; and G-D0 suggested heat arrives as a large-scale
      pattern, not air moving point to point, so wind direction had little to add.
    - **Physics head: dropped by its keep rule** (WBGT +0.04 °C, Tmax +0.13 °C worse than the direct
      models; training was healthy). So WBGT and Tmax come from two separate direct models.
    - **R2 (varied regional analogues): fails G3**, like Rg: helps WBGT ordinary days a little, not
      heatwave days, and adds nothing over Rg. Next: G-R*, retrieval on the C3-hop backbone.
  - **External yardstick: GraphCast, 2018 (for the paper only; not used for any choice).** GraphCast is
    Google DeepMind's global AI weather model (Lam et al. 2023). WeatherBench 2 publishes its 2018 forecasts,
    and we compared it with our models on the same 361 forecast windows (Tmax only; GraphCast has no WBGT
    inputs). It starts 12 UTC the day before, so it knows nothing our models don't in time, but it sees the
    whole globe's atmosphere. Its 6-hourly values miss the afternoon peak, so a per-month correction fitted
    on our 1980–2015 hourly data turns them into a daily maximum. That correction alone costs 0.67 °C (the
    "floor": a perfect 6-hourly forecast would still be off by this much).
    - **RMSE, all days:** GraphCast 1.15 °C vs C3-hop 1.98, C2 1.99, ridge 2.02, U1 2.09, LSTM control 2.11.
    - **Day 1:** GraphCast 0.91 vs C3-hop 1.35. **Day 5:** 1.32 vs 2.32.
    - So a global AI weather model is about 40% better than our local models, and the gap is widest at
      longer leads. That is expected (it sees the weather systems coming; ours sees 28 points) and says
      where our work fits: a cheap local model plus heat-stress advice, not a replacement for weather models.
    - One year = 3 clusters, so descriptive only; only 20 heatwave-day rows, too few to rank anyone there.
      Report: `evaluation_v2/graphcast_yardstick.md`.
  - **Test protocol drafted** (`docs/CONFIRMATORY_PROTOCOL.md`): at most 3 hypotheses with a correction
    for multiple tests, written before the 2019+ years are opened. The test period can detect about
    0.05 °C on all days but only about 0.3 °C on heatwave days. (Draft figures. The frozen protocol has four
    hypotheses and estimated ~0.45 °C on heatwave days; the test itself achieved ~0.25 °C.)

**Retrieval ladder (R0 → R4):**
- **R0** is the RA-v1 design.
- **R0-rand** is the same model fed random past windows: the "is retrieval itself
  helping?" control.
- **R1** adds time alignment, **R2** diversity, **R3** a drift gate, and **R4** a
  correction for analogues from an older, cooler climate.

The best step is then attached to the final model.

**Retrieval on the folds (built 2026-10-06; result 2026-10-07, below):**
- **Fold-aware:** analogues are searched only among each fold's own training windows, with
  features and normalisation from those years (`retrieval/fold_retrieval.py`). v1's
  retrieval used 1980–2015 statistics, which would have leaked folds f1–f3's validation
  years.
- **Checked against v1:** on fold f4 with v1 labels, it returns *exactly* v1's analogues
  for all 1,092 validation days.
  - It also exposed a small v1 limitation: for 881 training days in 1980–88, v1 found
    fewer than 5 analogues. v1 screened only the 500 most similar windows, so early windows
    with few eligible candidates came up short. The new code checks all candidates.
- **Runs:** R0, R0-rand and R1 on each control (`A1prime_hw5`, `A2Lr_hw5`), 10 seeds × 4
  folds, plus the non-neural analogue ensemble (AnEn) as a reference.
- **Model:** `models/retrieval_lstm_v2.py`, the RA-v1 design. When a day has no past
  analogue at all, it now adds nothing; RA-v1 added a small learned offset instead.
- **Rule fixed before the results** (gate G3, `context/decisions.md`): a rung counts only
  if all three hold:
  1. it is not worse than its control on all days;
  2. it is significantly better on extreme days;
  3. it is **significantly** better than its own random control on extreme days.
- **Tightened after an independent review, before any result was seen:**
  - condition 3 must be significant, not a 0.001 °C difference;
  - R1 is compared with **R1-rand** (random past windows from the same time of year), so
    R1 can't win just by matching the season. R1-rand is two extra runs, added after the
    current queue;
  - the "forecasting warmer" check is reported but is not a pass/fail condition, because
    no threshold for it was fixed in advance.

**G3 result (2026-10-07): retrieval does not help yet. No rung passes, for Tmax or WBGT.**

"Δ" is the change in extreme-day error vs the plain model (°C); negative = better. The range
in brackets is the 95% interval; if it crosses 0, the change is not significant.

| | R0 vs plain model | R1 vs plain model | R0 vs its random version | R1 vs its random version |
|---|---|---|---|---|
| Tmax | +0.07 [−0.05, +0.19] | +0.02 | +0.07 [−0.10, +0.24] | +0.02 [−0.16, +0.19] |
| WBGT | −0.06 [−0.14, +0.01] | −0.07 [−0.13, +0.00] | −0.02 [−0.11, +0.07] | −0.03 [−0.09, +0.03] |

- **Tmax:** retrieval adds nothing; it is slightly worse on extreme days.
- **WBGT:** every retrieval model, *including the random ones* (−0.04), is a little better on
  extreme days, but not significantly. The real rungs are no better than their random
  versions, so the gain does not come from the past days being looked up. It comes from the
  larger model, and partly from forecasting warmer: on WBGT the retrieval models forecast
  about 75 hot days per seed instead of 54, with a larger warm bias.
- **All days:** every retrieval model is about 0.015 °C worse. For WBGT R1 this is just
  significant (p = 0.045), so R1 also fails condition 1.
- **How small a gain could we have seen?** About 0.24 °C on Tmax and 0.08–0.12 °C on WBGT
  (extreme days, 80% power). A smaller benefit is not ruled out.
- **The analogue ensemble** (average what followed the most similar past windows, no network)
  is far worse than the plain model (+1.1 °C Tmax, +1.5 °C WBGT on extreme days). So the most
  similar past windows say little about the next 5 days on their own.
- **Checked by an independent reviewer:** every number reproduced to 4 decimals from the
  saved forecasts; R1-rand verified as a fair control; no leakage found. Its two reporting
  fixes (p values shown, extra caveats) are applied.
- **What happens next:** nothing is attached to the final model yet. Week 4 tries the
  remaining rungs (R2 varied analogues, R3 drift gate, R4 correction for older, cooler
  analogues). Each is judged by the same rule against its own random version. Mechanism checks
  (analogue age, redundancy, season mismatch) will show *why* retrieval does or does not
  help. A well-explained "retrieval adds no information here" is still a publishable result
  (plan v5, risk 5).
- Full tables: `evaluation_v2/week3_controls.md`; decision record: `context/decisions.md`.

**Can tuning fix it? Checked 2026-10-07: no, the information isn't there.**
- **The check:** without training anything, does knowing what happened after the retrieved past days improve a
  simple forecast that already uses the query's own 14 days? It was scored on each fold's last 2 training years,
  so no validation data was touched, and the reading rule was written down first.
- **Result:** the improvement is about 0.000 °C for both rungs, both families.
- **Why:** the retrieved days' futures *do* track the real outcome (correlation 0.69 for Tmax on day 1), but
  only because those days were picked for looking like the query's recent weather. What followed them is
  what the query's own recent weather already predicts. The retrieval repeats information the model already
  has; random past days carry none at all.
- **So:** tuning how analogues are fed into the network (K, input form, attention) would not help. Retrieval can
  only add something if it matches on information the query *lacks*, such as the regional upstream heat pattern
  that G-D0 showed is useful, or if R2–R4 change what is retrieved.
- Report: `evaluation_v2/retrieval_information_check.md`.

**Rg: matching on the regional pattern (added 2026-10-07, after G3; disclosed as such)**
- **What it is:** instead of past days that looked like Delhi, Rg retrieves past days whose *regional* pattern
  matched the last 3 days (heat at the 27 upstream points over north-west India and Pakistan, plus dew point for
  WBGT). The rule was written down first, and a training-years screen showed this information is new to the model.
- **WBGT result:** about 2% lower error on all days (−0.044 °C, p = 0.003), in all 4 validation blocks, and
  clearly better than random past days on all days (−0.059 °C, p < 0.001). This is the first retrieval variant
  that measurably helps.
- **Why G3 still says "none":** on extreme days Rg beat the plain model (−0.16 °C) but not random past days
  (−0.12 °C, p = 0.11; the test can only see about 0.21 °C). The rule is not loosened after the fact.
- **Careful reading of the extreme-day gain:** it comes entirely from forecasting *less far below* the true value
  on those days (bias −3.0 → −2.8 °C). Rg also forecasts many more hot days (147 vs 54 per seed), mostly false
  alarms.
- **Tmax:** no detectable change (−0.003 °C on all days). Possibly because the Tmax model gets the analogues'
  outcomes in raw °C, or because regional matches are often from a different season. Untested ideas, not findings.
- **What it means:** the model never sees upstream data, so Rg seems to pass regional information to a Delhi-only
  model indirectly. Whether it still helps a model that sees upstream data directly (the graph) is the G-R* test.
- Independently reviewed (no leakage; numbers reproduced). Report: `evaluation_v2/week3_controls.md`.

**R2–R4 on top of Rg (screened 2026-10-07, training years only, rules written first)**
- **R2, varied analogues (MMR):** picks similar past days that are also *different from each other*. It adds a
  little on top of Rg (about −0.01 °C for both Tmax and WBGT), and the 5 analogues are less alike
  (similarity 0.79 → 0.70). **Passes: will be trained** after the graph runs (its code would change the hash
  the graph runs depend on). Code added 2026-10-08; queued after the graph tuning round.
- **R3, drift gate:** when the recent weather series looks unstable, use only analogues from the last 15
  years. The gate does switch on (27% of days for Tmax, 12% for WBGT), but it adds nothing over Rg. Not trained.
- **R4, warming correction:** shifts old analogues' outcomes by the warming trend since then. Adds nothing over
  Rg. Not trained.
- Report: `evaluation_v2/retrieval_ladder_screen.md`.

**Why retrieval behaves as it does (mechanism metrics, 2026-10-07; descriptive)**
- **The network treats its 5 analogues as equal.** Its attention is almost perfectly even in every rung, and
  it doesn't favour the most similar analogue. It effectively averages them.
- **R0/R1 pick near-duplicates** (mean similarity 0.88 to each other), so the average adds little beyond one of
  them. R2's diversity targets exactly this.
- **Rg's analogues are more varied but often off-season** (about 2 months apart on average; only 35–41% within a
  month of the same time of year). This may be why Rg did not help Tmax.
- **Rg's analogue outcomes track the real outcome best on ordinary days**, but on WBGT extreme days they don't
  track it at all. Its extreme-day gain came from a smaller cold bias, not from foreseeing the extremes.
- Analogues are 14–17 years old on average in every rung, so correcting for warming (R4) had little to fix.
- Report: `evaluation_v2/retrieval_mechanisms.md`.

### 9.0 The final test (2019–2026): results (2026-10-19)

The rules were frozen first (tag `test-lock`), every model was trained once on 1980–2016, and the 2019–2026
forecasts were scored once. Nothing was changed after the results were seen.

| Main claim (WBGT) | Result | Confirmed? |
|---|---|---|
| H1: C3-hop beats the Delhi-only LSTM on all days | −0.13 °C (about 5% better), the same as in development | **yes** |
| H2: … and on heatwave days | −0.08 °C, within noise. The test could detect ~0.25 °C (the pre-test estimate was ~0.45), and the development gain was −0.26 °C | no |
| H3: C3-hop beats the hot-day-weighted straight-line model (ridge_hw5) on heatwave days | −0.72 °C, about 96% of it a smaller cold bias; the ridge sees only Tmax at the upstream points | **yes** |
| H4: Rg retrieval improves the Delhi-only LSTM on all days | −0.04 °C, the same size as in development, but not significant after correcting for 4 tests | no |

**What this means, in plain words:**
- **The graph model is confirmed:** reading the 27 upstream points makes the WBGT forecasts clearly better than a
  Delhi-only model, and better than the straight-line formula on heatwave days. For Tmax (not a main claim) the
  gain is the same, −0.13 °C. Caveat: C3-hop's settings were tuned in development, the Delhi-only LSTM's were not;
  the untuned C2 gets the same gain.
- **Versus the plain straight-line formula on all days, it is a tie** (WBGT −0.04, Tmax −0.04 °C, not
  significant), as in development. The advantage over the straight-line models is on heatwave days, and it is
  mostly a smaller cold bias (H3).
- **Heatwave days vs the Delhi-only model:** no detectable difference. The test was precise enough to see the
  development-sized gain (−0.26 °C) and found a third of it, so development probably overstated it.
- **Retrieval:** Rg's small gain on the Delhi-only model showed up again at the same size (−0.04 °C), but it just
  misses after the correction for four tests, and about half of it is a cooler average forecast. Retrieval on top
  of C3-hop adds nothing (Rg on the test; Rz on 2019–2021, although Rz had helped a little in development).
- **No graph-structure claim:** the graph without edges (C2) is as good as C3-hop again. The upstream data is what
  helps.
- Warnings: the Tmax heatwave warning has real skill (+0.28 Brier skill); the WBGT one stays weak (+0.07). As a
  yes/no warning, C3-hop catches 27% of Tmax heatwave days but only 9% of WBGT ones. **Post-test (2026-10-27):** most
  of that is the warning rule. Counting every day that meets the label rule, warning on the hot-day probability at a
  level chosen on 2007–2018 raises the share caught from 6% to 47% for WBGT (ETS 0.04 → 0.09), but about 4 in 5
  warnings are false alarms. Under the same tuned rule all
  models are about equal (`evaluation_post_test/warning_rules.md`).
- Ranges: the 80% range holds the truth 77–78% of the time on all days, but only 54% (Tmax) and 29% (WBGT) on
  heatwave days.
- Full report: `evaluation_test/test_results.md`; post-test extras (10-run average, warning scores, bias split,
  without the ERA5T months): `evaluation_post_test/test_period_extras.md`. The 2019, 2022 and 2024 case studies are
  in the full report: at a 1-day lead C3-hop was slightly *worse* than the Delhi-only model in all three events
  (WBGT 1.89 / 1.82 / 1.83 vs 1.85 / 1.77 / 1.72 °C).
- **Extra (after the test): versus pretrained AI forecasters.** Amazon's Chronos-2 and Google's TimesFM 3.0, given
  Delhi's own history, were tested on the same test days.
  - **C3-hop beats both clearly**, on all days (by 0.13–0.18 °C) and on heatwave days (by 0.75–0.81 °C), for both
    WBGT and Tmax.
  - Even our Delhi-only LSTM ties them on ordinary days and beats them on heatwave days (clearly for WBGT; for Tmax
    only borderline, p 0.04–0.05).
  - Not like-for-like: they were given one series each, while our models see many variables.
  - Details: `docs/MODELS_EXPLAINED.md` §10b.

### 9.1 How RAG helps the DSTGNN, and how we prove it (result 2026-10-16: it doesn't, and why)

**What each part contributes:**

| Part | What it sees | What it contributes |
|---|---|---|
| **DSTGNN** (graph model) | The last 14 days of weather at Delhi and 27 upstream points (Rajasthan, Thar, Punjab, Pakistan) | **What is happening now across the region.** The final C3-hop links points by fixed distance rings (the wind-following C4 was dropped), and the upstream check found no delay that grows with distance, so "it sees hot air arriving 1–3 days ahead" is the idea, not a demonstrated mechanism. |
| **RAG** (analogue retrieval) | Every past 14-day period since 1980 (training years only) | **What happened the last times things looked like this:** the most similar past situations and their *real* next 5 days. |

**Why combine them:** neural networks learn from averages, so they under-forecast rare
extremes, which is exactly where they've seen few examples. RAG supplies evidence ("the 5 most
similar past situations went on to 44–46 °C"), and the DSTGNN decides how much to trust it
(attention), given what it sees upstream.

**How they connect (model "G-R\*"):**
1. The DSTGNN encodes the current regional situation.
2. The retriever returns K similar past situations. It only searches the past, never the same
   heatwave, and never validation or test years.
3. Attention combines their real outcomes with the DSTGNN's encoding.
4. The output head forecasts the 5 days.

**How we know RAG is really helping:** "lower error with RAG" is not enough. Each
alternative explanation gets its own control:

| Alternative explanation | How we rule it out |
|---|---|
| "It's just a bigger model" | **Random-retrieval control (R0-rand):** the identical model fed *random* past days. Real retrieval must beat random retrieval, which proves the gain comes from the analogues' *information*, not the extra machinery. **This is the key test.** |
| "Luck with seeds or years" | **10 seeds × 4 rolling folds** (12 validation years) and the cluster-jackknife test. "Helps" means the 95% confidence interval excludes zero. |
| "It only looks good on heatwave days by forecasting hot all the time" | It must **not get worse over all days** (the damped-persistence floor), and it is also scored on the days it *forecasts* a heatwave (forecaster's dilemma). |

**Two designs that make the case:**
- **2×2 experiment:** {plain LSTM, DSTGNN} × {without RAG, with RAG}. It shows whether RAG helps
  either backbone, and whether the graph and RAG provide *different* or *overlapping* information.
  If the upstream graph already sees the heatwave coming, RAG's gain may shrink on the DSTGNN, and
  that is a finding too.
- **Mechanism evidence:**
  - attention should concentrate on useful analogues, not spread evenly;
  - gains should be larger when the analogues' futures resemble what really happened;
  - a Tmax-vs-WBGT contrast tests whether old analogues go stale as humid heat rises.

**Fairness rules:**
- "With RAG" and "without RAG" differ only in retrieval: same data, folds, seeds and training recipe.
- Planned as primary hypothesis **H-A**. H-A was dropped before the test because no retrieval step passed G3 or
  G-R*; the test's retrieval claim became H4 (retrieval on the Delhi-only LSTM, all days), not confirmed.
- Every result is reported, including a null result.

**Where we stood on 2026-10-05 (history; the outcome is in §9.0):**
- The analogues carry information: averaging them alone beats climatology on hot days, mostly
  at leads 1–2.
- The first RAG model (RA-v1) did **not** clearly beat the plain LSTM: −0.09 °C on extreme
  days, 95% range −0.58 to +0.41.
- Its attention was nearly uniform. The retrieval ladder (R1–R4) is meant to fix that.

**One-line answer:** we compare the identical DSTGNN with real retrieval, with no retrieval
and with random retrieval, over 10 seeds and 12 validation years with confidence intervals.
RAG counts as helping only if real retrieval beats both.

**G-R\* as built (2026-10-13, rules written down before any run; `models/dstgnn_retrieval.py`):**
- **Backbone:** the final C3-hop, unchanged. **Retrieval:** Rg (past days whose *regional* pattern matched).
- **Where they meet:** only at Delhi's final summary (the readout). C3-hop's summary asks "which of these 5 past
  situations look relevant?" (attention); each analogue is described by its 14 Delhi days plus what really happened
  in the next 5 days. The graph's message passing never sees the analogues. (Sending each analogue through the
  whole graph would cost ~6× the training time, and the earlier check showed an analogue's value lies in its
  outcome.)
- **Runs:** C3-hop + Rg, and C3-hop + *random* past days through the identical model (the key control), 10 seeds ×
  4 folds, both families.
- **Pass rule (G3's three conditions):** not worse than plain C3-hop on all days; better than it on heatwave days;
  better than the random control on heatwave days. Only then does retrieval count as helping the graph model, and
  only then does the final test model include it.
- **Which spatio-temporal part it helps (reported, no claims):** the gain per lead day (*when*); on days when
  upstream heat is arriving vs not (*where*); whether attention concentrates (*how*); and the 2×2 overlap: is Rg's
  gain smaller on C3-hop than on the plain LSTM (does the graph already carry that information?).
- Honest expectation: the heatwave-day test can only see about 0.2 °C, so a null result is quite possible.

**G-R\* result (2026-10-16): retrieval does not help the graph model, in either family.**
- **The decision:** on all days, C3-hop + Rg is no different from C3-hop alone (Tmax +0.018 °C, WBGT +0.002 °C,
  both within noise). On heatwave days it is not better than C3-hop or than random past days. Both families fail
  the rule, so **the final models for the 2019+ test are C3-hop alone**.
- **The most informative finding: the answer to "how does RAG help the DSTGNN?"** (exploratory, not a claim):
  - On the plain LSTM, Rg helped WBGT (−0.044 °C all days, −0.16 °C on heatwave days).
  - On C3-hop that gain disappears, and the difference between the two backbones is clear (about +0.05 °C on
    all days and +0.14 °C on heatwave days, confidence intervals above zero).
  - So Rg's earlier gain was very likely the regional information being passed, second-hand, to a model that
    couldn't see the region. C3-hop sees the 27 upstream points directly, so the analogues have nothing new to
    add. The graph and the retrieval carry the *same* information; the graph carries it more directly.
- **Where and when (exploratory):**
  - Rg doesn't help more on days when upstream heat is arriving.
  - For Tmax it is slightly *worse* on days 1–2 (+0.02–0.03 °C; weak evidence, since 10 lead tests were run).
- **How:** the attention is still almost even across the 5 analogues (slightly less even than on the LSTM). The
  model doesn't find one analogue much more useful than the others.
- **What this means for the paper:** retrieval helps a model that lacks regional information, and adds nothing
  once the model has it. That answers the evaluator's question honestly, with evidence. The network part of
  the analogue approach, though, is not a source of skill for this task.
- Report: `evaluation_v2/gr_star.md`.

**One more try: Rz, matching on the weather pattern high up (2026-10-17; extra attempt after G-R\*, disclosed)**
- **Idea:** both our models see only weather at the ground. Delhi heatwaves are steered by high-pressure systems
  about 5.5 km up (the "500 hPa" level). That is information neither model has, and the main reason GraphCast is
  so much better is that it sees the whole atmosphere. So Rz finds past days whose *upper-air pattern* over South
  Asia (10–45°N, 40–100°E) matched the last 3 days.
- **Data:** ERA5 500 hPa heights from WeatherBench 2, 1980–2018 only. 16.5 GB were streamed through memory; only a
  20 MB extract was kept (`data/external/`).
- **Screen first** (training years only, no network training; rules written before the data was downloaded). Does
  the pattern add anything *beyond everything C3-hop already sees*?
  - **WBGT: yes, but only a little.** −0.004 °C on all days, with a confidence interval below zero, and it beats
    random past days. Rg adds nothing over the same baseline.
  - **Tmax: no** (−0.002 °C, within noise).
- **Next:** as written down, only the WBGT model gets trained (C3-hop + Rz, about 2 hours), then it is judged by the
  same three conditions. Honest expectation: the gain is small, and the heatwave-day test can only see about
  0.12 °C, so passing is unlikely. Report: `evaluation_v2/synoptic_screen.md`.
- **Rz result (2026-10-18): fails the rule, but it is the first retrieval that helps the graph model at all.**
  - **All days:** WBGT error is about 1% lower (−0.023 °C, confidence interval below zero). It beats random past
    days and beats Rg, and the gain is largest 2–4 days ahead. The model's attention is also more selective than
    with Rg. All of this fits: the upper-air pattern is information the model didn't have, and it matters most
    a few days ahead.
  - **Heatwave days:** no gain (+0.004 °C). The rule requires one, so the final WBGT test model stays C3-hop alone.
  - **Practical limit:** the upper-air files we used stop at the end of 2021. The locked test period runs to
    2026, so Rz could only be tested on 2019–2021 unless we find another source.
  - Report: `evaluation_v2/rz_gate.md`.
- **Two more tries (2026-10-18), both no:**
  - **The upper-air pattern given to the model directly** (screen only): clearly better on ordinary days for both
    WBGT and Tmax, but no gain on WBGT heatwave days.
  - **Retrieval for heatwave warnings:** "of the 20 most similar past situations, how many became heatwaves?",
    blended into the warning probability. No improvement for either Tmax or WBGT. (The WBGT warning itself is very
    weak: it almost never says "more likely than not".)
  - **The humid-air screen (2026-10-19), last try: no.** 12 new points east and south-west of Delhi, where humid air
    comes from, were tested as direct input, as retrieval (Rh), and by matching past heatwave starts. None
    improves WBGT heatwave days without hurting ordinary days. (For Tmax, the humid-air points showed a small
    heatwave-day signal in the screen. That is noted, but it wasn't what the test was set up for, so it isn't
    followed up.)
  - **Bottom line of all the extra tries:** no new information, delivered directly or through retrieval, makes WBGT
    heatwave days better than C3-hop alone. The upper-air pattern helps ordinary days a little. The final models
    stay C3-hop.

**Two additions that make the graph model's results richer (2026-10-18; descriptive)**
- **Range forecasts:** besides one number, the model now gives a range, e.g. "likely 34 °C, 1-in-10 chance above
  37 °C".
  - On ordinary days the ranges are honest: the 80% range contains the truth about 80% of the time.
  - C3-hop's ranges beat the Delhi-only model's on all days and on heatwave days, for both Tmax and WBGT.
  - In development, Tmax heatwave ranges still worked (78%); WBGT heatwave ranges missed (24%), because the cold
    bias is bigger than the range. **On the test both missed: 54% (Tmax) and 29% (WBGT).**
  - Report: `evaluation_v2/range_forecasts.md`.
- **What the graph learned:** each upstream point, then whole rings of points, was switched off in turn on all 80
  trained models.
  - **No single point matters on ordinary days.** Its neighbours carry the same information, so the network has
    learned to use the region as a whole.
  - **Whole rings matter a lot.** For Tmax heatwave days, switching off the farthest rings (600–1000 km away)
    costs over 1.3 °C.
  - **On heatwave days the forecast leans most on the far-western desert (Thar, Pakistan),** which is exactly where
    Delhi's hot, dry air comes from. That is consistent with the physics, but not proof of it: switching an input
    to its average creates unrealistic weather maps, and the edge-free C2 was not checked the same way.
  - Map: `evaluation_v2/figures/graph_importance.png`; report: `evaluation_v2/graph_explain.md`.

**And a second try: correcting the heatwave cold bias with retrieval (2026-10-18; failed, and why matters)**
- **Idea:** on real heatwave days our models forecast far too cold (WBGT about 2.7 °C, Tmax about 1.2 °C too low).
  So for each forecast, find the 20 most similar *past forecasts*, see how wrong the model was on them, and
  correct by that amount. This is a classic weather-forecasting trick (the analog ensemble).
- **Result: it makes heatwave days much worse** (+0.7 °C for Tmax, +0.9 °C for WBGT), and it also loses to the
  simple controls. All days: no change.
- **Why:**
  - When the model *forecasts* a hot day, it is usually too *warm*, mostly false alarms. So the past cases that
    look like today's say "cool it down".
  - On days that *really were* extreme, the model was already too cold, so cooling it makes them worse.
  - This is "regression to the mean". A forecast can't be right on average both for days it *predicts* to be hot
    and for days that *turn out* hot, unless it has new information about which is which.
- **What we learned:** the heatwave cold bias isn't a fixable mistake in the model. It mostly reflects what can't
  be known from the inputs. Only genuinely new information can shrink it, which is why Rz (the upper-air pattern)
  was the right kind of idea.
- **A useful side effect for the warnings:** the corrections cut false heatwave alarms a lot, and they make the
  model's hot-day forecasts more accurate when it does forecast heat. This could matter for the advisory (Phase 6),
  but it is not a retrieval gain. Report: `evaluation_v2/analog_correction.md`.

**Advisory (Phase 6):**
- forecast → rule engine → risk tier (GREEN / YELLOW / ORANGE / RED) → LLM writes the
  advisory;
- every recommended action must come from a verified library of **word-for-word quotes
  from official documents**;
- **health and energy actions** (energy included by team decision 2026-10-06, since official
  energy sources were found: CEA, BEE and Delhi power-company notices);
- **which alert colour unlocks which action (decided 2026-10-13, after the Part E search):** no Delhi document
  maps actions to colours, so we use what the sources literally say:
  - **Colour levels:** IMD's own colour-coded heat warnings. Delhi's plan prints Orange and Red both as ≥ 45 °C, so
    it can't separate them.
  - **The 91 actions with no colour in any source:** shown at **any alert (Yellow and up)**, because Delhi's plan
    lists them for "during a heat alert". Nothing is invented.
  - **30 actions coloured only by Ahmedabad's plan:** used, but each is marked on the page as "precedent from
    Ahmedabad, not Delhi policy". The 12 Delhi/NDMA and 2 IMD colours are used as sourced.
  - An expert can assign levels later (recorded as expert judgement). Stated as a limitation in the paper.
- **How our forecast becomes an alert colour (decided 2026-10-22: options B + D):**
  - **B, IMD-style rules adjusted for area-average data.** A heat-wave day is Tmax ≥ 40 °C and ≥ 3 °C above normal,
    or ≥ 45 °C. A severe day is ≥ 4.5 °C above normal. This is the same definition the models were tested on.
  - **The colours follow IMD's rules for how long the heat lasts,** over the last few observed days plus the 5
    forecast days: Yellow = 2 heat-wave days; Orange = 2 severe days, or 4+ heat-wave days; Red = more than 2
    severe days, or more than 6 heat-wave days in total.
  - **Why not IMD's numbers exactly:** our temperature is an area average, which runs cooler at the peaks than a
    weather station. IMD's "47 °C = severe" could never trigger, and real heatwaves would be missed.
  - **D:** each day also shows the chance of heat-wave conditions.
  - Always labelled "IMD-style, adjusted for area-average data; not an official IMD warning".
  - **In reserve (option C):** convert our forecast to a station-equivalent value using a Delhi station record,
    then apply IMD's rules exactly.
- **"If this happens"** (decision 2026-10-06): actions triggered by something that has already
  happened (a heat-stroke patient, heat deaths) are kept in their own clearly labelled section,
  never mixed with the forecast actions. Clinical steps sit behind a "for health professionals"
  disclaimer;
- **Built 2026-10-26 (parts 1–3, `advisory/`; rules written in `context/decisions.md` first):**
  - **Action library** (`advisory/action_library.json`, built by `python -m advisory.library` from the verified
    source catalogue): 133 actions. 65 are forecast actions, 38 are heat-season preparedness (shown all season,
    whatever the colour), and 30 are "If this happens" (22 of them for health professionals). The 2 low-confidence
    examples from abroad are left out. Each action keeps its word-for-word quote, page and where its colour comes from.
  - **Rule engine** (`advisory/rules.py`): the last 7 observed days plus the 5 forecast days → heat-wave and severe
    days (the B rule) → each run of consecutive heat-wave days gets one colour (Red: 3+ severe days in a row or 7+
    days; Orange: 2 severe in a row or 4+ days; Yellow: 2+ days; a single hot day stays Green). It also carries the
    probability (D) and a separate humid-heat note from our WBGT. **Check on observed 2007–2018 Tmax** (as if the
    forecast were perfect; `advisory/colour_check.md`): 86% of season days Green, 6% Yellow, 4% Orange, 4% Red. The
    hot years 2010 and 2012 get the most Orange and Red; 2011 gets none.
  - **Changed 2026-10-27: forecast days are classified by their probability.** A forecast day counts as a
    heat-wave day when its hot-day probability is at least 37% (the level with the best warning skill on 2007–2018);
    it is severe if the forecast is also 4.5 °C or more above normal. Observed days keep the label rule. Why: "the
    forecast itself crosses the threshold" caught only about a quarter of Tmax heatwave days, so the colours would
    have fired too rarely. On C3-hop's real 2007–2018 forecasts, the advisory now raises an alert in 68% of the cases
    where the observed weather would have (61% before), with 27% of its alerts unconfirmed (22% before). These are
    the years the 37% level was chosen on, so the gain is slightly flattering.
  - **Verifier** (`advisory/verifier.py`): the advisory picks actions **by id**, so the reader always sees the
    library's own text and quote. It is rejected for: a colour that differs from the rule engine, an action below
    its colour or in the wrong section, an inexact quote, a number in the text that isn't in the forecast, a
    missing label (not-an-IMD-warning, Ahmedabad precedent, clinical disclaimer), or IMD alert words used for WBGT.
    A rule-only **template advisory** passes the verifier; it is the comparison for, and the fallback from, the LLM.
    Both versions highlight **at most 8** forecast actions (decision 2026-10-27): the LLM picks its 8; the template
    takes 8 in a fixed order (highest colour first, then public, health, municipal and energy in turn). The rest are
    listed under "More actions". The raters get 4 practice items, one per colour, before the 104 rated items.
- **Part 4, the LLM advisory and its blind rating (2026-10-30 to 2026-11-08; pre-registered in
  `context/decisions.md`):**
  - **The LLM step** (`advisory/llm.py`): `openai/gpt-oss-120b` through Groq. Its reply must match a strict schema.
    It may only pick up to 8 forecast actions by id (from the ones the colour unlocks) and write the summary, one
    sentence per day and the humid-heat note. Code assembles the advisory and the verifier checks it; a rejected one
    gets one repair attempt, then the template is used. All 56 passed the verifier first time.
  - **The rating** (`advisory/rating.py`): 52 forecast cases (13 per colour), each as the LLM and the rule-based
    version, shuffled and coded so the two teammate raters could not tell which was which. The raters made every
    judgment themselves and used an LLM to help write their notes (disclosed). The key and the LLM replies are
    published now that the rating is over.
  - **Result:** the LLM version **fails** the pre-registered rule (it must be no less faithful on questions 1–3), so
    the advisory keeps the rule-based text. Rule-based numbers in brackets:
    - **Supported by the sources: 0% vs 54%.** Every LLM advisory adds advice that no quote backs, such as "stay
      hydrated". All 24 unsupported rule-based items come from one library action, whose quote is too short for its
      text.
    - **Harmful or misleading: 8% vs 0%.** Three LLM advisories highlight fan use on 40–43 °C days, against the
      pack's own warning about fans above 35 °C; one says "RED alert is in force".
    - **Forecast faithfulness: 87% vs 92%; clarity 4.22 vs 4.30 out of 5.** The LLM text is not clearer.
  - **Lessons:**
    - Passing the verifier is not the same as being faithful. It checks numbers, colours, labels and quotes, not
      meaning: unquoted advice, a trend described the wrong way and rounding all got through.
    - Two library fixes are noted for a later version: the outreach action's quote must cover its whole text, and
      fan advice needs a temperature limit.
- **front end** (decision 2026-10-06): one interactive web page (Week 8) with the 5-day chart,
  the alert colours, a click-a-day advisory and the "If this happens" section. Nothing to install;
  it could be upgraded to React later.

**What IMD says about humid heat and warning lead time** (Cowork research Part D, checked
against the saved documents; details in `sources/PHASE6_PART_D_RESULT.md`):
- **IMD's own humid-heat term** is "Hot & Humid Weather": a station's maximum temperature 3 °C
  above normal *together with* above-normal relative humidity (IMD heat-wave FAQ, p.2). It has
  no humidity value and no colour category. IMD launched an *experimental* heat index in 2023
  (PIB, 26 Jul 2023) but has published no thresholds for it.
  → Our humid-heat note must say it comes from **our** physical WBGT and never present a WBGT
  or heat-index threshold as IMD's.
- **Lead time:** since July 2023, IMD issues colour-coded warnings, including heat-wave
  warnings, daily **for the next seven days**. This replaced five days (IMD FAQ), and before
  that four days for the 2017 heat-warning system (NDMA 2019, NCDC 2025). Our 5-day forecast is
  inside IMD's horizon; it adds detail, it does not go beyond it.
- **No documented Delhi humid-heat events before 2019** were found in IMD, government or
  peer-reviewed sources. So the WBGT label cannot be checked against official events; this is a
  stated limitation. (A 2022 paper by IMD authors notes Delhi's heat stress is lower than
  Chennai's because Delhi is less humid.)

### 9.2 Why retrieval didn't help, and what could (retrieval study, 2026-11-11; branch `retrieval-improvements`)

**Why this study:**
- Our mentor asked (meeting 2026-11-09) why our retrieval failed when the papers we based it on report gains, and
  whether another kind of retrieval could work.
- Every step's rules and predictions were written down and pushed before it ran (`context/decisions_retrieval.md`).
- Development years 2007–2018 only. Code: `retrieval_study/`; reports: `retrieval_study/results/`.

**The two reference papers, and what they actually tested:**
- **RAFT** (Han et al. 2025, arXiv 2505.04163):
  - It finds past stretches of the same series whose *shape* matches the input, and gives a straight-line model the
    *changes* that followed them.
  - Its gains are on hourly and 15-minute data (electricity, traffic), predicted 96–720 steps ahead.
  - On its one daily dataset (exchange rates), and on its weather data, it was not the best model.
- **Deznabi, Kumar & Fiterau 2025** (arXiv 2510.16695):
  - It retrieves *other weather stations at the same moment*, for a place with no history of its own.
  - That is what our graph model does with its 27 upstream points, and it is where our confirmed gain (H1) comes
    from. We replicated this paper rather than contradicting it.

**The experiment, an "information ladder":**
- The same retrieval is added to a straight-line model that knows more and more:
  - B0: only the target's last 14 days;
  - B1: + the season;
  - B2: + all Delhi inputs;
  - B3: + the region.
- Two retrievals are tested: RAFT exactly as published, and our own (R0). Each is compared with no retrieval and with
  random past days.

**What we found (step 1):**
- **Retrieval helps only when it brings information the model lacks.**
  - Our own retrieval cuts the B0 model's error by about 0.15 °C (6%), and beats random past days.
  - Give the model the season directly and the gain vanishes.
  - With all Delhi inputs, or the region as well, retrieval changes nothing (less than 0.002 °C).
  - The same holds in both families.
- **RAFT adds nothing at any level, not even to the B0 model.** Its key ignores the temperature level, and the
  *shape* of the last 14 days says nothing useful about the next 5 days' changes.
- **A similar past barely means a similar future here.** How alike two past fortnights are predicts how alike their
  next 5 days were with a correlation of only 0.02–0.08. RAFT reports 0.60 on its data. This turned out to be a coarse
  measure: ECMWF's forecast as the key scores only 0.09–0.16, yet works well (step 5 below), so it is supporting
  evidence only.
- **The right examples exist but can't be found.**
  - For each day, the pool does hold 5 past windows whose next 5 days really matched. Using them would give errors of
    0.3–0.4 °C.
  - But nothing in the last 14 days points to them: our keys rank them at chance (the 52nd–60th percentile).
- **The "cold days" explained.** On heatwave days the analogues' futures are 1.6–3.6 °C (Tmax) and 4.4–4.9 °C (WBGT)
  too cold.
  - It is not that the past has no days that hot: it always does.
  - It is only slightly that the analogues start cooler.
  - Mostly, windows that look like today were usually followed by ordinary days. The last 14 days at Delhi don't
    tell a coming heatwave apart. This is regression to the mean.
- **RAFT's add-on to our trained networks carries no information.** Its only effect was a constant correction,
  which random retrieval gave equally, and that correction made heatwave days worse.
- Report: `retrieval_study/results/step1.md`.

**The positive control (step 1e): is our RAFT code simply broken?**
- The test: the same RAFT code, run where its paper's gains come from. That is Delhi's *hourly* temperature with a
  short input window, forecasting the next 48 hours.
- **It works there.**
  - With a 12-hour window, RAFT cuts the error by 7% (0.145 °C) and beats random past windows clearly.
  - With a 96-hour window, which already contains the daily cycle, the gain is five times smaller.
  - Telling the model the time of day directly roughly halves the gain again.
- So retrieval pays off when the input can't see the cycle that repeats, and retrieval supplies it. In our daily task
  the cycle that matters (the season) is given to the model directly, so retrieval has nothing left to add.
- A July 2026 study (Cakiroglu et al., arXiv 2609.20193) reports the same pattern across benchmarks: retrieval's
  benefit follows the input window relative to the dominant cycle.
- Report: `retrieval_study/results/step1e.md`.

**Step 2: can retrieval help our best model (C3-hop)?**
- **Skipped, because step 1 already answered them:**
  - RAFT inside C3-hop: RAFT added nothing anywhere.
  - A bigger pool of past examples from other places: the pool isn't short of hot days.
  - A learned similarity on the same inputs: there is no information left to find.
- **Screened:** the two kinds of retrieval that bring something C3-hop doesn't see, and retrieval for ranges. Each was
  checked twice: does it add information to a straight-line model that sees roughly what C3-hop sees, and does it
  tell us anything about C3-hop's own errors?
- **Upper air (Rz, matching on the 500 hPa pattern): the only one that helps, and only a little.**
  - WBGT on ordinary days: about 0.5–1% better. The full C3-hop + Rz model, trained in October, gave −0.023 °C.
  - Nothing on heatwave days, and nothing for Tmax.
  - **The same upper-air information given directly does much more:** −0.038 °C (Tmax) and −0.046 °C (WBGT) on all
    days, and −0.12 °C on Tmax heatwave days in the straight-line screen.
  - So retrieval is a weak way to deliver information, not a source of it.
- **Season-to-date (the last 60 days): nothing.** Weather beyond the last 14 days isn't missing information.
- **Ranges from the most similar past situations: worse on heatwave days.** They catch the truth 70% (Tmax) and 15%
  (WBGT) of the time, against 79% and 41% for ordinary ranges. Similar-looking past situations were mostly ordinary
  days with small errors, so the ranges get narrower exactly when they should widen: regression to the mean again.
- Report: `retrieval_study/results/step2.md`.

**Step 4: the upper-air pattern given to C3-hop directly (not retrieval)**
- **The test:** C3-hop exactly as frozen, plus 10 numbers per input day that sum up that day's 500 hPa pattern over
  South Asia (its first 10 principal components). Nothing else changes. 10 seeds × 4 folds, both families.
- **It helps in both families, more than the straight-line screen suggested:**
  - WBGT: 2.248 → 2.165 °C on all days (−0.083, about 4%), at every lead. Retrieval of the same pattern (Rz) gave
    only −0.023; the direct input beats it by 0.059 °C.
  - Tmax: 2.065 → 2.008 °C (−0.057, about 3%), growing with lead.
- **Heatwave days:**
  - Tmax: 1.83 → 1.60 °C (−0.22, about 12%), and less cold (bias −1.25 → −0.98 °C). This is the project's first
    heatwave-day gain with its CI below 0. But it rests on only 11 year × season clusters and is one of many
    comparisons, so new data must confirm it. One new season (2027) adds too few clusters for a CI, so on its own
    it would be a descriptive check.
  - WBGT: no detectable gain (−0.07 °C, CI includes 0).
- **Is it the information, or just more inputs?** The check: the same run with each year's upper-air numbers taken
  from a different year (same calendar dates, so the season is kept).
  - In both families the shuffled model is no better than plain C3-hop (WBGT 2.245 vs 2.248 °C; Tmax 2.085 vs
    2.065 °C, within noise), and the real input beats it: by 0.080 °C (WBGT) and 0.077 °C (Tmax) on all days.
  - On Tmax heatwave days it beats the shuffled model by 0.22 °C too (same 11-cluster caveat), and the shuffled model
    stays as cold as C3-hop (bias −1.20 °C). So it is the right day's upper air that helps, not more inputs.
- So the upper air is information C3-hop lacks, and given directly it is used far better than through retrieval.
- Caveat: the 500 hPa data we have end in 2021, so of the test years only 2019–2021 can be checked (step 6).
- Report: `retrieval_study/results/step4.md`.

**Step 6: the same model on 2019–2021 (post-test, descriptive)**
- **The test:** step 4's model trained once more, as the test models were (fit 1980–2016, early stopping on
  2017–2018), and scored on the 2019–2021 windows. These are the test years with 500 hPa data. It is compared with
  C3-hop's own test forecasts on the same windows and seeds.
- **The gain holds, and did not shrink:**
  - WBGT 2.276 → 2.187 °C on all days (−0.089);
  - Tmax 2.239 → 2.156 °C (−0.083).
  - Both are about 4%, at every lead.
  - We had predicted a smaller gain than on the development years. That prediction failed, in the model's favour.
- **Heatwave days:** lower error in both families (Tmax −0.39 °C, WBGT −0.16 °C), but on 3–5 year × season clusters.
  That is too few to conclude anything.
- **Still descriptive:** the one-time test already used these years, and 9 clusters make the CIs fragile. Only new
  years could confirm it. The 2027 season was dropped (2026-11-29), so the one further check left is 2022–2026 with
  fresh 500 hPa data, and that would be descriptive too.
- Report: `retrieval_study/results/step6.md`.

**Step 5: retrieval keyed on ECMWF's own forecast (Tmax, 2016–2018; descriptive, one fold)**
- **The test:** the classic weather-forecasting use of retrieval, the analogue ensemble. For each day, find the 20
  past days when ECMWF's forecast for Delhi looked most like today's, and average what really happened on them.
- **It works:** 26% lower error than C3-hop on all days (1.47 vs 1.97 °C), better at every lead, and less cold on
  heatwave days (1.54 vs 2.02 °C). Random past days do far worse (2.66 °C).
- **But the forecast does the work.** It only ties ECMWF's own forecast after a simple correction (1.59 °C, the
  difference within noise); the retrieval mainly removes the forecast's cold bias.
- So the same retrieval that adds nothing with Delhi's past as the key gives a large gain when the key is a forecast:
  the information principle again.
- Report: `retrieval_study/results/step5.md`.

**Step 7: a learned retrieval key (2026-11-29; pre-registered, development folds)**
- **The test:** the standard RAG technique we had not tried, a retriever trained for the job.
  - A small network turns each 14-day window into 16 numbers. It is trained so that windows whose next 5 days really
    matched land close together.
  - Each window is looked up with a network that never trained on its year.
  - It is added to the step 1 ladder, beside random past windows.
- **It finds the right windows far better.** It ranks the truly matching windows at the 72nd (Tmax) and 76th (WBGT)
  percentile, against the 52nd–60th for our hand-made keys (50 = chance).
- **It helps the straight-line model even when that model sees everything** (B3): −0.014 °C (Tmax) and −0.005 °C
  (WBGT). That is small, but both CIs are below 0.
  - With Delhi's inputs but not the region (B2): −0.060 and −0.075 °C.
  - Random windows add nothing. Heatwave days show no gain.
- **So our step 2 argument was wrong as stated.** We had said a key learned on the same inputs could add nothing.
  - A likely reason it can, not yet tested: averaging the 20 most similar windows is a nonlinear function of the
    inputs, which a straight-line model cannot build.
  - C3-hop is a network and may already have it. Step 8 tested this: the key adds nothing to C3-hop.
- Report: `retrieval_study/results/step7.md`.

**Step 8: the learned key with C3-hop (2026-11-29 to 2026-12-01; pre-registered, development folds)**
- **Stage 1, a quick screen:** does the learned key say anything about C3-hop's errors? A straight-line correction is
  fitted from the key's retrieved values to C3-hop's errors on its saved forecasts. It is compared with the same
  correction built from random past windows. No network is trained.
  - **Tmax passes, by the smallest margin:** −0.0024 °C against random windows, with a CI that just clears zero
    ([−0.0046, −0.0001]). That is about 0.1% of C3-hop's error. A correction for testing two families would remove
    it (not part of the rule).
  - **WBGT fails:** −0.0008 °C, and the CI includes 0.
  - Neither correction beats C3-hop alone. Both make heatwave days worse, as every such correction has, because they
    pull the forecasts toward ordinary days.
- **Stage 2, C3-hop trained with the key** (Tmax only, as the rule says; 40 networks, about 4.3 hours). The key's 5
  values become extra inputs on each of the 14 input days.
  - **It does not help:** all days 2.065 → 2.071 °C, +0.006 [−0.017, +0.028]. Every lead is within 0.015 °C of
    C3-hop.
  - Heatwave days look a little better (−0.063 °C), but the CI is wide ([−0.216, +0.091], 11 clusters), so this is
    not evidence of a gain.
  - The random-window control runs only if the key helps, so it was not needed. Our prediction (any gain below
    0.014 °C) held.
- **So:** the learned key finds better windows (step 7), but C3-hop already has what those windows tell it. Step 8 is
  complete.
- Report: `retrieval_study/results/step8.md`.

**Step 9: retrieval 2–3 weeks ahead (2026-12-01; pre-registered, development folds)**
- **The test:** the straight-line model forecasts the weekly mean of Tmax and WBGT for weeks 1, 2 and 3. Three keys
  are added at each information level, each against random past windows:
  - RAFT's shape key, built from the inputs;
  - the upper-air pattern (Rz);
  - the last 60 days (LW).

  A new level, B4, gets the upper-air pattern and the last 60 days directly.
- **Little is predictable at 2–3 weeks:** the best model is only 2–6% better than climatology. Damped persistence and
  a forecast from the season and the upper air (the "Ratnam-style" baseline) beat climatology in both families.
- **A longer horizon creates no retrieval gain (as predicted):** RAFT adds nothing at any level that knows the season,
  and no key's gain grows from week 1 to week 3.
- **The upper-air key does not deliver what the upper air knows** (the prediction that it would failed):
  - Given directly, the upper-air pattern and the last 60 days help Tmax: −0.031 °C, narrowly.
  - Retrieving on the same pattern adds nothing once the model knows the season.
  - The direct route also beats retrieval on that pattern: by 0.051 °C for WBGT (CI above 0) and 0.025 °C for Tmax.
- **Retrieval helps only the model that does not know the season**, as at 1–5 days (step 1).
- **So:** the principle holds at longer leads too. Retrieval helps only where the model lacks the information, and
  even then it is a weak channel.
- Report: `retrieval_study/results/step9.md`.

**What this means for the paper:**
- **The contribution is the explanation.** It is backed by three main kinds of evidence (the information ladder, the
  positive control and the oracle analogues) and one contrast case (the forecast-keyed analogue ensemble, which works).
- **When retrieval helps:** only when the past examples carry information the model's own inputs lack. RAFT's
  benchmarks (short windows on data with a daily cycle) are such a case. So is Deznabi et al.'s location with no
  history, which is what our graph does.
- **Why it doesn't help ours:** Delhi's daily heat, 1–5 days ahead, from inputs that already include the season and
  the region, is not such a case.
- **The one exception does not reach our best model:** a key learned for the job (step 7) finds the right windows.
  It helps the straight-line model a little even with every input. But it adds nothing to C3-hop (step 8): the quick
  screen found almost nothing, and C3-hop trained with the key changed by +0.006 °C on all days (the CI includes 0).
  The network already has what the search finds.
- **At 2–3 weeks too (step 9):** a longer horizon creates no retrieval gain. The upper-air information that helps Tmax
  there is used better when given directly than through retrieval.
- **What could help heatwave days:** information that tells a coming heatwave apart. The upper-air pattern is the
  only candidate that showed any. Given to C3-hop directly (step 4), it cuts the error in both families and, for
  Tmax, on heatwave days too (fragile; to be confirmed). It keeps its all-day gain on 2019–2021 (step 6,
  descriptive). Through retrieval it did little.

---

## 10. Ground rules (why the results can be trusted)

1. **Test lock:** the 2019+ test period was scored once, on 2026-10-19, after the protocol was frozen as the git
   tag `test-lock`. `training/test_lock.py` refuses to read 2019+ data unless the code is exactly the frozen code.
   The automated tests use synthetic test-period rows, check every refusal condition on a throwaway repo, and
   re-derive H1–H4 from the committed test forecasts; `data/TEST_MANIFEST.json` fingerprints the test outputs.
2. **Frozen v1:** data, window index and v1 models are fingerprinted
   (`data/MANIFEST.json`, git tags `v1-frozen`, `v1-frozen-ra`).
   `scripts/make_manifest.py --check` must say "Manifest OK".
3. **One change per run:** every run differs from its parent in one thing, so any gain
   has one cause.
4. **Hold up against the simple baselines first:** a control must not be significantly worse than damped
   persistence over all days (the G2 floor), not just look good on heatwave days.
5. **10 seeds and proper statistics** for every decision, with cluster-based tests and
   rolling folds.
6. **Every run is logged** in `registry/runs.csv`: config, data and code fingerprints, git
   commit, seeds, threads, and skill against climatology and persistence on the same
   target.
7. **Automatic checks on every push (CI)** (`.github/workflows/ci.yml`). GitHub runs:
   - the full test suite, the frozen-v1 and test-run manifest checks, and the test lock, on Windows with the
     exact pinned package versions;
   - a scan of the whole git history for leaked secrets (gitleaks);
   - a check of the pinned packages for known vulnerabilities (pip-audit).

   A red ✗ next to a commit on GitHub means something broke: fix it before training on
   that commit. CI only reads the repo; it never changes code, data or models.

---

## 11. Where things are and how to run them

| Folder | What's in it |
|---|---|
| `data/`, `datasets/`, `datasets_v2/` | Raw ERA5 (v1), daily tables (v1, v2) |
| `splits/` | Frozen window index |
| `pipeline/` | v2 data: heat-stress formulas, climatology, labels v2, v2 downloader |
| `retrieval/` | Feature vectors, FAISS index, analogue search |
| `models/` | LSTM, retrieval LSTM; `frozen/` holds the v1 checkpoints |
| `training/` | v1 training scripts (unchanged), `folds.py`, `train_unified.py` (v2) |
| `evaluation/`, `evaluation_v2/` | Statistics, baselines, comparison reports |
| `configs/` | One JSON file per v2 run |
| `predictions_test/`, `evaluation_test/` | The one test run's forecasts and its report |
| `post_test/`, `predictions_post_test/`, `evaluation_post_test/` | Analyses run after the test (foundation models, extras) |
| `registry/` | Every run: development (`runs.csv`), tuning, and the test (`test_runs.csv`) |
| `sources/` | Phase 6 source research: our catalogues and results (the official PDFs are not committed) |
| `tests/` | About 400 automated checks (`.venv\Scripts\python.exe -m pytest -q`) |
| `context/` | Running notes: progress, decisions (some older files are marked historical) |
| `docs/` | This guide, the models explainer, the protocol, known deviations, the glossary, the plan |
| `.github/` | CI (automatic tests and security checks on every push) and Dependabot |

Setup and commands: the README (`../README.md`). Always use the project's virtual environment (`.venv`); nothing
is installed globally.

---

## 12. Open items

Updated 2026-12-01. The forecasting research is complete: the protocol was frozen and the test run, §9.0. The
critical reviews of 2026-10-22 were addressed: claims corrected, frozen-code issues disclosed in
`KNOWN_DEVIATIONS.md`, and the test lock and test outputs now checked automatically.
- **The retrieval study** (§9.2), on the branch `retrieval-improvements`: why retrieval did not help, and what could.
  This is the mentor's priority (2026-11-09).
  - Done:
    - steps 1 and 2;
    - step 4: C3-hop given the upper-air pattern directly, with its shuffled-year check in both families;
    - step 5: the analogue ensemble keyed on ECMWF's forecast;
    - step 7: a learned retrieval key;
    - the one-page note for the mentor (Claude Docs, "Retrieval study: one-page note");
    - the mentor doc of every retrieval technique tried (Claude Docs, "Retrieval techniques tried: algorithms and
      results", 2026-11-29).
  - Step 4 is not retrieval. The 500 hPa data we have end in 2021, so testing it on 2022–2026 needs fresh
    upper-air data.
  - Step 6 (2026-11-24, pre-registered, descriptive): on 2019–2021 the upper-air input keeps its all-day gain,
    about 4% in both families (WBGT −0.089 °C, Tmax −0.083 °C; 9 clusters, fragile).
  - The 2027 season (P3-6) was dropped on 2026-11-29: there is not enough time to wait for it. So the upper-air
    model stays a descriptive result, and the 2019–2026 test remains the only locked test.
  - Step 7 (2026-11-29, pre-registered): a learned retrieval key finds far better-matching windows. It helps the
    straight-line testbed even with every input (Tmax −0.014, WBGT −0.005 °C), so the "nothing left to add" argument
    failed as written.
  - **Step 8: the learned key with C3-hop (complete 2026-12-01).** The quick screen (2026-11-29) passed for Tmax by
    the smallest margin (−0.0024 °C against a random add-on; the CI ends at −0.0001) and failed for WBGT. C3-hop
    trained with the key for Tmax did not improve: +0.006 °C [−0.017, +0.028] on all days, so its control was not
    needed. The learned key adds nothing to our best model.
  - **Step 9: retrieval 2–3 weeks ahead (complete 2026-12-01).** The longer-lead prediction, on the straight-line
    testbed with the development years: weekly means for weeks 2 and 3 (week 1 as the reference), against
    climatology, damped persistence and a forecast from the season and the 500 hPa pattern (our definition of the
    plan's "Ratnam-style" baseline).
    - Held: the horizon alone creates no gain (RAFT adds nothing); the upper-air and 60-day information helps when
      given directly (Tmax only, −0.031 °C, narrowly); direct use beats retrieval on the same pattern; and little is
      predictable at week 3 (the best model is 2–5% below climatology).
    - Failed: the upper-air key helps a model that lacks the upper air. It adds nothing once the season is known.
  - Next, from the journal plan (Claude Docs, "Research Positioning and Journal Plan") and the heat-stress proposal
    (2026-11-22):
    - more cities (Jaipur and Nagpur): set aside by the user on 2026-11-29, so "one city only" stays a stated
      limitation;
    - a pre-registered prediction at longer leads: weekly-mean anomalies 2–3 weeks ahead, against climatology,
      damped persistence and a Ratnam-style baseline. GNA (Uhse 2026, arXiv 2609.36281) already states the
      principle on benchmark data, so ours is its pre-registered physical test. Pre-registered as step 9
      (2026-12-01).
- **The papers** (decided 2026-11-24; updated 2026-12-03 and 2026-12-04):
  - The lead paper stays "When does retrieval help a weather forecast?".
    - The journal is not chosen yet; every option in the journal plan stays open (2026-12-04).
    - The IEEE conference format in Overleaf is for showing the mentor for now.
  - There is no separate heat-stress paper or study (decided 2026-12-03 and 2026-12-04). The heat-stress analyses on
    the branch `experiments-v2`:
    - their protocol is `docs/PROTOCOL_V2.md`, they have their own test lock (`test-lock-v2`), and their results are
      in `results_v2/`;
    - they cover fixed work windows, missed alerts, and a warning trigger with a guaranteed miss rate, in Delhi,
      Ahmedabad and Chennai.
    - On 2026-12-01 the branch, with the proposed amendments A7–A9 (`v2-station-fix`), was merged into
      `retrieval-improvements`, and with it into `main` on 2026-12-04. `experiments-v2` itself is untouched, and the
      amendments stay proposed.
- **Heat-stress items retired** (2026-11-24): `experiments-v2` covers all of these, so they are not run here (DROPPED
  lines in `context/decisions_phase3.md`):
  - our planned alert-miss and unsafe-hour analyses;
  - forecasting unsafe hours;
  - P3-4 (conformal ranges with the cost-loss value).
  - What we added (done 2026-11-29): two proposed amendments to the `experiments-v2` analyses, on the branch
    `v2-station-fix` (`experiments-v2` itself is untouched):
    - **A8: the four `experiments-v2` station analyses rerun unchanged on the rebuilt station records**
      (`results_v2_fix/station_isd/comparison.md`).
      - The window test (H-A) has all 12 seasons of 2007–2018 again, where cutting the files at 2010 left 4.
      - Its primary difference just clears zero (+0.0037 [+0.00006, +0.0074]). But by its registered rule
        (Holm-corrected with H-C and E5) it stays not supported: p 0.047, adjusted 0.094 (registered: 0.082 and 0.164).
      - Delhi's ERA5-minus-station gap is −0.56 °C (registered −0.71).
    - **A9: the `experiments-v2` warning trigger (E5) fed ECMWF's WBGT forecasts instead of C3-hop's, 2024–2026,
      descriptive**
      (`results_v2_fix/ecmwf_trigger/report.md`).
      - All the triggers miss about 20% of rest-heavy days, as designed, but ECMWF's raise fewer false alarms.
      - IFS's Peirce score is +0.49 to +0.56 at leads 2–5, against C3-hop's +0.45 to +0.47 and persistence's +0.41
        to +0.47.
      - At lead 1 persistence stays slightly ahead of IFS (+0.62 against +0.58). AIFS (2025–2026) leads at every
        lead, +0.54 to +0.65.
- **Order of work** (2026-11-24):
  1. Step 6 (done).
  2. The station rebuild for Safdarjung, Palam, Ahmedabad and Chennai (P3-7): done (2026-11-27), with the
     Safdarjung station check rerun and the humidity check.
  3. Step 8 (the learned key with C3-hop): done (2026-12-01, no gain). Step 9 (longer leads): done (2026-12-01).
     More cities are set aside (2026-11-29).
  4. The ECMWF-based trigger: done (A9, 2026-11-29, above).
  5. The blend with ECMWF's forecasts: done (P3-2, 2026-12-01, below). A follow-up that would switch the blend off
     on forecast-hot days was considered and skipped (user, 2026-12-01): standard methods, too little data to test.
  6. The merge into `main`: done (2026-12-04). At submission: the licence check and the code release.
- **Phase 6, the heat advisory:** library, rule engine, verifier, the LLM step and its blind rating are done. The
  LLM version failed the rating, so the advisory uses the rule-based text (§9, Part 4). Left:
  - the demo page (the two teammate raters, on their own branch);
  - the two library fixes.
- **Phase 3 extras**, on the branch `phase3-extras`, pre-registered in `context/decisions_phase3.md`. Parked after the
  mentor's feedback; main was merged into the branch on 2026-11-12.
  - Done: the comparison with the IFS, AIFS and GFS forecasts.
  - **The corrector and blend (P3-2, 2026-12-01; post-test, descriptive, 6–9 clusters)**, in
    `followup/results/corrector.md`:
    - Subtracting each model's average error over the last 60 days fixes the biased global models: GFS Tmax 3.73 →
      2.36 °C, AIFS Single Tmax 1.89 → 1.39, GFS WBGT 2.65 → 2.12 (CIs below 0). IFS is barely biased and gains
      little.
    - Blending in C3-hop lowers ECMWF's all-day error by 4–8%, but makes heatwave days worse (WBGT +0.27 to +0.40
      °C), so by the registered rule C3-hop adds information only to GFS Tmax. C3-hop is too cold on heatwave days
      (it regresses towards normal), and the blend's weight is fitted mostly on ordinary days.
    - The best forecasts here are AIFS Single blended: 1.31 °C (Tmax) and 1.56 °C (WBGT) on all days, against
      C3-hop's 2.27 and 2.26.
    - For the paper this is context, not a contribution: it answers "why not just use ECMWF?" honestly.
    - **Against the station (P3-3 (iii), 2026-12-01; `followup/results/station_blend.md`; to August 2025, 6
      clusters):** the station changes no conclusion.
      - No model changes order with C3-hop.
      - C3-hop still adds only to GFS: −0.368 °C [−0.685, −0.051] at Safdarjung.
      - Blending it into IFS makes station heatwave days colder: IFS's mean error there goes from −0.46 to −0.79 °C.
      - The bias correction pulls the forecasts towards ERA5, which runs about 0.9 °C below Safdarjung, so its gains
        shrink against that station.
  - The Safdarjung station check found the public station file misdated after 2010. Decided 2026-11-12: rebuild its
    daily maxima from NOAA's hourly station reports (ISD), under its own pre-registration. On 2026-11-21 Palam (the
    airport station) was added as a second station.
  - **The station rebuild (P3-7, pre-registered 2026-11-25)**, in `followup/results/station_rebuild.md`:
    - Built from NOAA's ISD reports for Safdarjung, Palam, Ahmedabad and Chennai (173 of 184 station-years exist).
      Ahmedabad and Chennai were added because the public files `experiments-v2` uses for them have the same fault
      (Chennai) or are nearly empty after 2010 (Ahmedabad).
    - Safdarjung's maximum-thermometer reading matches the public file on 1980–2008, when that file was right.
      From 2016 the reading is mostly missing, so those days are filled from the next morning's 24-hour maximum,
      which matched it to 0.02 °C on the days both exist. This fill was decided after the first results and is
      labelled as such.
    - Ahmedabad and Chennai are correct to 30 April 2013, when their 12-hour readings stop (840 days of
      2011–2015, none after). Palam has only its hourly readings, from 2002.
  - **The Safdarjung station check rerun on the rebuilt record (2026-11-27; post-test, descriptive)**, in
    `followup/results/station_check_isd.md`:
    - The ranking of our models does not change when the station is the truth: no clear change in 27 comparisons.
      C3-hop stays ahead of the Delhi-only LSTM (−0.121 °C [−0.215, −0.026]) and level with ridge_hw5 (−0.025
      [−0.097, +0.047]). The misdated file had seemed to put ridge_hw5 ahead.
    - On the station's heatwave days C3-hop is 2.22 °C too cold. ERA5's own coldness explains 22% of that, not the
      76% the misdated file suggested; the rest is the model's.
    - ERA5 is 0.88 °C colder than the station in 2019–2025, against 0.41 °C before 2011. The gap steps in 2011, and
      these data cannot show why (a change at the station, around it, or in ERA5).
  - **The humidity check (2026-11-27; descriptive)**, in `followup/results/station_humidity.md`. It asks whether the
    jump in ERA5's humidity around 2000–01, found in the premise report, is real or an artefact of the reanalysis.
    - As registered it needed hourly dew point, which Safdarjung never had. So, by a change written before any
      dew-point value was read, it uses Safdarjung's eight 3-hourly readings a day, with ERA5 taken at the same
      moments.
    - ERA5 − station was +0.01 °C in 1990–1999 and −0.49 °C in 2002–2011: a change of −0.50 °C [−0.83, −0.20].
      Over 1980–2018 the station's dew point rose 0.97 °C per decade and ERA5's 0.71.
    - So the station shows the jump too, and a bigger one: against Safdarjung, ERA5's humidity rise is not an
      artefact; if anything ERA5 rises less. A station's own record can change too, so this does not show which
      record is right.
    - Palam is not usable for this: its dew point jumps by 4.3 °C when its reports change type at the start of 2016.
  - Decided 2026-11-21: the corrector and blend on top of global forecasts is kept without its GraphCast 2020 part;
    conformal ranges are kept, with reliability tables added; the benchmark is dropped. The prospective 2027 season
    was to be kept only if the upper-air model became the paper's main model. It was dropped on 2026-11-29.
  - Decided 2026-11-24: the station rebuild also covers hourly temperature and dew point (which checks ERA5's
    humidity around 2000–01) and daily minima. NOAA's station list confirms both stations; both records end on
    2025-08-24, so ISD has no 2026.
  - Later on 2026-11-24, P3-4 was dropped (covered by `experiments-v2`).
- **The papers.** The README has the results, run instructions and data notes. Target journals, the fixes before
  submitting and where each item stands: the journal plan (Claude Docs, "Research Positioning and Journal Plan",
  updated 2026-12-04). The retrieval study and the phase 3 work were merged into `main` on 2026-12-04; the code
  release (Zenodo DOI) still needs a check of the data licences.
  - The lead paper was drafted on 2–4 December 2026 in Claude Docs, with a Google Docs copy. The figures and the
    locked-test table come from `python -m paper.make_figures` and `paper/make_tables.py`, checked by
    `tests/test_paper_figures.py` and `tests/test_paper_tables.py`. It has 28 verified references.
  - On 2026-12-04 it was converted to IEEE conference format (IEEEtran) for Overleaf, and the team now edits it
    there. The generated copy is in `paper/overleaf/`. The IEEE format is for showing the mentor for now; the
    journal is not chosen yet.
- Optional, each needs a decision: a tuned Delhi-only LSTM (to remove the tuned-vs-untuned caveat on H1); a ridge on
  C3-hop's full inputs (a like-for-like H3 check); Chronos-2 with Delhi's other variables as inputs. Checked
  2026-11-29: none of the three has been run. The tuned `U1` is the LSTM given all 28 points, not the Delhi-only one.
  The two ridges see only the upstream points' Tmax. Chronos-2 was given one series.
- Older items are done: v2 data, controls, labels, upstream download, sources (Parts A–E), tier mapping.

---

## Change log

| Date | Change |
|---|---|
| 2026-10-04 | First version: v1 results, Week-1 findings, v2 data/labels/folds/trainer (Week 2). |
| 2026-10-05 | Added CI (tests, frozen-v1 check, secret scan, dependency audit), ground rule 7. |
| 2026-10-05 | v2 download verified; upstream downloader (27 NW India / Pakistan points) added. |
| 2026-10-05 | Acceptance heatwaves sourced (Part C): windows updated, evidence level stated per event. |
| 2026-10-05 | §9.1: how RAG helps the DSTGNN and how we prove it (design, controls, current status). |
| 2026-10-05 | WBGT models switched to physical WBGT + WBGT label (with conditions); 15 pre-registered improvement runs started. |
| 2026-10-05 | Physical (Liljegren) WBGT built, crediting Liljegren/Argonne and Kong & Huber; BoM claim corrected (2–3 °C, not 6); WBGT label (97.5th pct); Week-3 G2 results. |
| 2026-10-06 | 15 improvement runs done; hot_weight is the lever; controls A1prime_hw5 / A2Lr_hw5 (disclosed deviation from the rule); §8.3 corrected: the label in use is physical WBGT, 95th pct; CI made robust to runner CPU differences. |
| 2026-10-06 | Part D (IMD humid-heat wording, 7-day lead time) in §9; fold-aware retrieval R0/R0-rand/R1 built and pre-registered (G3 rule), runs started; DSTGNN skeleton passes G-D1. |
| 2026-10-07 | R1-rand added and run; G3: no retrieval rung helps yet (Tmax or WBGT), independently reviewed; Week 4 continues with R2–R4 and mechanism checks. |
| 2026-10-07 | Retrieval information check: analogues add no information beyond the query's own inputs, so tuning the network's use of them won't help. |
| 2026-10-07 | Rg (regional-pattern retrieval) added after G3: WBGT −2% error on all days and beats random analogues; extreme-day condition missed (p = 0.11), so G3 still none; reviewed. |
| 2026-10-07 | Physics head chosen (exact formula, per cell at each cell's peak hour); graph runs C2–C4a + U1 started (G-D4 passed); R2–R4 screened: R2 passes, R3/R4 add nothing over Rg. |
| 2026-10-08 | Independent ML review: ridge baseline, bias split / recalibration / hot-day Brier added; backbone rule amended (C2 eligible, user approves the final pick); physics-head robustness fixes queued; test protocol drafted. |
| 2026-10-08 | Graph runs done: G-D3 says U1 (graph not worse than U1 for Tmax, 0.08 °C worse for WBGT); edges hurt, the edgeless C2 is best. One tuning round started (C3, U1, and the post-result arm C3-pool); then PH_lstm and R2. |
| 2026-10-12 | Tuning round, C3-hop, physics head and R2 done. Final backbone: C3-hop (your choice over the U1 tie-break; disclosed); edges add no skill over pooling; physics head dropped by its keep rule; R2 fails G3. |
| 2026-10-13 | GraphCast yardstick (2018, Tmax, paper only): GraphCast 1.15 °C vs C3-hop 1.98 °C RMSE; descriptive. |
| 2026-10-13 | §9.1: G-R* built (C3-hop + Rg at the Delhi readout, random control, G3 pass rule, diagnostics) and pre-registered. |
| 2026-10-13 | Phase 6 alert colours decided: IMD's levels; uncoloured actions at any alert; Ahmedabad colours marked as precedent. |
| 2026-10-16 | G-R* fails in both families: final test models are C3-hop alone. Rg's WBGT gain on the LSTM vanishes on C3-hop (the graph already carries the regional information). |
| 2026-10-17 | Rz (500 hPa pattern retrieval): z500 extract streamed; screen passes for WBGT (small), fails for Tmax; WBGT run next. |
| 2026-10-18 | Option 2 (analog correction of the cold bias) fails: heatwave days get worse (regression to the mean); explained in §9.1. |
| 2026-10-18 | Rz on C3-hop (WBGT): fails the rule (no heatwave-day gain) but improves all days by ~1%; upper-air data ends 2021. |
| 2026-10-18 | Upper-air direct input (screen) and retrieval for warnings: no heatwave-day / warning gain; humid-air screen downloading. |
| 2026-10-18 | Range forecasts and "what the graph learned" (occlusion maps) added; exam code built (test lock, test folds, test run, scoring). |
| 2026-10-19 | Humid-air screen: no arm helps WBGT heatwave days; final models stay C3-hop; protocol ready for the freeze (H4 decision pending). |
| 2026-10-19 | Protocol frozen (H1–H4, tag test-lock); the one-time test run: H1 and H3 confirmed, H2 and H4 not (§9.0). |
| 2026-10-20 | `docs/MODELS_EXPLAINED.md`: every model and code name in plain English, the metrics, GraphCast, and why retrieval behaves as it does. |
| 2026-10-21 | Post-test: C3-hop beats Chronos-2 and TimesFM 3.0 on all days and heatwave days, both families. |
| 2026-10-22 | Phase 6 forecast-to-alert mapping decided (B + D; C in reserve); open items refreshed; CI fixed (one test needed local-only raw data). |
| 2026-10-22 | README added; glossary refreshed (22 new terms, 4 outdated entries fixed); certifi and Pillow upgraded for new security advisories. |
| 2026-10-25 | Critical-review fixes: final-state summary at the top; corrected claims (H2 is not a power problem, H3 is mostly bias against a ridge with fewer inputs, C3-hop ties the plain ridge on all days, ranges and warnings fail on heatwave days, retrieval and graph wording); post-test extras; `KNOWN_DEVIATIONS.md`; test lock tested and enforced in CI; test outputs fingerprinted. |
| 2026-10-26 | Phase 6 parts 1–3 built: action library (133 actions), rule engine (B + D, colour check on 2007–2018), verifier and rule-only template advisory. |
| 2026-10-27 | Post-test 3: tuned yes/no warning rules (WBGT hits 6% → 47%, ~80% false alarms; all models about equal). Rule engine now classifies forecast days by probability (≥ 37%); alerts raised in 68% of cases vs 61%. |
| 2026-11-01 | Phase 6 part 4: LLM advisories generated (Groq, `gpt-oss-120b`; 56 of 56 passed the verifier first time); blind rating pack built. |
| 2026-11-08 | Blind rating results: the LLM version fails its pre-registered rule (source support 0% vs 54%, harmful 8% vs 0%, no clarity gain); the advisory keeps the rule-based text. Phase 3 extras started on the branch `phase3-extras`. |
| 2026-11-11 | Retrieval study (§9.2, branch `retrieval-improvements`), after the mentor's feedback: the information ladder shows retrieval helps only when it brings information the model lacks; RAFT as published adds nothing on our data, but the same code works in its own kind of setting (hourly, short window: −7%), the positive control; a similar past barely means a similar future (0.02–0.08 vs RAFT's 0.60); heatwave-day "cold analogues" are regression to the mean. The second reference paper's idea is what C3-hop already does (H1). Step 2: only upper-air retrieval helps C3-hop (WBGT ordinary days, ~1%); the same information given directly helps more; season-to-date retrieval adds nothing; retrieval-based ranges are worse on heatwave days. Step 5: an analogue ensemble keyed on ECMWF's forecast beats C3-hop by 26% (Tmax, 2016–2018) but only ties ECMWF's corrected forecast. |
| 2026-11-12 | Retrieval study step 4: C3-hop given the 500 hPa pattern directly helps both families on all days (WBGT −0.083 °C, about 4%; Tmax −0.057 °C, about 3%) and Tmax heatwave days (−0.22 °C, about 12%; 11 clusters, to be confirmed). It beats the shuffled-year check in both families (WBGT −0.080 °C, Tmax −0.077 °C), which is no better than plain C3-hop: the gain is the right day's upper air, not more inputs. The README and the glossary now cover the retrieval study. Phase 3 extras: the station record will be rebuilt from NOAA's hourly reports (option a, pre-registration to come); main merged into `phase3-extras`; the other extras are to be discussed. |
| 2026-11-21 | Next steps set from the journal plan (2026-11-20): step 6, a descriptive check of step 4 on 2019–2021 (drafted, awaiting approval), then more cities and a longer-lead prediction. Phase 3 decisions: Palam added to the station rebuild; corrector and blend kept without GraphCast 2020; conformal ranges kept with reliability tables; benchmark dropped; the 2027 season kept only if the upper-air model becomes the main model. |
| 2026-11-24 | Step 6 (pre-registered, descriptive): on 2019–2021 the upper-air input keeps its all-day gain (WBGT −0.089 °C, Tmax −0.083 °C, about 4%; 9 clusters), larger than predicted. From the heat-stress proposal (2026-11-22): the lead paper stays the retrieval study; heat-stress questions added (humid-heat days the alerts miss, unsafe working hours); more cities named (Jaipur, Ahmedabad, Nagpur) and the longer-lead test specified; the station rebuild extended to hourly temperature, dew point and daily minima; the cost-loss value added to conformal ranges. New order of work in §12. The journal plan doc was brought up to date. Later: the `experiments-v2` analyses (three cities, their own test lock) already cover the heat-stress items and P3-4, so those were retired here. The station rebuild (P3-7) was extended to Ahmedabad and Chennai. |
| 2026-11-25 | Station rebuild (P3-7) pre-registered and built from NOAA's ISD reports for Safdarjung, Palam, Ahmedabad and Chennai. Safdarjung matches the public file on 1980–2008; its missing values from 2016 are filled from the next morning's 24-hour maximum (decided after the first results, and labelled so). Ahmedabad and Chennai are correct to 30 April 2013, when their 12-hour readings stop (840 days of 2011–2015, none after); Palam has only hourly readings, from 2002. |
| 2026-11-27 | The Safdarjung station check rerun on the rebuilt record (post-test, descriptive): the ranking of our models does not change when the station is the truth; ERA5 explains 22% of C3-hop's 2.22 °C cold bias on the station's heatwave days, not 76%; ERA5 is 0.88 °C colder than the station in 2019–2025, after a step in 2011 whose cause is unknown. The humidity check (descriptive, using Safdarjung's 3-hourly readings by a change written before any value was read): ERA5 − station went from +0.01 °C in the 1990s to −0.49 °C in 2002–2011 (change −0.50 °C [−0.83, −0.20]), so the station shows ERA5's humidity jump around 2000–01 too, and a bigger one. Palam's dew point is not usable (a 4.3 °C jump when its reports change type in 2016). |
| 2026-11-29 | The 2027 season (P3-6) dropped: not enough time. For the `experiments-v2` analyses, on the branch `v2-station-fix` (`experiments-v2` untouched), two proposed amendments. A8 reruns their station analyses on the rebuilt records: the window test has its 12 seasons back, and its decision is unchanged under its Holm rule (p 0.047, adjusted 0.094). A9 runs the warning trigger on ECMWF's WBGT forecasts (2024–2026, descriptive): the same miss rate with fewer false alarms, ahead of C3-hop and persistence at leads 2–5. Checked: the tuned Delhi-only LSTM, the full-input ridge and Chronos-2 with extra inputs have not been run. More cities set aside. Step 7 (pre-registered): a learned retrieval key ranks the truly matching windows at the 72nd–76th percentile (hand-made keys: 52nd–60th). It helps the straight-line testbed even with every input (Tmax −0.014, WBGT −0.005 °C; CIs below 0), so the step 2 argument failed as written. Step 8 tests it with C3-hop. Its quick screen passes for Tmax by the smallest margin (−0.0024 °C against random windows; the CI ends at −0.0001) and fails for WBGT, so only Tmax goes on to training C3-hop with the key. |
| 2026-12-01 | Step 8 complete. C3-hop trained with the learned key for Tmax (40 networks) does not improve: all days 2.065 → 2.071 °C, +0.006 [−0.017, +0.028]; heatwave days −0.063 with a wide CI ([−0.216, +0.091]). Its random-window control was not needed, and the predicted gain below 0.014 °C held. The learned key finds better windows, but C3-hop already has what they tell it. Step 9 (longer leads) pre-registered the same day: weekly means 2–3 weeks ahead on the straight-line testbed, against climatology, damped persistence and a forecast from the season and the upper air. It predicts that the horizon alone creates no retrieval gain. The `experiments-v2` analyses, with the proposed amendments A7–A9 (`v2-station-fix`), merged into `retrieval-improvements`; `experiments-v2` itself is untouched and the amendments stay proposed. Step 9 complete: a longer horizon creates no retrieval gain (RAFT adds nothing at 2–3 weeks), the upper air given directly helps Tmax (−0.031 °C, narrowly) but retrieving on it adds nothing once the season is known, the direct route beats retrieval (WBGT +0.051 °C in its favour), and little is predictable at week 3 (the best model is 2–5% below climatology). The blend with global forecasts (P3-2, `phase3-extras`): a 60-day bias correction fixes the biased global models; C3-hop lowers ECMWF's all-day error by 4–8% but makes heatwave days worse, so by the rule it adds information only to GFS Tmax. A heatwave-day follow-up was skipped. Against the station (P3-3 (iii)) nothing changes: no change of order, C3-hop still adds only to GFS, and blending makes station heatwave days colder. Every pre-registered phase 3 item is now run or dropped. |
| 2026-12-03 | The paper's check of every number against the result files found two rounding slips in this guide's retrieval-study section: the changes on B2 and B3 are under 0.002 °C, and the best-window ranks are the 52nd–60th percentile. Both are corrected; the decision log has dated corrections. |
| 2026-12-04 | The lead paper has figures, tables and 28 checked references. It was converted to IEEE conference format for Overleaf (`paper/overleaf/`), and the team now edits it there. The IEEE format is for showing the mentor; the journal is not chosen yet, and there is no separate heat-stress paper or study (decided 2026-12-03 and 2026-12-04). Later the same day `retrieval-improvements` (with the `experiments-v2` analyses and A7–A9) and `phase3-extras` were merged into `main`. |
