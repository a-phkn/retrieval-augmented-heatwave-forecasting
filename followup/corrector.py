"""
P3-2 (pre-registered 2026-11-05 in context/decisions_phase3.md; variant (a) dropped 2026-11-21; CLARIFICATION
2026-12-01): a corrector on top of a global forecast, and the blend with C3-hop. Post-test and descriptive.

- Forecasts: the P3-1 daily extract (followup/data/open_meteo_runs_daily.parquet) for the P3-1 models IFS, AIFS, GFS
  and AIFS Single (added after P3-1's first results), Tmax and, where the model has it, WBGT. C3-hop: the test-fold
  forecasts in predictions_test/ (10-seed ensemble mean). Truth, strata and clusters are the test's.
- (b) running bias correction: the raw forecast minus the model's mean error (same lead and target) over the target
  dates q - 60 .. q - 1; with fewer than 20 such rows the forecast stays raw. Applied to every model and to C3-hop.
- (c) on forecast-hot rows (the model's raw forecast reaches the target day's label threshold): the raw forecast minus
  the mean error over all earlier forecast-hot rows of that model and lead with target date <= q - 1 (at least 10,
  otherwise (b)); every other row as (b).
- (d) blend: (1 - w) x the (b)-corrected global forecast + w x the (b)-corrected C3-hop forecast. w per model, lead and
  target by least squares over the target dates q - 60 .. q - 1, clipped to [0, 1]; with fewer than 20 rows, w = 0.
- Scores as P3-1: RMSE and bias on all days, the extreme stratum and the heat season, by lead; RMSE on the raw
  forecast's forecast-hot rows; R-point warnings with their Brier score. The paired cluster jackknife of each variant
  against the same model's raw forecast, and of (d) against (b).
- Reading rule (fixed 2026-11-05): a variant improves a forecast if its all-day RMSE is lower with the 95% CI below 0
  and its extreme-stratum RMSE is not higher by more than 0.05 °C. "C3-hop adds information" means (d) beats (b) by
  the same rule. With fewer than 5 clusters the comparison is descriptive and makes no claim.

Run from repo root:  python -m followup.corrector  -> followup/results/corrector.{md,json}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from followup import global_models as gm

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "followup" / "results"
C3 = {"Tmax": "A1prime_hw5_C3hop", "WBGT (physical)": "A2Lr_hw5_C3hop"}
TARGET = {"Tmax": "tmax", "WBGT (physical)": "wbgt"}
MODELS = ("IFS", "AIFS", "GFS", "AIFS Single")
WINDOW_DAYS, MIN_DAYS, MIN_HOT = 60, 20, 10
EXTREME_TOLERANCE = 0.05  # °C
MIN_CLUSTERS = 5
VARIANTS = ("raw", "(b)", "(c)", "(d)")
TEST_KEYS = ("parent", "child", "delta", "ci_low", "ci_high", "p_value", "n_clusters")


# ------------------------------------------------------------------ running windows (one model, target and lead)


def _days(x) -> np.ndarray:
    return pd.DatetimeIndex(x).values.astype("datetime64[D]").astype(np.int64)


def window_sums(q_day: np.ndarray, t_day: np.ndarray, values: np.ndarray, days: int = WINDOW_DAYS
                ) -> tuple[np.ndarray, np.ndarray]:
    """For each query day: the column sums of `values` (n, k) over the rows whose target day is in
    [q_day - days, q_day - 1], and how many rows that is."""
    order = np.argsort(t_day, kind="stable")
    t = t_day[order]
    v = np.asarray(values, dtype=np.float64).reshape(len(t_day), -1)[order]
    cs = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v, axis=0)])
    lo = np.searchsorted(t, q_day - days, side="left")
    hi = np.searchsorted(t, q_day - 1, side="right")
    return cs[hi] - cs[lo], hi - lo


def running_bias(q_day: np.ndarray, t_day: np.ndarray, error: np.ndarray, days: int = WINDOW_DAYS,
                 min_n: int = MIN_DAYS) -> np.ndarray:
    """(b): the mean error over the window; NaN with fewer than min_n rows."""
    s, n = window_sums(q_day, t_day, error, days)
    return np.where(n >= min_n, s[:, 0] / np.maximum(n, 1), np.nan)


def earlier_mean(q_day: np.ndarray, t_day: np.ndarray, error: np.ndarray, min_n: int = MIN_HOT) -> np.ndarray:
    """(c): for each query row, the mean error over all rows with target day <= q_day - 1; NaN with fewer than
    min_n. The rows are the forecast-hot rows only."""
    order = np.argsort(t_day, kind="stable")
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(error, dtype=np.float64)[order])])
    hi = np.searchsorted(t_day[order], q_day - 1, side="right")
    return np.where(hi >= min_n, cs[hi] / np.maximum(hi, 1), np.nan)


def blend_weight(q_day: np.ndarray, t_day: np.ndarray, truth: np.ndarray, g: np.ndarray, c: np.ndarray,
                 days: int = WINDOW_DAYS, min_n: int = MIN_DAYS) -> np.ndarray:
    """(d): the least-squares w of truth ~ (1 - w) g + w c over the window, clipped to [0, 1]; 0 with fewer than
    min_n rows (or when g and c never differ there)."""
    r, dd = np.asarray(truth) - np.asarray(g), np.asarray(c) - np.asarray(g)
    s, n = window_sums(q_day, t_day, np.column_stack([r * dd, dd * dd]), days)
    ok = (n >= min_n) & (s[:, 1] > 0)
    return np.where(ok, np.clip(s[:, 0] / np.where(ok, s[:, 1], 1.0), 0.0, 1.0), 0.0)


def _by_lead(df: pd.DataFrame, fn) -> np.ndarray:
    """Apply fn(rows of one lead) -> array, lead by lead, and put the results back in df's row order."""
    out = np.full(len(df), np.nan)
    for _, g in df.groupby("lead", sort=True):
        pos = df.index.get_indexer(g.index)
        out[pos] = fn(g)
    return out


def correct_b(df: pd.DataFrame) -> np.ndarray:
    """(b)-corrected forecasts of one model and target (rows of every lead)."""
    m = _by_lead(df, lambda g: running_bias(_days(g["query_date"]), _days(g["target_date"]),
                                            (g["pred"] - g["actual"]).to_numpy()))
    return np.where(np.isfinite(m), df["pred"].to_numpy() - np.nan_to_num(m), df["pred"].to_numpy())


def correct_c(df: pd.DataFrame, b: np.ndarray) -> np.ndarray:
    """(c): on forecast-hot rows, the raw forecast minus the mean error of earlier forecast-hot rows; else (b)."""
    hot = df["pred"].to_numpy() >= df["thr"].to_numpy()

    def fn(g: pd.DataFrame) -> np.ndarray:
        h = g["pred"].to_numpy() >= g["thr"].to_numpy()
        out = np.full(len(g), np.nan)
        if h.any():
            gh = g[h]
            out[h] = earlier_mean(_days(gh["query_date"]), _days(gh["target_date"]),
                                  (gh["pred"] - gh["actual"]).to_numpy())
        return out

    m = _by_lead(df, fn)
    use = hot & np.isfinite(m)
    return np.where(use, df["pred"].to_numpy() - np.nan_to_num(m), b)


def blend(df: pd.DataFrame, g_b: np.ndarray, c_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(d) forecasts and their weights on C3-hop."""
    tmp = df.assign(_g=g_b, _c=c_b)
    w = _by_lead(tmp, lambda g: blend_weight(_days(g["query_date"]), _days(g["target_date"]),
                                             g["actual"].to_numpy(), g["_g"].to_numpy(), g["_c"].to_numpy()))
    return (1.0 - w) * g_b + w * c_b, w


# ------------------------------------------------------------------ scores and the reading rule


def _frame(base: pd.DataFrame, pred: np.ndarray, name: str) -> pd.DataFrame:
    out = base.assign(pred=pred, model=name, seed=0)
    return out.assign(error=out["pred"] - out["actual"])


def _test(parent: pd.DataFrame, child: pd.DataFrame, stratum: str) -> dict:
    from evaluation.compare_v2 import compare

    try:
        r = compare(parent, child, stratum)
    except (ValueError, ZeroDivisionError) as err:
        return {"error": str(err)}
    return {k: r[k] for k in TEST_KEYS}


def _rmse(df: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean(df["error"].to_numpy() ** 2))) if len(df) else float("nan")


def verdict(all_days: dict, extreme_diff: float, n_clusters: int) -> str:
    """The reading rule: 'improves', 'does not improve' or 'descriptive' (fewer than 5 clusters)."""
    if n_clusters < MIN_CLUSTERS or "ci_high" not in all_days or not np.isfinite(all_days["ci_high"]):
        return "descriptive"
    ok = all_days["ci_high"] < 0 and (not np.isfinite(extreme_diff) or extreme_diff <= EXTREME_TOLERANCE)
    return "improves" if ok else "does not improve"


def warnings(df: pd.DataFrame) -> dict:
    """R-point warnings (forecast >= the label threshold) on in-season rows, with the Brier score of the yes/no."""
    from post_test.warning_rules import scores

    s = df[np.isfinite(df["thr"].to_numpy())]
    o, w = (s["actual"] >= s["thr"]).to_numpy(), (s["pred"] >= s["thr"]).to_numpy()
    out = scores(o, w)
    out["brier"] = float(np.mean((w.astype(float) - o.astype(float)) ** 2)) if len(s) else float("nan")
    return out


def compare_model(frames: dict[str, pd.DataFrame], season) -> dict:
    """Scores of every variant on the model's rows, and the tests the reading rule needs."""
    raw = frames["raw"]
    hot = raw["pred"].to_numpy() >= raw["thr"].to_numpy()
    n_clusters = int(raw["cluster_id"].nunique())
    out = {"rows": int(len(raw)), "clusters": n_clusters, "forecast_hot_rows": int(hot.sum()),
           "first_query": str(raw["query_date"].min().date()), "last_query": str(raw["query_date"].max().date()),
           "scores": {}, "tests": {}, "verdicts": {}, "warnings": {}}
    for name, df in frames.items():
        out["scores"][name] = gm.summarise(df, season)
        out["scores"][name]["forecast_hot_rmse"] = _rmse(df[hot])
        out["warnings"][name] = warnings(df)
    for parent, child in (("raw", "(b)"), ("raw", "(c)"), ("raw", "(d)"), ("(b)", "(d)"),
                          ("C3-hop", "C3-hop (b)")):
        p, c = frames[parent], frames[child]
        t = {"all": _test(p, c, "all"), "extreme": _test(p, c, "extreme")}
        ext = _rmse(c[c["stratum"] == "extreme"]) - _rmse(p[p["stratum"] == "extreme"])
        t["extreme_rmse_difference"] = ext
        key = f"{child} vs {parent}"
        out["tests"][key] = t
        out["verdicts"][key] = verdict(t["all"], ext, n_clusters)
    return out


# ------------------------------------------------------------------ driver


def c3_rows(family: str) -> pd.DataFrame:
    """C3-hop's 10-seed ensemble mean on every test-fold row, with each target day's label threshold."""
    from evaluation.calibration_check import event_thresholds
    from evaluation.compare_v2 import ensemble

    ens = ensemble(pd.read_parquet(gm.PRED_TEST / C3[family] / "test.parquet"))
    return ens.assign(thr=event_thresholds("test", family, ens["target_date"])).sort_values(gm.KEY).reset_index(
        drop=True)


def by_lead_series(extract: pd.DataFrame, model: str, target: str) -> dict[int, pd.Series]:
    e = extract[(extract["model"] == model) & (extract["target"] == target)]
    return {int(L): pd.Series(g["value"].to_numpy(), index=pd.DatetimeIndex(g["date"])) for L, g in e.groupby("lead")}


def family_results(family: str, extract: pd.DataFrame) -> dict:
    from pipeline.labels_v2 import in_season, in_wbgt_season

    season = in_season if family == "Tmax" else in_wbgt_season
    c3 = c3_rows(family)
    c3_b = c3.assign(pred=correct_b(c3))  # C3-hop's (b) from its own test-fold errors
    out = {"C3-hop, every test row": {
        "rows": int(len(c3)), "clusters": int(c3["cluster_id"].nunique()),
        "raw": gm.summarise(_frame(c3, c3["pred"].to_numpy(), "C3-hop"), season),
        "(b)": gm.summarise(_frame(c3, c3_b["pred"].to_numpy(), "C3-hop (b)"), season),
        "test": _test(_frame(c3, c3["pred"].to_numpy(), "C3-hop"), _frame(c3, c3_b["pred"].to_numpy(), "C3-hop (b)"),
                      "all")}}
    for model in MODELS:
        series = by_lead_series(extract, model, TARGET[family])
        if not series:
            continue
        g = gm.align(c3, series, model)  # the global forecast on C3-hop's rows; rows without a value dropped
        rows = g[gm.KEY]
        c3_at = gm.restrict(c3, rows)
        c3_b_at = gm.restrict(c3_b, rows)
        if not (c3_at[gm.KEY].equals(g[gm.KEY]) and c3_b_at[gm.KEY].equals(g[gm.KEY])):
            raise ValueError(f"{family} {model}: rows do not line up")
        b = correct_b(g)
        c = correct_c(g, b)
        d, w = blend(g, b, c3_b_at["pred"].to_numpy())
        frames = {"raw": _frame(g, g["pred"].to_numpy(), model), "(b)": _frame(g, b, f"{model} (b)"),
                  "(c)": _frame(g, c, f"{model} (c)"), "(d)": _frame(g, d, f"{model} (d)"),
                  "C3-hop": _frame(g, c3_at["pred"].to_numpy(), "C3-hop"),
                  "C3-hop (b)": _frame(g, c3_b_at["pred"].to_numpy(), "C3-hop (b)")}
        res = compare_model(frames, season)
        res["blend_weight_by_lead"] = [float(np.mean(w[g["lead"].to_numpy() == L])) for L in range(1, 6)]
        res["rows_corrected_by_b"] = int(np.sum(b != g["pred"].to_numpy()))
        res["rows_corrected_by_c_hot"] = int(np.sum((c != b)))
        res["added_after_first_results"] = model in gm.ADDED_LATER
        out[model] = res
    return out


def _n(x, fmt=".3f") -> str:
    return "n/a" if x is None or not np.isfinite(x) else format(x, fmt)


def _t(t: dict) -> str:
    if "delta" not in t:
        return "no CI"
    if not np.isfinite(t.get("ci_low", np.nan)):
        return f"{t['delta']:+.3f} (no CI)"
    return f"{t['delta']:+.3f} [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}]"


def write_report(res: dict) -> None:
    L = ["# P3-2: a corrector on top of a global forecast, and the blend with C3-hop", "",
         "Pre-registered 2026-11-05 in `context/decisions_phase3.md` (variant (a) dropped 2026-11-21; CLARIFICATION "
         "2026-12-01, written before any number). Post-test and descriptive: 2024-2026 are test years. RMSE in °C; "
         "Δ = new minus old (negative = better); [95% CI] from the paired cluster jackknife (none below 5 clusters, "
         "fragile below 10). (b) = running bias correction over the previous 60 days; (c) = (b) plus a separate "
         "correction on forecast-hot rows; (d) = the blend of the (b)-corrected global forecast with the (b)-corrected "
         "C3-hop forecast.", ""]
    for family, fam in res.items():
        L += [f"## {family}", ""]
        c3 = fam["C3-hop, every test row"]
        L += [f"C3-hop's own (b) over every test row (2019-2026, {c3['clusters']} clusters): all days "
              f"{_n(c3['raw']['all']['rmse'])} -> {_n(c3['(b)']['all']['rmse'])}, Δ {_t(c3['test'])}.", ""]
        for model, r in fam.items():
            if model == "C3-hop, every test row":
                continue
            tag = " (added after P3-1's first results)" if r["added_after_first_results"] else ""
            L += [f"### {model}{tag}", "",
                  f"Query dates {r['first_query']} to {r['last_query']}; {r['rows']} rows, {r['clusters']} clusters; "
                  f"{r['forecast_hot_rows']} forecast-hot rows.", "",
                  "| Forecast | All days | Heat season | Heatwave days | Forecast-hot rows | Bias, all days | "
                  "R-point ETS | Brier |", "|---|---|---|---|---|---|---|---|"]
            for name, s in r["scores"].items():
                wr = r["warnings"][name]
                L.append(f"| {name} | {_n(s['all']['rmse'])} | {_n(s['season']['rmse'])} | {_n(s['extreme']['rmse'])}"
                         f" | {_n(s['forecast_hot_rmse'])} | {_n(s['all']['bias'], '+.3f')} | {_n(wr.get('ets'))} | "
                         f"{_n(wr.get('brier'))} |")
            L += ["", "| Comparison | All days | Heatwave days (RMSE difference) | Reading |", "|---|---|---|---|"]
            for key, t in r["tests"].items():
                L.append(f"| {key} | {_t(t['all'])} | {_n(t['extreme_rmse_difference'], '+.3f')} | "
                         f"{r['verdicts'][key]} |")
            L += ["", "Mean blend weight on C3-hop by lead 1-5: "
                  + ", ".join(_n(w, ".2f") for w in r["blend_weight_by_lead"]) + ".", ""]
    (OUT_DIR / "corrector.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    return x


def main() -> None:
    from training import test_lock

    test_lock.require()  # every phase 3 script, before reading 2019+ data
    extract = pd.read_parquet(gm.EXTRACT)
    res = {family: family_results(family, extract) for family in C3}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_report(res)
    (OUT_DIR / "corrector.json").write_text(json.dumps(_json_safe(res), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_DIR / 'corrector.md'}")


if __name__ == "__main__":
    main()
