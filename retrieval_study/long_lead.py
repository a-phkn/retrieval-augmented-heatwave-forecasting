"""
RS-9 (pre-registered in context/decisions_retrieval.md, commit ea49d9b, with its CLARIFICATION of 2026-12-01):
retrieval 2-3 weeks ahead, on the RS-1 ridge testbed.

Per family (Tmax; WBGT, physical) and development fold:
- Windows: the fold's training and validation windows (FoldRetriever), kept only when all 21 forecast days stay inside
  their block and the 60 days before the first forecast day are in the daily table.
- Targets: the weekly means of the target over forecast days 1-7, 8-14 and 15-21.
- Bases: B0-B3 as RS-1 (own history; + season; + all Delhi inputs; + region) and B4 = B3 + the 500 hPa PCs of the
  last 3 input days (10 per day, as RS-4) + the standardised anomaly of the last 60 days.
- Keys (arms): RAFT (RS-1's key and offset values; nothing pooled, 3 periods x 3 weeks), Rz (the Rz entry's key: 20
  PCs of the last 3 days' weighted 500 hPa anomaly fields, cosine, K = 5) and LW (the last 60 days' standardised
  anomaly, RMS distance, m = 10). Rz's and LW's values are the analogues' weekly standardised anomalies. Every key uses
  the overlap rule alone (35 days; LW 81). Random controls: as many random eligible windows, equal weights, seeds 0-9.
- Baselines: climatology; damped persistence (the mean anomaly of the last 7 input days times one factor per week,
  least squares on the training windows); "Ratnam-style" (a ridge on B1's inputs and the 500 hPa PCs of the last 3
  input days).
- Ridge: as RS-1 (multi-output, standardised columns, unpenalised intercept), predicting the three weekly means minus
  the last input value; its strength (and RAFT's m) chosen on the fold's last 2 training years, then refitted on all
  training windows.
- Rule: a key helps at a base when it beats both the base alone and its random control on all days, weeks 2 and 3
  pooled, with the CI below 0 (evaluation.compare_v2.compare; clusters = year x season of the query date).

Development data only: nothing from 2019 onwards is read.

Run from repo root:
    python -m retrieval_study.long_lead --family Tmax    -> retrieval_study/results/step9_Tmax.json
    python -m retrieval_study.long_lead --family WBGT    -> retrieval_study/results/step9_WBGT.json
    python -m retrieval_study.long_lead --report         -> retrieval_study/results/step9.{md,json}
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_study import raft
from retrieval_study.testbed import ALPHAS, FAMILIES, clim_column, ridge_path, ridge_predict, rmse, target_channels
from training.folds import BASE_FEATURES, FOLDS, INPUT_DAYS, fold_bounds

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "retrieval_study" / "results"
SHORT = {"Tmax": "Tmax", "WBGT": "WBGT (physical)"}
HORIZON, WEEK = 21, 7
N_WEEKS = HORIZON // WEEK
OVERLAP = INPUT_DAYS + HORIZON  # 35: two windows closer than this share a day
LW_DAYS = 60
LW_OVERLAP = LW_DAYS + HORIZON  # 81
K_RZ, M_LW = 5, 10
Z_LAGS, Z_PCS = 3, 10  # B4 and the Ratnam-style baseline: 10 daily 500 hPa PCs on the last 3 input days (as RS-4)
INNER_YEARS = 2
SEEDS = tuple(range(10))
BASES = ("B0", "B1", "B2", "B3", "B4")
KEYS = ("RAFT", "Rz", "LW")
RULE_WEEKS = (2, 3)
TEST_KEYS = ("parent", "child", "delta", "ci_low", "ci_high", "p_value", "n_clusters")
BASELINES = ("climatology", "damped persistence", "Ratnam-style")
HOT = "hot season"  # query dates 15 Mar - 31 Jul (season 1 of evaluation.stats.make_cluster_ids)
_FOLD_N = {"f1": 1, "f2": 2, "f3": 3, "f4": 4}
_ARM_N = {"RAFT": 1, "Rz": 2, "LW": 3}


# ------------------------------------------------------------------ windows


@dataclass
class WeekWindows:
    q: pd.DatetimeIndex
    pos: np.ndarray  # daily-table position of the first forecast day
    inputs: np.ndarray  # (n, 14) the target on the input days
    last: np.ndarray  # (n,) the target on the last input day
    weeks: np.ndarray  # (n, 3) the target's weekly means (the truth)
    day: np.ndarray  # (n,) integer day number of the first forecast day


def weekly_means(x: np.ndarray) -> np.ndarray:
    """(n, 21) daily values -> (n, 3) means over forecast days 1-7, 8-14 and 15-21."""
    return np.asarray(x, dtype=np.float64).reshape(len(x), N_WEEKS, WEEK).mean(axis=2)


def keep_dates(index: pd.DatetimeIndex, dates, end: pd.Timestamp) -> pd.DatetimeIndex:
    """The query dates whose 21 forecast days end by `end` and whose first forecast day has LW_DAYS days of history
    in the daily table (positions in `index`)."""
    q = pd.DatetimeIndex(dates)
    pos = index.get_indexer(q)
    ok = (pos >= LW_DAYS) & (q + pd.Timedelta(days=HORIZON - 1) <= end)
    return q[ok]


def make_week_windows(d: pd.DataFrame, target: str, query_dates) -> WeekWindows:
    q = pd.DatetimeIndex(query_dates)
    pos = d.index.get_indexer(q)
    if (pos < LW_DAYS).any() or (pos + HORIZON > len(d)).any():
        raise ValueError("window days missing from the daily table")
    t = d[target].to_numpy(dtype=np.float64)
    inputs = t[pos[:, None] + np.arange(-INPUT_DAYS, 0)[None, :]]
    future = t[pos[:, None] + np.arange(HORIZON)[None, :]]
    if np.isnan(inputs).any() or np.isnan(future).any():
        raise ValueError("missing target values in a window")
    return WeekWindows(q=q, pos=pos, inputs=inputs, last=inputs[:, -1].copy(), weeks=weekly_means(future),
                       day=q.values.astype("datetime64[D]").astype(np.int64))


# ------------------------------------------------------------------ ridge and baselines


def fit_predict(x_tr: np.ndarray, x_va: np.ndarray, tr: WeekWindows, va: WeekWindows, use: np.ndarray,
                fit: np.ndarray, stop: np.ndarray) -> tuple[np.ndarray, float, float]:
    """As testbed.select_fit_predict, for the three weekly means: the ridge predicts the weekly means minus the last
    input value. Strength by RMSE on the stop rows after fitting on the fit rows, then refitted on all usable training
    rows. Returns (validation forecasts in deg C, alpha, its stop-block RMSE)."""
    y = tr.weeks - tr.last[:, None]
    f, s = use & fit, use & stop
    scores = [rmse(ridge_predict(m, x_tr[s]) + tr.last[s, None], tr.weeks[s]) for m in ridge_path(x_tr[f], y[f])]
    best = int(np.argmin(scores))
    model = ridge_path(x_tr[use], y[use], (ALPHAS[best],))[0]
    return ridge_predict(model, x_va) + va.last[:, None], ALPHAS[best], scores[best]


def fit_phi(a: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Damped persistence: one factor per week by least squares through the origin, y_w ~ phi_w * a."""
    a = np.asarray(a, dtype=np.float64)
    return (a[:, None] * np.asarray(y, dtype=np.float64)).sum(axis=0) / (a ** 2).sum()


# ------------------------------------------------------------------ neighbours and values


def nearest(q_keys: np.ndarray, q_day: np.ndarray, c_keys: np.ndarray, c_day: np.ndarray, overlap: int, k: int,
            metric: str, chunk: int = 512) -> np.ndarray:
    """(n, k) indices of each query's k closest eligible candidates, closest first (-1 where fewer exist). metric
    "cosine" (unit-norm keys, larger dot product = closer) or "rms" (smaller Euclidean distance = closer)."""
    if metric not in ("cosine", "rms"):
        raise ValueError("metric must be 'cosine' or 'rms'")
    c2 = np.sum(c_keys ** 2, axis=1)
    out = np.full((len(q_keys), k), -1, dtype=np.int64)
    for start in range(0, len(q_keys), chunk):
        stop = min(start + chunk, len(q_keys))
        ok = raft.eligible(q_day[start:stop], c_day, overlap)
        dot = q_keys[start:stop] @ c_keys.T
        score = dot if metric == "cosine" else -(np.sum(q_keys[start:stop] ** 2, axis=1)[:, None] + c2[None, :]
                                                 - 2.0 * dot)
        out[start:stop] = raft._top_k(np.where(ok, score, -np.inf), k)
    return out


def random_draw(q_day: np.ndarray, c_day: np.ndarray, overlap: int, k: int, seed, chunk: int = 512) -> np.ndarray:
    """(n, k) k eligible candidates per query drawn at random without replacement (-1 where fewer exist)."""
    rng = np.random.default_rng(seed)
    out = np.full((len(q_day), k), -1, dtype=np.int64)
    for start in range(0, len(q_day), chunk):
        stop = min(start + chunk, len(q_day))
        ok = raft.eligible(q_day[start:stop], c_day, overlap)
        out[start:stop] = raft._top_k(np.where(ok, rng.random(ok.shape), -np.inf), k)
    return out


def mean_values(idx: np.ndarray, c_values: np.ndarray) -> np.ndarray:
    """(n, F) equal-weight mean of each query's neighbours' values; NaN where a neighbour is missing."""
    ok = (idx >= 0).all(axis=1)
    v = np.asarray(c_values, dtype=np.float64)[np.where(idx >= 0, idx, 0)].mean(axis=1)
    return np.where(ok[:, None], v, np.nan)


def raft_week_values(nb: raft.Neighbours, c_values: np.ndarray, m: int) -> np.ndarray:
    """RAFT's values for weekly targets: per key period, the softmax-weighted mean of the top m neighbours' weekly
    values (nothing pooled: they are already weekly), concatenated over the periods."""
    out = []
    for p, idx in nb.idx.items():
        w = raft.weights(nb.sim[p], m)
        safe = np.where(idx[:, :m] >= 0, idx[:, :m], 0)
        out.append(np.einsum("nm,nmf->nf", w, np.asarray(c_values, dtype=np.float64)[safe]))
    return np.concatenate(out, axis=1)


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


# ------------------------------------------------------------------ one fold and family


@dataclass
class FoldWeeks:
    fold: str
    family: str
    target: str
    fr: object  # retrieval.fold_retrieval.FoldRetriever
    d: pd.DataFrame
    train: WeekWindows
    val: WeekWindows
    fit: np.ndarray  # training windows whose 21 forecast days end before the inner (stop) block
    stop: np.ndarray  # training windows in the inner block (the last 2 training years)
    _cache: dict = field(default_factory=dict)

    @classmethod
    def build(cls, fold: str, family: str) -> "FoldWeeks":
        from retrieval.fold_retrieval import FoldRetriever

        target, labels, _ = FAMILIES[family]
        fr = FoldRetriever(fold, labels, target)
        d = fr.d
        train_end, _, val_end = fold_bounds(fold)
        train = make_week_windows(d, target, keep_dates(d.index, fr.cand_dates, train_end))
        val = make_week_windows(d, target, keep_dates(d.index, pd.DatetimeIndex(fr.val_w["query_date"]), val_end))
        stop_start = train_end - pd.DateOffset(years=INNER_YEARS) + pd.Timedelta(days=1)
        fit = np.asarray(train.q + pd.Timedelta(days=HORIZON - 1) < stop_start)
        stop = np.asarray(train.q >= stop_start)
        return cls(fold, family, target, fr, d, train, val, fit, stop)

    def windows(self, which: str) -> WeekWindows:
        return self.train if which == "train" else self.val

    def _cached(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    # ---------------- daily series
    def z(self) -> np.ndarray:
        """The target's daily standardised anomaly (the fold's training-year climatology)."""
        def make():
            std_col = "clim_std_t_max" if self.target == "t_max" else f"clim_std_{self.target}"
            return ((self.d[self.target] - self.d[clim_column(self.target)]) / self.d[std_col]).to_numpy(np.float64)
        return self._cached(("z",), make)

    def clim_weeks(self, which: str) -> np.ndarray:
        w = self.windows(which)
        c = self.d[clim_column(self.target)].to_numpy(dtype=np.float64)
        return weekly_means(c[w.pos[:, None] + np.arange(HORIZON)[None, :]])

    def z500_lags(self, which: str) -> np.ndarray:
        """(n, 30) the 10 daily 500 hPa PCs (retrieval_study.z500_direct.daily_pcs) of the last 3 input days."""
        from retrieval_study.z500_direct import daily_pcs

        pcs = self._cached(("pcs",), lambda: daily_pcs(self.fold, self.d, Z_PCS))
        if not pcs.index.equals(self.d.index):
            raise ValueError("500 hPa scores are not aligned with the daily table")
        p, w = pcs.to_numpy(dtype=np.float64), self.windows(which)
        return np.concatenate([p[w.pos - 1 - k] for k in range(Z_LAGS)], axis=1)

    def history(self, which: str) -> np.ndarray:
        """(n, 60) the standardised anomaly of the 60 days before the first forecast day (LW's key; part of B4)."""
        w = self.windows(which)
        return self.z()[w.pos[:, None] + np.arange(-LW_DAYS, 0)[None, :]]

    # ---------------- bases and the Ratnam-style baseline's inputs
    def base(self, name: str, which: str) -> np.ndarray:
        def make():
            from retrieval.fold_retrieval import region_features

            w = self.windows(which)
            parts = [w.inputs - w.last[:, None]]  # B0: RAFT's normalised input
            if name != "B0":
                parts += [self.d["doy_sin"].to_numpy(dtype=np.float64)[w.pos][:, None],
                          self.d["doy_cos"].to_numpy(dtype=np.float64)[w.pos][:, None],
                          self.clim_weeks(which) - w.last[:, None]]
            if name in ("B2", "B3", "B4"):
                cols = list(BASE_FEATURES) + target_channels(self.target)
                x = self.d[cols].to_numpy(dtype=np.float64)[w.pos[:, None] + np.arange(-INPUT_DAYS, 0)[None, :]]
                parts.append(x.reshape(len(w.q), -1))
            if name in ("B3", "B4"):
                parts.append(region_features(self.fr._region_state()[3], w.q))
            if name == "B4":
                parts += [self.z500_lags(which), self.history(which)]
            out = np.column_stack(parts)
            if not np.isfinite(out).all():
                raise ValueError(f"{self.fold} {name}: non-finite inputs")
            return out
        if name not in BASES:
            raise ValueError(f"unknown base {name!r}")
        return self._cached(("base", name, which), make)

    def ratnam(self, which: str) -> np.ndarray:
        return np.column_stack([self.base("B1", which), self.z500_lags(which)])

    # ---------------- retrieved values: (train values, val values)
    def raft_neighbours(self) -> tuple[raft.Neighbours, raft.Neighbours]:
        c = self.train
        return self._cached(("raft",), lambda: (
            raft.neighbours(c.inputs, c.day, c.inputs, c.day, overlap=OVERLAP),
            raft.neighbours(self.val.inputs, self.val.day, c.inputs, c.day, overlap=OVERLAP)))

    def offset_weeks(self) -> np.ndarray:
        """RAFT's candidate values: each training window's weekly means minus its own last input value."""
        return self.train.weeks - self.train.last[:, None]

    def z_weeks(self) -> np.ndarray:
        """Rz's and LW's candidate values: each training window's weekly standardised anomalies."""
        c = self.train
        return self._cached(("zw",), lambda: weekly_means(self.z()[c.pos[:, None] + np.arange(HORIZON)[None, :]]))

    def rz_keys(self) -> tuple[np.ndarray, np.ndarray]:
        def make():
            from retrieval.fold_retrieval import SYNOPTIC_PCS, synoptic_daily, synoptic_features

            za, wts = synoptic_daily(self.fold, self.d)
            raw = synoptic_features(za, wts, self.train.q)
            mean = raw.mean(axis=0)  # training windows only
            _, _, vt = np.linalg.svd(raw - mean, full_matrices=False)
            comps = vt[:SYNOPTIC_PCS]
            return _unit((raw - mean) @ comps.T), _unit((synoptic_features(za, wts, self.val.q) - mean) @ comps.T)
        return self._cached(("rz_keys",), make)

    def values(self, key: str, seed: int | None = None, m: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """A key's retrieved values for the training and validation windows; with a seed, its random control. They do
        not depend on the base, so they are computed once per fold."""
        return self._cached(("values", key, seed, m), lambda: self._values(key, seed, m))

    def _values(self, key: str, seed: int | None, m: int | None) -> tuple[np.ndarray, np.ndarray]:
        c = self.train
        out = []
        for which in ("train", "val"):
            w = self.windows(which)
            s = None if seed is None else [_FOLD_N[self.fold], _ARM_N[key], seed, 1 if which == "train" else 2]
            if key == "RAFT":
                if seed is None:
                    nb = self.raft_neighbours()[0 if which == "train" else 1]
                    out.append(raft_week_values(nb, self.offset_weeks(), m))
                else:
                    out.append(np.concatenate([mean_values(random_draw(w.day, c.day, OVERLAP, m, s + [p]),
                                                           self.offset_weeks()) for p in raft.PERIODS], axis=1))
            elif key == "Rz":
                if seed is None:
                    q_keys, c_keys = self.rz_keys()[0 if which == "train" else 1], self.rz_keys()[0]
                    idx = nearest(q_keys, w.day, c_keys, c.day, OVERLAP, K_RZ, "cosine")
                else:
                    idx = random_draw(w.day, c.day, OVERLAP, K_RZ, s)
                out.append(mean_values(idx, self.z_weeks()))
            elif key == "LW":
                if seed is None:
                    idx = nearest(self.history(which), w.day, self.history("train"), c.day, LW_OVERLAP, M_LW, "rms")
                else:
                    idx = random_draw(w.day, c.day, LW_OVERLAP, M_LW, s)
                out.append(mean_values(idx, self.z_weeks()))
            else:
                raise ValueError(f"unknown key {key!r}")
        if not np.isfinite(out[1]).all():
            raise ValueError(f"{self.fold} {key}: a validation window has too few eligible candidates")
        return out[0], out[1]


# ------------------------------------------------------------------ forecasts


def week_rows(fw: FoldWeeks, pred: np.ndarray, model: str, seed: int = 0) -> pd.DataFrame:
    """One row per validation window and week, in the layout evaluation.compare_v2 reads (lead = week)."""
    from evaluation.stats import make_cluster_ids

    w = fw.val
    n = len(w.q)
    q = np.repeat(w.q.to_numpy(), N_WEEKS)
    week = np.tile(np.arange(1, N_WEEKS + 1), n)
    cluster = make_cluster_ids(w.q)
    df = pd.DataFrame({"model": model, "seed": seed, "query_date": q, "lead": week,
                       "target_date": q + ((week - 1) * WEEK).astype("timedelta64[D]"),
                       "pred": np.asarray(pred, dtype=np.float64).reshape(-1), "actual": w.weeks.reshape(-1),
                       "stratum": np.repeat(np.where(cluster % 10 == 1, HOT, "other"), N_WEEKS)})
    df["error"] = df["pred"] - df["actual"]
    df["cluster_id"] = np.repeat(cluster, N_WEEKS)
    return df.assign(fold=fw.fold)


def ridge_with(fw: FoldWeeks, x_tr: np.ndarray, x_va: np.ndarray, v_tr: np.ndarray | None = None,
               v_va: np.ndarray | None = None) -> tuple[np.ndarray, float, float]:
    """Ridge forecasts on the given inputs, plus retrieved values when given (training rows without a full set of
    neighbours are left out of the fit)."""
    use = np.ones(len(fw.train.q), dtype=bool)
    if v_tr is not None:
        use = np.isfinite(v_tr).all(axis=1)
        x_tr = np.column_stack([x_tr, np.where(np.isfinite(v_tr), v_tr, 0.0)])
        x_va = np.column_stack([x_va, v_va])
    return fit_predict(x_tr, x_va, fw.train, fw.val, use, fw.fit, fw.stop)


def fold_frames(fw: FoldWeeks, log=print) -> tuple[dict[str, pd.DataFrame], dict]:
    """Every baseline, base and arm on one fold: {model: long frame (all seeds)} and the chosen settings."""
    frames, settings = {}, {}
    tr, va = fw.train, fw.val
    clim_va = fw.clim_weeks("val")
    frames["climatology"] = week_rows(fw, clim_va, "climatology")
    c = fw.d[clim_column(fw.target)].to_numpy(dtype=np.float64)
    anom7 = {which: (w.inputs[:, -WEEK:] - c[w.pos[:, None] + np.arange(-WEEK, 0)[None, :]]).mean(axis=1)
             for which, w in (("train", tr), ("val", va))}
    phi = fit_phi(anom7["train"], tr.weeks - fw.clim_weeks("train"))
    frames["damped persistence"] = week_rows(fw, clim_va + phi[None, :] * anom7["val"][:, None], "damped persistence")
    settings["damped persistence"] = {"phi": phi.tolist()}
    pred, alpha, score = ridge_with(fw, fw.ratnam("train"), fw.ratnam("val"))
    frames["Ratnam-style"] = week_rows(fw, pred, "Ratnam-style")
    settings["Ratnam-style"] = {"alpha": alpha, "stop_rmse": score}
    for b in BASES:
        x_tr, x_va = fw.base(b, "train"), fw.base(b, "val")
        pred, alpha, score = ridge_with(fw, x_tr, x_va)
        frames[b] = week_rows(fw, pred, b)
        settings[b] = {"alpha": alpha, "stop_rmse": score}
        for key in KEYS:
            if key == "RAFT":
                best = None
                for m in raft.M_GRID:
                    r = ridge_with(fw, x_tr, x_va, *fw.values("RAFT", m=m))
                    if best is None or r[2] < best[0][2]:
                        best = (r, m)
                (pred, alpha, score), m = best
            else:
                m = K_RZ if key == "Rz" else M_LW
                pred, alpha, score = ridge_with(fw, x_tr, x_va, *fw.values(key))
            frames[f"{key}@{b}"] = week_rows(fw, pred, f"{key}@{b}")
            settings[f"{key}@{b}"] = {"alpha": alpha, "m": m, "stop_rmse": score}
            parts, alphas = [], []
            for s in SEEDS:
                p_r, a_r, _ = ridge_with(fw, x_tr, x_va, *fw.values(key, seed=s, m=m))
                parts.append(week_rows(fw, p_r, f"{key}-rand@{b}", seed=s))
                alphas.append(a_r)
            frames[f"{key}-rand@{b}"] = pd.concat(parts, ignore_index=True)
            settings[f"{key}-rand@{b}"] = {"alpha": alphas, "m": m}
        log(f"  [{fw.family} {fw.fold}] {b} done")
    return frames, settings


# ------------------------------------------------------------------ scores and tests


def _test(parent: pd.DataFrame, child: pd.DataFrame, weeks=RULE_WEEKS, stratum: str = "all") -> dict:
    """Paired cluster jackknife of RMSE(child) - RMSE(parent) on the given weeks (evaluation.compare_v2.compare)."""
    from evaluation.compare_v2 import compare

    p, c = parent[parent["lead"].isin(weeks)], child[child["lead"].isin(weeks)]
    r = compare(p, c, stratum)
    return {k: r[k] for k in TEST_KEYS}


def _rmse(df: pd.DataFrame) -> dict:
    from evaluation.compare_v2 import rmse_by

    out = {f"week {w}": rmse_by(df[df["lead"] == w]) for w in range(1, N_WEEKS + 1)}
    out["weeks 2-3"] = rmse_by(df[df["lead"].isin(RULE_WEEKS)])
    out[f"weeks 2-3, {HOT}"] = rmse_by(df[df["lead"].isin(RULE_WEEKS) & (df["stratum"] == HOT)])
    return out


def family_results(frames: dict[str, pd.DataFrame]) -> dict:
    """RMSEs, the rule's tests and the descriptive ones, from the pooled folds' frames."""
    rm = {name: _rmse(df) for name, df in frames.items()}
    tests = {}
    for b in BASES:
        for key in KEYS:
            tests[f"{key}@{b} vs {b}"] = _test(frames[b], frames[f"{key}@{b}"])
            tests[f"{key}@{b} vs {key}-rand@{b}"] = _test(frames[f"{key}-rand@{b}"], frames[f"{key}@{b}"])
    tests["B4 vs B3"] = _test(frames["B3"], frames["B4"])
    tests["Rz@B1 vs Ratnam-style"] = _test(frames["Ratnam-style"], frames["Rz@B1"])
    for name in ("damped persistence", "Ratnam-style", *BASES):
        tests[f"{name} vs climatology"] = _test(frames["climatology"], frames[name])
    for key in KEYS:  # GNA's horizon claim, descriptive: the key against its random control, week by week, at B3
        for w in range(1, N_WEEKS + 1):
            tests[f"{key}@B3 vs {key}-rand@B3, week {w}"] = _test(frames[f"{key}-rand@B3"], frames[f"{key}@B3"],
                                                                  weeks=(w,))
    for key in KEYS:  # the hot season, descriptive
        tests[f"{key}@B3 vs {key}-rand@B3, {HOT}"] = _test(frames[f"{key}-rand@B3"], frames[f"{key}@B3"],
                                                           stratum=HOT)
    return {"rmse": rm, "tests": tests}


def helps(tests: dict, key: str, base: str) -> bool:
    """RS-9's rule: the key beats both the base alone and its random control, CI below 0."""
    return bool(tests[f"{key}@{base} vs {base}"]["ci_high"] < 0
                and tests[f"{key}@{base} vs {key}-rand@{base}"]["ci_high"] < 0)


def reading(results: dict[str, dict]) -> dict:
    """P20-P24 from both families' results ({short: {"rmse", "tests"}})."""
    fams = list(results)
    t = {s: results[s]["tests"] for s in fams}
    raft_helps = {s: [b for b in ("B1", "B2", "B3") if helps(t[s], "RAFT", b)] for s in fams}
    b4 = {s: bool(t[s]["B4 vs B3"]["ci_high"] < 0) for s in fams}
    rz_b3 = {s: helps(t[s], "Rz", "B3") for s in fams}
    rz_b4 = {s: helps(t[s], "Rz", "B4") for s in fams}
    rz_beats_ratnam = {s: bool(t[s]["Rz@B1 vs Ratnam-style"]["ci_high"] < 0) for s in fams}
    ratio = {}
    for s in fams:
        rm = results[s]["rmse"]
        clim = rm["climatology"]["week 3"]
        best = min((v["week 3"], name) for name, v in rm.items() if name != "climatology")
        ratio[s] = {"best": best[1], "ratio": best[0] / clim}
    return {
        "P20": {"holds": not any(raft_helps.values()), "RAFT helps at": raft_helps},
        "P21": {"holds": any(b4.values()), "B4 beats B3": b4},
        "P22": {"holds": any(rz_b3.values()) and not any(rz_b4.values()), "Rz helps at B3": rz_b3,
                "Rz helps at B4": rz_b4},
        "P23": {"holds": not any(rz_beats_ratnam.values()), "B1 + Rz beats Ratnam-style": rz_beats_ratnam},
        "P24": {"holds": all(r["ratio"] >= 0.9 for r in ratio.values()), "best week-3 RMSE / climatology": ratio},
        "LW helps at": {s: [b for b in BASES if helps(t[s], "LW", b)] for s in fams},
    }


# ------------------------------------------------------------------ driver and report


def run_family(short: str) -> dict:
    family = SHORT[short]
    frames: dict[str, list[pd.DataFrame]] = {}
    settings = {}
    t0 = time.time()
    for fold in FOLDS:
        fw = FoldWeeks.build(fold, family)
        f_frames, f_set = fold_frames(fw)
        for name, df in f_frames.items():
            frames.setdefault(name, []).append(df)
        settings[fold] = {"n_train": len(fw.train.q), "n_val": len(fw.val.q), **f_set}
        print(f"[{short}] {fold} done ({time.time() - t0:.0f} s)", flush=True)
    res = family_results({name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()})
    res["settings"] = settings
    res["wall_seconds"] = round(time.time() - t0, 1)
    return res


def _d(t: dict) -> str:
    mark = " **(CI < 0)**" if t["ci_high"] < 0 else (" (CI > 0)" if t["ci_low"] > 0 else "")
    return f"{t['delta']:+.3f} [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}]{mark}"


def write_report(results: dict[str, dict]) -> dict:
    rd = reading(results)
    L = ["# Retrieval study, step 9: retrieval 2-3 weeks ahead (RS-9)", "",
         "Pre-registered in `context/decisions_retrieval.md` (RS-9, commit ea49d9b; CLARIFICATION 2026-12-01 written "
         "before any number). Development folds only; the straight-line (ridge) testbed of step 1; no network is "
         "trained. Targets: the weekly means over forecast days 1-7, 8-14 and 15-21. RMSE in °C; Δ = RMSE change "
         "(negative = the first-named is better); [95% CI] from the paired cluster jackknife, 36 clusters on all days.",
         ""]
    for short, r in results.items():
        rm, t = r["rmse"], r["tests"]
        L += [f"## {short}", "", "### Baselines and information levels (no retrieval)", "",
              "| Model | Week 1 | Week 2 | Week 3 | Weeks 2-3 | Weeks 2-3 vs climatology |", "|---|---|---|---|---|---|"]
        for name in ("climatology", "damped persistence", "Ratnam-style", *BASES):
            vs = "" if name == "climatology" else _d(t[f"{name} vs climatology"])
            L.append(f"| {name} | {rm[name]['week 1']:.3f} | {rm[name]['week 2']:.3f} | {rm[name]['week 3']:.3f} | "
                     f"{rm[name]['weeks 2-3']:.3f} | {vs} |")
        L += ["", "### Keys (weeks 2-3, all days; the rule needs both CIs below 0)", "",
              "| Base | Key | RMSE | vs the base alone | vs its random control | Helps |", "|---|---|---|---|---|---|"]
        for b in BASES:
            for key in KEYS:
                L.append(f"| {b} | {key} | {rm[f'{key}@{b}']['weeks 2-3']:.3f} | {_d(t[f'{key}@{b} vs {b}'])} | "
                         f"{_d(t[f'{key}@{b} vs {key}-rand@{b}'])} | {'yes' if helps(t, key, b) else 'no'} |")
        L += ["", f"- B4 (the slow information given directly) vs B3: {_d(t['B4 vs B3'])}.",
              f"- B1 + Rz vs the Ratnam-style baseline: {_d(t['Rz@B1 vs Ratnam-style'])}.", "",
              "Descriptive (no rule): each key against its random control at B3, by week and in the hot season "
              "(query dates 15 Mar - 31 Jul, weeks 2-3).", "",
              "| Key | Week 1 | Week 2 | Week 3 | Hot season |", "|---|---|---|---|---|"]
        for key in KEYS:
            L.append(f"| {key} | " + " | ".join(_d(t[f"{key}@B3 vs {key}-rand@B3, week {w}"]) for w in (1, 2, 3))
                     + f" | {_d(t[f'{key}@B3 vs {key}-rand@B3, {HOT}'])} |")
        L.append("")
    words = {True: "held", False: "failed"}
    L += ["## The predictions", "",
          f"- P20 (RAFT helps at none of B1-B3, in either family): {words[rd['P20']['holds']]}"
          f" (RAFT helps at: {rd['P20']['RAFT helps at']}).",
          f"- P21 (B4 beats B3 in at least one family): {words[rd['P21']['holds']]} ({rd['P21']['B4 beats B3']}).",
          f"- P22 (Rz helps at B3 in at least one family and at B4 in neither): {words[rd['P22']['holds']]}"
          f" (B3: {rd['P22']['Rz helps at B3']}; B4: {rd['P22']['Rz helps at B4']}).",
          f"- P23 (B1 + Rz does not beat the Ratnam-style baseline, in either family): {words[rd['P23']['holds']]}"
          f" ({rd['P23']['B1 + Rz beats Ratnam-style']}).",
          "- P24 (no model's week-3 RMSE is more than 10% below climatology's): " + words[rd["P24"]["holds"]] + " ("
          + "; ".join(f"{s}: best {v['best']}, {100 * (1 - v['ratio']):.1f}% below"
                      for s, v in rd["P24"]["best week-3 RMSE / climatology"].items()) + ").",
          f"- LW (exploratory, no prediction) helps at: {rd['LW helps at']}.", ""]
    (OUT_DIR / "step9.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return rd


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="RS-9: retrieval 2-3 weeks ahead on the ridge testbed.")
    ap.add_argument("--family", choices=sorted(SHORT))
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.family:
        res = run_family(args.family)
        path = OUT_DIR / f"step9_{args.family}.json"
        path.write_text(json.dumps(_json_safe(res), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")
    if args.report:
        results = {s: json.loads((OUT_DIR / f"step9_{s}.json").read_text(encoding="utf-8")) for s in SHORT}
        rd = write_report(results)
        (OUT_DIR / "step9.json").write_text(json.dumps(_json_safe({"reading": rd, "results": results}), indent=2)
                                            + "\n", encoding="utf-8")
        print(f"wrote {OUT_DIR / 'step9.md'}")


if __name__ == "__main__":
    main()
