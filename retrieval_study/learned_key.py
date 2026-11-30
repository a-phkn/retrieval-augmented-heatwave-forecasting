"""
RS-7 (pre-registered in context/decisions_retrieval.md, commit 0bde1ab): a learned retrieval key, a trained dense
retriever, on the RS-1 testbed. Development folds only: nothing from 2019 on is read.

- Encoder: the window's B3 inputs, standardised on the encoder's training rows -> 64 units (ReLU) -> 16 numbers,
  scaled to unit length. The similarity of two windows is the dot product of their outputs (cosine).
- Trained with InfoNCE and in-batch negatives (as DPR): batches of 256 windows, each paired with one of its 5 oracle
  candidates drawn at random (RS-1d (ii): the eligible windows whose actual 5-day changes are closest by RMSE);
  temperature 0.1; Adam, learning rate 0.001; fixed seeds. Early stopping on the InfoNCE loss of the last 2 of the
  encoder's own training years; at most 50 epochs, patience 5.
- Cross-fitting: the fold's training years are split into 3 groups (year mod 3). Encoder g trains on the other two
  groups' windows; every window, training or validation, is retrieved with the encoder of its own year's group.
- Arm RL: the m most similar eligible training windows (m in {1, 5, 10, 20}), weights softmax(similarity / 0.1), value
  = the weighted mean of their 5-day changes; m and the ridge strength chosen together on the stop block.
  RL-rand: m random eligible training windows, equal weights, RL's m, 10 seeds.
- Diagnostics on validation queries, as RS-1d (i) and (ii): key-value Spearman and the oracle median percentile rank.

Run from repo root:
    python -m retrieval_study.learned_key --family Tmax   -> retrieval_study/results/step7_Tmax.json
    python -m retrieval_study.learned_key --family WBGT   -> retrieval_study/results/step7_WBGT.json
    python -m retrieval_study.learned_key --report        -> retrieval_study/results/step7.{md,json}
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_study import diagnostics as dg
from retrieval_study import raft
from retrieval_study.step1 import SHORT, STRATA, STRATUM_NAMES, _d, _rmse, _test
from retrieval_study.testbed import (
    BASE_NAMES, BASES, RANDOM_SEEDS, FoldData, _fold_seed, _seed, long_rows, run_arm, select_fit_predict,
)
from training.folds import FOLDS

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "retrieval_study" / "results"
N_GROUPS = 3
HIDDEN, DIM = 64, 16
BATCH, TAU, LR = 256, 0.1, 1e-3
MAX_EPOCHS, PATIENCE = 50, 5
EARLY_YEARS = 2
N_ORACLE = dg.N_ORACLE
M_GRID = raft.M_GRID
M_MAX = raft.M_MAX
SEED_BASE = 20261129
ARMS = ("none", "RL", "RL-rand")


# ------------------------------------------------------------------ the oracle candidates and the split


def oracle_candidates(change: np.ndarray, day: np.ndarray, k: int = N_ORACLE, chunk: int = raft.CHUNK) -> np.ndarray:
    """(n, k) indices of each window's k eligible windows (no overlap, RS-1's rule) whose 5-day changes are closest by
    RMSE, closest first; -1 where a window has fewer."""
    out = np.full((len(change), k), -1, dtype=np.int64)
    for start in range(0, len(change), chunk):
        stop = min(start + chunk, len(change))
        sim = dg._value_similarity(change, change[start:stop])  # (chunk, n): minus the RMSE
        ok = raft.eligible(day[start:stop], day)
        out[start:stop] = raft._top_k(np.where(ok, sim, -np.inf), k)
    return out


def group_of(q: pd.DatetimeIndex) -> np.ndarray:
    """Each window's cross-fitting group: its year mod 3."""
    return np.asarray(pd.DatetimeIndex(q).year, dtype=np.int64) % N_GROUPS


def encoder_split(years: np.ndarray, g: int) -> tuple[np.ndarray, np.ndarray]:
    """(own, early): encoder g's training windows (the other groups' years) and, among them, the early-stopping ones
    (the last EARLY_YEARS of its own years)."""
    years = np.asarray(years, dtype=np.int64)
    own = years % N_GROUPS != g
    last = sorted(set(years[own].tolist()))[-EARLY_YEARS:]
    return own, own & np.isin(years, last)


# ------------------------------------------------------------------ the encoder


def _net(n_in: int, seed: int | None = None):
    """The encoder network; seeded only when it is created for training."""
    import torch

    if seed is not None:
        torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(n_in, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, DIM))


@dataclass
class Encoder:
    mu: np.ndarray
    sd: np.ndarray
    state: dict
    n_in: int
    epochs: int
    best_loss: float

    def embed(self, x: np.ndarray) -> np.ndarray:
        """(n, DIM) unit-length keys."""
        import torch

        net = _net(self.n_in)
        net.load_state_dict(self.state)
        net.eval()
        with torch.no_grad():
            z = net(torch.as_tensor((np.asarray(x, dtype=np.float64) - self.mu) / self.sd, dtype=torch.float32))
            z = torch.nn.functional.normalize(z, dim=1)
        return z.numpy().astype(np.float64)


def train_encoder(x: np.ndarray, positives: np.ndarray, early: np.ndarray, seed: int,
                  max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE) -> Encoder:
    """InfoNCE with in-batch negatives: each anchor in a batch is paired with one of its oracle candidates (drawn at
    random each epoch), and the other anchors' candidates are its negatives. x: (n, p) the encoder's windows;
    positives: (n, k) indices into x, closest first, -1 = none; early: (n,) the early-stopping rows."""
    import torch
    import torch.nn.functional as F

    x = np.asarray(x, dtype=np.float64)
    n_valid = (positives >= 0).sum(axis=1)
    train_rows = np.flatnonzero(~early & (n_valid > 0))
    stop_rows = np.flatnonzero(early & (n_valid > 0))
    if len(train_rows) < 2 or len(stop_rows) < 2:
        raise ValueError("too few windows with oracle candidates to train or to stop early")
    mu, sd = x[~early].mean(axis=0), x[~early].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    xt = torch.as_tensor((x - mu) / sd, dtype=torch.float32)
    net = _net(x.shape[1], seed)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    rng = np.random.default_rng(seed)

    def loss_of(anchors: np.ndarray, pos: np.ndarray):
        za = F.normalize(net(xt[torch.as_tensor(anchors)]), dim=1)
        zp = F.normalize(net(xt[torch.as_tensor(pos)]), dim=1)
        return F.cross_entropy(za @ zp.T / TAU, torch.arange(len(anchors)))

    stop_pos = positives[stop_rows, 0]
    best, best_state, bad, epochs = np.inf, copy.deepcopy(net.state_dict()), 0, 0
    for epoch in range(max_epochs):
        net.train()
        order = rng.permutation(train_rows)
        for s in range(0, len(order), BATCH):
            a = order[s:s + BATCH]
            if len(a) < 2:
                continue
            pick = np.floor(rng.random(len(a)) * n_valid[a]).astype(np.int64)
            opt.zero_grad()
            loss = loss_of(a, positives[a, pick])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            parts = [(float(loss_of(stop_rows[s:s + BATCH], stop_pos[s:s + BATCH])), len(stop_rows[s:s + BATCH]))
                     for s in range(0, len(stop_rows), BATCH) if len(stop_rows[s:s + BATCH]) >= 2]
        val = sum(v * w for v, w in parts) / sum(w for _, w in parts)
        epochs = epoch + 1
        if val < best - 1e-6:
            best, best_state, bad = val, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return Encoder(mu=mu, sd=sd, state=best_state, n_in=x.shape[1], epochs=epochs, best_loss=float(best))


# ------------------------------------------------------------------ retrieval with the learned key


@dataclass
class LearnedKey:
    encoders: dict[int, Encoder]
    cand: dict[int, np.ndarray]  # every training window's key under encoder g


def fit_learned_key(fd: FoldData) -> LearnedKey:
    """The 3 cross-fitted encoders of one fold and family, each trained on the other groups' training windows."""
    x = fd.base("B3", "train")
    tr = fd.train
    change = raft.offset_values(tr.future, tr.last)
    years = np.asarray(tr.q.year, dtype=np.int64)
    encoders, cand = {}, {}
    for g in range(N_GROUPS):
        own, early = encoder_split(years, g)
        rows = np.flatnonzero(own)
        pos = oracle_candidates(change[rows], tr.day[rows])
        enc = train_encoder(x[rows], pos, early[rows], seed=_seed([SEED_BASE, _fold_seed(fd.fold), g]))
        encoders[g], cand[g] = enc, enc.embed(x)
    return LearnedKey(encoders=encoders, cand=cand)


def query_keys(lk: LearnedKey, x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """(n, DIM) each query's key under its own group's encoder."""
    out = np.zeros((len(x), DIM))
    for g in range(N_GROUPS):
        rows = groups == g
        if rows.any():
            out[rows] = lk.encoders[g].embed(x[rows])
    return out


def learned_neighbours(q_keys: np.ndarray, q_group: np.ndarray, q_day: np.ndarray, cand: dict[int, np.ndarray],
                       c_day: np.ndarray, m_max: int = M_MAX, chunk: int = raft.CHUNK) -> raft.Neighbours:
    """The m_max most similar eligible candidates per query, under the query's group's encoder (period 1 only)."""
    n = len(q_keys)
    idx, sim = np.full((n, m_max), -1, dtype=np.int64), np.full((n, m_max), np.nan)
    k = min(m_max, len(c_day))
    for g in range(N_GROUPS):
        rows = np.flatnonzero(q_group == g)
        for start in range(0, len(rows), chunk):
            r = rows[start:start + chunk]
            s = q_keys[r] @ cand[g].T
            ok = raft.eligible(q_day[r], c_day)
            top = raft._top_k(np.where(ok, s, -np.inf), k)
            safe = np.where(top >= 0, top, 0)
            idx[r, :k] = top
            sim[r, :k] = np.where(top >= 0, np.take_along_axis(s, safe, axis=1), np.nan)
    return raft.Neighbours(idx={1: idx}, sim={1: sim})


def random_values(idx: np.ndarray, change: np.ndarray, m: int) -> np.ndarray:
    """(n, 5) the equal-weight mean of the first m random candidates' 5-day changes (RL-rand)."""
    sel = idx[:, :m]
    if (sel < 0).any():
        raise ValueError("a query has fewer than m eligible random candidates")
    return change[sel].mean(axis=1)


@dataclass
class FoldRL:
    """One fold's RL inputs: values per m for training and validation windows, and the validation keys."""
    tr: dict[int, np.ndarray]
    va: dict[int, np.ndarray]
    va_keys: np.ndarray
    va_group: np.ndarray
    lk: LearnedKey


def fold_rl(fd: FoldData, lk: LearnedKey) -> FoldRL:
    tr, va = fd.train, fd.val
    change = raft.offset_values(tr.future, tr.last)
    g_tr, g_va = group_of(tr.q), group_of(va.q)
    k_tr = np.zeros((len(tr.q), DIM))
    for g in range(N_GROUPS):
        k_tr[g_tr == g] = lk.cand[g][g_tr == g]
    k_va = query_keys(lk, fd.base("B3", "val"), g_va)
    nb_tr = learned_neighbours(k_tr, g_tr, tr.day, lk.cand, tr.day)
    nb_va = learned_neighbours(k_va, g_va, va.day, lk.cand, tr.day)
    return FoldRL(tr={m: raft.retrieved_values(nb_tr, change, m) for m in M_GRID},
                  va={m: raft.retrieved_values(nb_va, change, m) for m in M_GRID}, va_keys=k_va, va_group=g_va, lk=lk)


def rand_draws(fd: FoldData, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random eligible training windows per query (train, val), drawn as RAFT-rand draws them."""
    c = fd.train
    s_tr, s_va = [_fold_seed(fd.fold), seed, 71], [_fold_seed(fd.fold), seed, 72]
    nb_tr = raft.neighbours(c.inputs, c.day, c.inputs, c.day, periods=(1,), seed=_seed(s_tr))
    nb_va = raft.neighbours(fd.val.inputs, fd.val.day, c.inputs, c.day, periods=(1,), seed=_seed(s_va))
    return nb_tr.idx[1], nb_va.idx[1]


def run_rl(fd: FoldData, base: str, frl: FoldRL) -> dict:
    """RL on one base: m and the ridge strength chosen together on the stop block (as RAFT)."""
    x_tr, x_va = fd.base(base, "train"), fd.base(base, "val")
    use = np.ones(len(fd.train.q), dtype=bool)
    best = None
    for m in M_GRID:
        pred, alpha, score = select_fit_predict(np.column_stack([x_tr, frl.tr[m]]), np.column_stack([x_va, frl.va[m]]),
                                                fd.train, fd.val, use, fd.fit, fd.stop)
        if best is None or score < best["stop_rmse"]:
            best = {"pred": pred, "alpha": alpha, "m": m, "stop_rmse": score}
    return best


def run_rl_rand(fd: FoldData, base: str, m: int, seed: int) -> dict:
    x_tr, x_va = fd.base(base, "train"), fd.base(base, "val")
    change = raft.offset_values(fd.train.future, fd.train.last)
    idx_tr, idx_va = rand_draws(fd, seed)
    use = np.ones(len(fd.train.q), dtype=bool)
    pred, alpha, score = select_fit_predict(np.column_stack([x_tr, random_values(idx_tr, change, m)]),
                                            np.column_stack([x_va, random_values(idx_va, change, m)]),
                                            fd.train, fd.val, use, fd.fit, fd.stop)
    return {"pred": pred, "alpha": alpha, "m": m, "stop_rmse": score}


def fold_diagnostics(fd: FoldData, frl: FoldRL) -> dict:
    """RS-1d (i) and (ii) for the learned key, on the same random pairs and oracle analogues as step 1."""
    tr, va = fd.train, fd.val
    c_change = raft.offset_values(tr.future, tr.last)
    q_change = raft.offset_values(va.future, va.last)
    ok = raft.eligible(va.day, tr.day)
    k_rl = np.zeros((len(va.q), len(tr.q)))
    for g in range(N_GROUPS):
        rows = frl.va_group == g
        k_rl[rows] = frl.va_keys[rows] @ frl.lk.cand[g].T
    v_sim = dg._value_similarity(c_change, q_change)
    stratum = fd.d["stratum"].to_numpy()[va.pos[:, None] + np.arange(va.future.shape[1])[None, :]]
    hot_query = (stratum == "extreme").any(axis=1)
    rng = np.random.default_rng([dg.PAIR_SEED, int(fd.fold[1])])
    pairs = np.stack([rng.choice(np.flatnonzero(ok[i]), dg.N_PAIRS, replace=False) for i in range(len(va.q))])
    oracle = raft._top_k(np.where(ok, v_sim, -np.inf), N_ORACLE)
    return {"pair_key": np.take_along_axis(k_rl, pairs, axis=1), "pair_value": np.take_along_axis(v_sim, pairs, axis=1),
            "pair_hot": np.repeat(hot_query[:, None], dg.N_PAIRS, axis=1), "rank": dg._percentile_of(k_rl, oracle, ok),
            "hot_query": hot_query}


def summarise_diagnostics(parts: list[dict]) -> dict:
    from scipy.stats import spearmanr

    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out = {"key_value_spearman": {}, "oracle_rank_median": {}, "oracle_rank_mean": {}}
    for sub, mask in (("all", np.ones_like(cat["pair_hot"], bool)), ("heatwave queries", cat["pair_hot"])):
        out["key_value_spearman"][sub] = float(spearmanr(cat["pair_key"][mask].ravel(),
                                                         cat["pair_value"][mask].ravel()).statistic)
    for sub, qmask in (("all", np.ones(len(cat["hot_query"]), bool)), ("heatwave queries", cat["hot_query"])):
        r = cat["rank"][qmask].ravel()
        out["oracle_rank_median"][sub], out["oracle_rank_mean"][sub] = float(np.median(r)), float(np.mean(r))
    return out


# ------------------------------------------------------------------ one family


def run_family(short: str) -> dict:
    family = SHORT[short]
    frames: dict[tuple[str, str], list[pd.DataFrame]] = {}
    settings, encoders, diag_parts = {}, {}, []
    for fold in FOLDS:
        t0 = time.time()
        fd = FoldData.build(fold, family)
        lk = fit_learned_key(fd)
        encoders[fold] = {str(g): {"epochs": e.epochs, "early_stop_loss": e.best_loss} for g, e in lk.encoders.items()}
        frl = fold_rl(fd, lk)
        settings[fold] = {}
        for base in BASES:
            r = run_arm(fd, base, "none")
            frames.setdefault((base, "none"), []).append(long_rows(fd, r["pred"], f"{base}/none"))
            rl = run_rl(fd, base, frl)
            frames.setdefault((base, "RL"), []).append(long_rows(fd, rl["pred"], f"{base}/RL"))
            rand, alphas = [], []
            for s in RANDOM_SEEDS:
                rr = run_rl_rand(fd, base, rl["m"], s)
                rand.append(long_rows(fd, rr["pred"], f"{base}/RL-rand", seed=s))
                alphas.append(rr["alpha"])
            frames.setdefault((base, "RL-rand"), []).append(pd.concat(rand, ignore_index=True))
            settings[fold][base] = {"none_alpha": r["alpha"], "rl_alpha": rl["alpha"], "rl_m": rl["m"],
                                    "rl_stop_rmse": rl["stop_rmse"], "rand_alphas": alphas}
        diag_parts.append(fold_diagnostics(fd, frl))
        print(f"{short} {fold}: done in {time.time() - t0:.0f} s", flush=True)
    pooled = {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
    res = {"family": family, "rmse": {f"{b}/{a}": _rmse(df) for (b, a), df in pooled.items()}, "tests": {},
           "settings": settings, "encoders": encoders, "diagnostics": summarise_diagnostics(diag_parts)}
    for base in BASES:
        for s in STRATA:
            res["tests"][f"{base}|RL vs none|{s}"] = _test(pooled[(base, "none")], pooled[(base, "RL")], s)
            res["tests"][f"{base}|RL vs RL-rand|{s}"] = _test(pooled[(base, "RL-rand")], pooled[(base, "RL")], s)
            res["tests"][f"{base}|RL-rand vs none|{s}"] = _test(pooled[(base, "none")], pooled[(base, "RL-rand")], s)
    return res


# ------------------------------------------------------------------ report


def predictions_check(results: dict[str, dict], step1: dict[str, dict]) -> dict:
    """P15-P17 as pre-registered, per family and overall."""
    out = {}
    for short, res in results.items():
        t, dgn = res["tests"], res["diagnostics"]
        old = step1[short]["diagnostics"]["oracle_rank_median"]
        rl_rank = dgn["oracle_rank_median"]["all"]
        p15 = bool(rl_rank > 60 and rl_rank > old["raft, all"] and rl_rank > old["r0, all"])
        p16 = all(abs(t[f"{b}|RL vs none|all"]["delta"]) < 0.01 and not t[f"{b}|RL vs RL-rand|all"]["ci_high"] < 0
                  for b in ("B2", "B3"))
        p17 = bool(t["B0|RL vs none|all"]["ci_high"] < 0 and t["B0|RL vs RL-rand|all"]["ci_high"] < 0)
        out[short] = {"P15": p15, "P16": bool(p16), "P17": p17}
    out["both families"] = {p: all(v[p] for k, v in out.items() if k in results) for p in ("P15", "P16", "P17")}
    return out


def write_report(results: dict[str, dict], step1: dict[str, dict]) -> dict:
    checks = predictions_check(results, step1)
    L = ["# Retrieval study, step 7: a learned retrieval key (RS-7)", "",
         "Pre-registered in `context/decisions_retrieval.md` (RS-7, commit 0bde1ab) before anything was run. "
         "Development folds only. A key is learned so that past windows with similar 5-day futures lie close together "
         "(InfoNCE with in-batch negatives, as in dense retrieval), cross-fitted so that no window is retrieved with an "
         "encoder that saw it, and added to the RS-1 ridge testbed. Δ = RMSE change (°C); negative = the "
         "first-named is better; [95% CI] from the paired cluster jackknife.", "",
         "## Does the learned key find the right windows? (RS-1d)", "",
         "| Key | Oracle rank, median: all / heatwave queries | Key-value Spearman: all / heatwave queries |",
         "|---|---|---|"]
    for short, res in results.items():
        d, old = res["diagnostics"], step1[short]["diagnostics"]
        L.append(f"| {short}: learned (RL) | {d['oracle_rank_median']['all']:.1f} / "
                 f"{d['oracle_rank_median']['heatwave queries']:.1f} | {d['key_value_spearman']['all']:.3f} / "
                 f"{d['key_value_spearman']['heatwave queries']:.3f} |")
        for key, name in (("r0", "R0 (step 1)"), ("raft", "RAFT (step 1)")):
            L.append(f"| {short}: {name} | {old['oracle_rank_median'][f'{key}, all']:.1f} / "
                     f"{old['oracle_rank_median'][f'{key}, heatwave queries']:.1f} | "
                     f"{old['key_value_spearman'][f'{key}, all']:.3f} / "
                     f"{old['key_value_spearman'][f'{key}, heatwave queries']:.3f} |")
    L += ["", "The oracle rank is the median percentile, under each key, of the 5 eligible windows whose real next 5 days "
          "were closest to the query's (50 = chance, 100 = ranked first).", ""]
    for s in STRATA:
        L += [f"## The ladder, {STRATUM_NAMES[s]}", "",
              "| Family | Base | RMSE none | RMSE RL | RL vs none | RL vs RL-rand |", "|---|---|---|---|---|---|"]
        for short, res in results.items():
            for base in BASES:
                t = res["tests"]
                L.append(f"| {short} | {base} ({BASE_NAMES[base]}) | {res['rmse'][f'{base}/none'][s]:.3f} | "
                         f"{res['rmse'][f'{base}/RL'][s]:.3f} | {_d(t[f'{base}|RL vs none|{s}'])} | "
                         f"{_d(t[f'{base}|RL vs RL-rand|{s}'])} |")
        L.append("")
    L += ["## Predictions", "", "| Prediction | Tmax | WBGT | Both |", "|---|---|---|---|"]
    names = {"P15": "P15: the learned key ranks the oracle windows above the 60th percentile, above R0's and RAFT's",
             "P16": "P16 (decides): on B2 and B3, RL changes the error by less than 0.01 °C and does not beat RL-rand",
             "P17": "P17: on B0, RL helps (CI below 0) and beats RL-rand"}
    for p, name in names.items():
        L.append(f"| {name} | {checks['Tmax'][p]} | {checks['WBGT'][p]} | {checks['both families'][p]} |")
    L += ["", "## Settings", "",
          "Encoder epochs (early-stopped) per fold and group, and the m chosen for RL on each base, are in "
          "`step7.json` (`encoders`, `settings`).", ""]
    (OUT_DIR / "step7.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return checks


# ------------------------------------------------------------------ RS-8 stage 1: the relevance screen on C3-hop

M_FIXED = 20  # RS-8: RS-7's choice on B0-B2 in every fold, fixed before stage 1
PRED_DIR = REPO_ROOT / "predictions_v2"
C3HOP = {"Tmax": "A1prime_hw5_C3hop", "WBGT": "A2Lr_hw5_C3hop"}


def align_rows(train_q: pd.DatetimeIndex, query_dates: pd.DatetimeIndex) -> np.ndarray:
    """Positions of query_dates among the training windows (each must be one)."""
    pos = pd.Series(np.arange(len(train_q)), index=pd.DatetimeIndex(train_q)).reindex(pd.DatetimeIndex(query_dates))
    if pos.isna().any():
        raise ValueError("a forecast date has no training window")
    return pos.to_numpy(dtype=np.int64)


def screen_passes(test: dict) -> bool:
    """RS-8's stage 1 rule for one family: + RL beats + RL-rand on all days with the CI below 0."""
    return bool(test["ci_high"] < 0)


def screen_family(short: str) -> dict:
    """Stage 1 for one family: the RL values (m = 20) as an add-on to C3-hop's saved forecasts, against RL-rand."""
    from retrieval_study.screens import NetworkForecasts, screen_frames

    family = SHORT[short]
    frames: dict[str, list[pd.DataFrame]] = {"alone": [], "+real": [], "+rand": []}
    check, t_all = {}, time.time()
    step7 = json.loads((OUT_DIR / f"step7_{short}.json").read_text(encoding="utf-8"))["settings"]
    for fold in FOLDS:
        t0 = time.time()
        fd = FoldData.build(fold, family)
        frl = fold_rl(fd, fit_learned_key(fd))
        b3 = run_rl(fd, "B3", frl)  # reproduction check against RS-7's own B3 setting
        check[fold] = {"m": b3["m"], "stop_rmse": b3["stop_rmse"], "rs7_m": step7[fold]["B3"]["rl_m"],
                       "rs7_stop_rmse": step7[fold]["B3"]["rl_stop_rmse"],
                       "same": bool(b3["m"] == step7[fold]["B3"]["rl_m"]
                                    and abs(b3["stop_rmse"] - step7[fold]["B3"]["rl_stop_rmse"]) < 1e-9)}
        nf = NetworkForecasts.load(fd, PRED_DIR, C3HOP[short])
        rows = align_rows(fd.train.q, nf.inner.index)
        change = raft.offset_values(fd.train.future, fd.train.last)
        rand = []
        for s in RANDOM_SEEDS:
            idx_tr, idx_va = rand_draws(fd, s)
            rand.append((random_values(idx_tr, change, M_FIXED)[rows], random_values(idx_va, change, M_FIXED)))
        f = screen_frames(fd, nf, (frl.tr[M_FIXED][rows], frl.va[M_FIXED]), rand, "RL")
        for k in frames:
            frames[k].append(f[k])
        print(f"screen {short} {fold}: done in {time.time() - t0:.0f} s", flush=True)
    pooled = {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
    tests = {}
    for s in STRATA:
        tests[f"+RL vs +RL-rand|{s}"] = _test(pooled["+rand"], pooled["+real"], s)
        tests[f"+RL vs alone|{s}"] = _test(pooled["alone"], pooled["+real"], s)
        tests[f"+RL-rand vs alone|{s}"] = _test(pooled["alone"], pooled["+rand"], s)
    return {"family": family, "network": C3HOP[short], "m": M_FIXED,
            "rmse": {k: _rmse(v) for k, v in pooled.items()}, "tests": tests,
            "passes": screen_passes(tests["+RL vs +RL-rand|all"]), "reproduction_check": check,
            "minutes": (time.time() - t_all) / 60}


def write_screen_report(results: dict[str, dict]) -> dict:
    passes = {short: r["passes"] for short, r in results.items()}
    p18 = not any(passes.values())
    L = ["# Retrieval study, step 8, stage 1: the learned key as an add-on to C3-hop (RS-8)", "",
         "Pre-registered in `context/decisions_retrieval.md` (RS-8, commit 8b4d950) before anything was run. "
         "Development folds only; no network is trained. A ridge maps the learned key's retrieved values (m = 20) to "
         "C3-hop's error, fitted on C3-hop's saved forecasts for each fold's last 2 training years, and the same is done "
         "with random windows. Δ = RMSE change (°C); negative = the first-named is better; [95% CI] from the "
         "paired cluster jackknife.", "",
         "| Family | Stratum | C3-hop alone | + RL | + RL vs + RL-rand (decides) | + RL vs alone | + RL-rand vs alone |",
         "|---|---|---|---|---|---|---|"]
    for short, r in results.items():
        for s in STRATA:
            t = r["tests"]
            L.append(f"| {short} | {STRATUM_NAMES[s]} | {r['rmse']['alone'][s]:.3f} | {r['rmse']['+real'][s]:.3f} | "
                     f"{_d(t[f'+RL vs +RL-rand|{s}'])} | {_d(t[f'+RL vs alone|{s}'])} | "
                     f"{_d(t[f'+RL-rand vs alone|{s}'])} |")
    L += ["", "## The rule and the prediction", "",
          "Stage 1 passes for a family when + RL beats + RL-rand on all days with the CI below 0; only then does stage 2 "
          "(C3-hop trained with the learned key) run for that family.", ""]
    for short, ok in passes.items():
        t = results[short]["tests"]["+RL vs +RL-rand|all"]
        L.append(f"- {short}: {'passes, so stage 2 is due' if ok else 'fails, so stage 2 does not run'} "
                 f"({t['delta']:+.4f} [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}], p = {t['p_value']:.3f}, "
                 f"{t['n_clusters']} clusters).")
    L += [f"- P18 (stage 1 fails in both families): {'held' if p18 else 'failed'}.", "",
          "On heatwave days both add-ons, real and random alike, raise C3-hop's error: a correction fitted on all of "
          "2 years' days pulls the forecasts toward typical days (RS-1c). Only the comparison with the random add-on "
          "isolates what the learned key itself carries.", "",
          "## Reproduction check", "",
          "The learned key was rebuilt with RS-7's seeds. Its B3 setting matches RS-7's in every fold: "
          + ("yes." if all(c["same"] for r in results.values() for c in r["reproduction_check"].values())
             else "NO: see `step8.json`."), ""]
    (OUT_DIR / "step8.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return {"passes": passes, "P18": p18}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="RS-7: a learned retrieval key on the RS-1 testbed; RS-8: with C3-hop.")
    ap.add_argument("--family", choices=sorted(SHORT))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--screen", choices=sorted(SHORT), help="RS-8 stage 1 for one family")
    ap.add_argument("--screen-report", action="store_true", help="RS-8 stage 1 report from both families' results")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.screen:
        res = screen_family(args.screen)
        (OUT_DIR / f"step8_screen_{args.screen}.json").write_text(json.dumps(res, indent=2, default=float) + "\n",
                                                                   encoding="utf-8")
        print(f"wrote {OUT_DIR / f'step8_screen_{args.screen}.json'}")
    if args.screen_report:
        results = {s: json.loads((OUT_DIR / f"step8_screen_{s}.json").read_text(encoding="utf-8")) for s in SHORT}
        out = write_screen_report(results)
        (OUT_DIR / "step8.json").write_text(json.dumps({"stage1": results, "reading": out}, indent=2, default=float)
                                            + "\n", encoding="utf-8")
        print(f"wrote {OUT_DIR / 'step8.md'}")
    if args.family:
        res = run_family(args.family)
        (OUT_DIR / f"step7_{args.family}.json").write_text(json.dumps(res, indent=2, default=float) + "\n",
                                                           encoding="utf-8")
        print(f"wrote {OUT_DIR / f'step7_{args.family}.json'}")
    if args.report:
        results = {s: json.loads((OUT_DIR / f"step7_{s}.json").read_text(encoding="utf-8")) for s in SHORT}
        step1 = json.loads((OUT_DIR / "step1.json").read_text(encoding="utf-8"))
        checks = write_report(results, step1)
        (OUT_DIR / "step7.json").write_text(json.dumps({"results": results, "predictions": checks}, indent=2,
                                                       default=float) + "\n", encoding="utf-8")
        print(f"wrote {OUT_DIR / 'step7.md'}")


if __name__ == "__main__":
    main()
