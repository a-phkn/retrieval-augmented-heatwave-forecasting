"""retrieval_study/long_lead.py (RS-9) on synthetic data: no fold data, nothing from the real years."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from retrieval_study import long_lead as ll
from retrieval_study import raft


def test_windows_keep_21_days_inside_the_block_and_60_days_of_history():
    idx = pd.date_range("2000-01-01", periods=200, freq="D")
    d = pd.DataFrame({"t": np.arange(200, dtype=float)}, index=idx)
    kept = ll.keep_dates(idx, idx[[30, 59, 60, 100, 170, 180]], end=idx[190])
    assert list(kept) == list(idx[[60, 100, 170]])  # 30, 59: too little history; 180: day 21 after the end
    w = ll.make_week_windows(d, "t", kept)
    assert np.allclose(w.weeks[0], [63, 70, 77])  # means of days 60-66, 67-73, 74-80
    assert np.allclose(w.inputs[0], np.arange(46, 60)) and w.last[0] == 59
    with pytest.raises(ValueError, match="missing"):
        ll.make_week_windows(d, "t", idx[[10]])


def test_neighbours_and_random_draws_respect_the_overlap_rule():
    rng = np.random.default_rng(0)
    n = 80
    day = np.arange(n) * 5
    keys = ll._unit(rng.normal(size=(n, 6)))
    got = ll.nearest(keys, day, keys, day, overlap=35, k=4, metric="cosine", chunk=16)
    x = rng.normal(size=(n, 10))
    got_rms = ll.nearest(x, day, x, day, overlap=35, k=3, metric="rms", chunk=16)
    draw = ll.random_draw(day, day, 35, 5, seed=[1, 2])
    for i in range(n):
        ok = np.abs(day - day[i]) >= 35
        sim = keys @ keys[i]
        assert list(got[i]) == list(np.flatnonzero(ok)[np.argsort(-sim[ok], kind="stable")[:4]])
        dist = ((x - x[i]) ** 2).sum(axis=1)
        assert set(got_rms[i]) == set(np.flatnonzero(ok)[np.argsort(dist[ok], kind="stable")[:3]])
        assert len(set(draw[i])) == 5 and ok[draw[i]].all()


def test_values_are_the_neighbours_weekly_values():
    c_values = np.arange(12, dtype=float).reshape(4, 3)
    v = ll.mean_values(np.array([[0, 2], [1, -1]]), c_values)
    assert np.allclose(v[0], (c_values[0] + c_values[2]) / 2) and np.isnan(v[1]).all()
    nb = raft.Neighbours(idx={1: np.array([[2, 0, 1]]), 2: np.array([[1, 3, -1]])},
                         sim={1: np.array([[0.9, 0.5, 0.1]]), 2: np.array([[0.8, 0.7, np.nan]])})
    v = ll.raft_week_values(nb, c_values, m=2)
    w1 = np.exp(np.array([0.9, 0.5]) / raft.TEMPERATURE)
    w2 = np.exp(np.array([0.8, 0.7]) / raft.TEMPERATURE)
    w1, w2 = w1 / w1.sum(), w2 / w2.sum()
    assert v.shape == (1, 6)  # 3 weekly values per key period, nothing pooled
    assert np.allclose(v[0, :3], w1[0] * c_values[2] + w1[1] * c_values[0])
    assert np.allclose(v[0, 3:], w2[0] * c_values[1] + w2[1] * c_values[3])


def test_damped_persistence_recovers_one_factor_per_week():
    rng = np.random.default_rng(3)
    a = rng.normal(size=5000)
    y = np.column_stack([0.6 * a, 0.3 * a, 0.1 * a]) + 0.01 * rng.normal(size=(5000, 3))
    assert np.allclose(ll.fit_phi(a, y), [0.6, 0.3, 0.1], atol=0.005)


def test_rows_carry_the_week_the_hot_season_and_the_query_dates_cluster():
    q = pd.DatetimeIndex(["2010-03-14", "2010-03-15", "2010-07-31", "2010-08-01"])
    w = ll.WeekWindows(q=q, pos=np.zeros(4, dtype=int), inputs=np.zeros((4, 14)), last=np.zeros(4),
                       weeks=np.arange(12.0).reshape(4, 3), day=np.zeros(4, dtype=int))
    df = ll.week_rows(SimpleNamespace(val=w, fold="f2"), np.ones((4, 3)), "m")
    assert list(df["stratum"].iloc[::3]) == ["other", ll.HOT, ll.HOT, "other"]
    assert list(df["lead"].iloc[:3]) == [1, 2, 3]
    assert df["target_date"].iloc[2] - df["query_date"].iloc[2] == pd.Timedelta(days=14)
    assert df["cluster_id"].nunique() == 3 and np.allclose(df["error"], 1.0 - df["actual"])


def _t(hi: float) -> dict:
    return {"delta": hi - 0.01, "ci_low": hi - 0.02, "ci_high": hi}


def _family(raft_b2=False, b4=True, rz_b3=True, rz_b4=False, rz_vs_ratnam=0.01, best_w3=0.95) -> dict:
    tests = {}
    for b in ll.BASES:
        for key in ll.KEYS:
            good = (key == "RAFT" and b == "B2" and raft_b2) or (key == "Rz" and ((b == "B3" and rz_b3)
                                                                                 or (b == "B4" and rz_b4)))
            tests[f"{key}@{b} vs {b}"] = _t(-0.001 if good else 0.01)
            tests[f"{key}@{b} vs {key}-rand@{b}"] = _t(-0.001 if good else 0.01)
    tests["B4 vs B3"] = _t(-0.001 if b4 else 0.01)
    tests["Rz@B1 vs Ratnam-style"] = _t(rz_vs_ratnam)
    return {"tests": tests, "rmse": {"climatology": {"week 3": 1.0}, "B3": {"week 3": best_w3}}}


def test_the_reading_applies_the_rule_and_each_prediction():
    r = ll.reading({"Tmax": _family(), "WBGT": _family(b4=False, rz_b3=False)})
    assert all(r[p]["holds"] for p in ("P20", "P21", "P22", "P23", "P24"))
    r = ll.reading({"Tmax": _family(raft_b2=True, rz_b4=True, rz_vs_ratnam=-0.001, best_w3=0.85), "WBGT": _family()})
    assert not r["P20"]["holds"] and r["P20"]["RAFT helps at"] == {"Tmax": ["B2"], "WBGT": []}
    assert r["P21"]["holds"] and not r["P22"]["holds"] and not r["P23"]["holds"] and not r["P24"]["holds"]
    t = _family()["tests"]
    assert ll.helps(t, "Rz", "B3") and not ll.helps(t, "LW", "B3")
    t["Rz@B3 vs Rz-rand@B3"] = _t(0.002)  # beats the base but not its random control
    assert not ll.helps(t, "Rz", "B3")
