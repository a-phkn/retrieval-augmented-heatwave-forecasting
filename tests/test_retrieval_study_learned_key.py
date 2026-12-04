"""retrieval_study/learned_key.py (RS-7) on synthetic data: no fold data, no network training on real years."""
import numpy as np
import pandas as pd
import pytest

from retrieval_study import learned_key as lk
from retrieval_study import raft


def test_oracle_candidates_are_the_closest_eligible_changes():
    rng = np.random.default_rng(0)
    n = 120
    change = rng.normal(size=(n, 5))
    day = np.arange(n) * 7  # windows a week apart: neighbours closer than 19 days overlap
    got = lk.oracle_candidates(change, day, k=5, chunk=16)
    for i in range(n):
        ok = np.abs(day - day[i]) >= raft.OVERLAP_DAYS
        d = np.sqrt(((change - change[i]) ** 2).mean(axis=1))
        expect = np.flatnonzero(ok)[np.argsort(d[ok], kind="stable")[:5]]
        assert set(got[i]) == set(expect)
        assert ok[got[i]].all() and i not in got[i]


def test_each_window_is_retrieved_with_an_encoder_that_never_saw_its_year():
    years = np.repeat(np.arange(1980, 1992), 10)
    for g in range(3):
        own, early = lk.encoder_split(years, g)
        assert not (own & (years % 3 == g)).any() and own[years % 3 != g].all()
        assert sorted(set(years[early])) == sorted(set(years[own]))[-2:]
    q = pd.to_datetime(["1980-05-01", "1981-05-01", "1982-05-01", "2016-05-01"])
    assert list(lk.group_of(q)) == [1980 % 3, 1981 % 3, 1982 % 3, 2016 % 3]


def test_the_encoder_learns_a_planted_similarity():
    rng = np.random.default_rng(1)
    n, p = 900, 12
    x = rng.normal(size=(n, p))
    change = np.outer(x[:, 0] + 0.8 * x[:, 3], np.linspace(1.0, 2.0, 5)) + 0.05 * rng.normal(size=(n, 5))
    day = np.arange(n) * 20  # no window overlaps another
    pos = lk.oracle_candidates(change, day, k=5)
    early = np.arange(n) >= 700
    enc = lk.train_encoder(x, pos, early, seed=3, max_epochs=30, patience=5)
    z = enc.embed(x)
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0)
    q = np.arange(700, n)  # windows the encoder did not train on
    sim = z[q] @ z.T
    sim[np.arange(len(q)), q] = -np.inf
    rank = [100 * np.mean(sim[i] < sim[i, pos[q[i], 0]]) for i in range(len(q))]
    assert np.median(rank) > 90  # it learned that x0 and x3 decide the future
    raw = x[q] @ x.T
    raw[np.arange(len(q)), q] = -np.inf
    raw_rank = [100 * np.mean(raw[i] < raw[i, pos[q[i], 0]]) for i in range(len(q))]
    assert np.median(rank) > np.median(raw_rank)


def test_learned_values_are_softmax_weighted_changes_of_eligible_neighbours():
    cand_keys = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.6, 0.8]])
    cand = {g: cand_keys for g in range(3)}
    c_day = np.array([0, 100, 200, 300])
    change = np.arange(20, dtype=float).reshape(4, 5)
    q_keys, q_group, q_day = np.array([[1.0, 0.0]]), np.array([0]), np.array([5])  # candidate 0 overlaps the query
    nb = lk.learned_neighbours(q_keys, q_group, q_day, cand, c_day, m_max=3)
    assert list(nb.idx[1][0]) == [1, 3, 2]  # by cosine, without the overlapping candidate 0
    v = raft.retrieved_values(nb, change, m=2)
    w = np.exp(np.array([0.8, 0.6]) / lk.TAU)
    w /= w.sum()
    assert np.allclose(v[0], w[0] * change[1] + w[1] * change[3])


def test_the_screen_aligns_forecast_dates_with_training_windows_and_applies_its_rule():
    train_q = pd.date_range("2014-03-01", periods=10, freq="D")
    assert list(lk.align_rows(train_q, train_q[[7, 2, 9]])) == [7, 2, 9]
    with pytest.raises(ValueError, match="no training window"):
        lk.align_rows(train_q, pd.DatetimeIndex(["2016-01-01"]))
    assert lk.screen_passes({"ci_high": -0.001}) and not lk.screen_passes({"ci_high": 0.0})
    assert lk.M_FIXED == 20  # fixed by RS-8 before stage 1


def test_stage2_appends_each_windows_standardised_values_on_all_input_days():
    from dataclasses import dataclass

    @dataclass
    class Split:
        X: np.ndarray
        query_dates: pd.Series

    train_q = pd.date_range("2001-04-01", periods=6, freq="D")
    val_q = pd.date_range("2010-04-01", periods=2, freq="D")
    rng = np.random.default_rng(2)
    tr, va = rng.normal(3.0, 2.0, size=(6, 5)), rng.normal(size=(2, 5))
    values = lk.window_values(train_q, val_q, tr, va)
    assert np.allclose(values.loc[train_q].mean(), 0) and np.allclose(values.loc[train_q].std(ddof=0), 1)
    assert np.allclose(values.loc[val_q], (va - tr.mean(axis=0)) / tr.std(axis=0))  # scaled as the training windows
    split = Split(X=np.zeros((2, lk.INPUT_DAYS, 3), np.float32), query_dates=pd.Series(val_q[::-1]))
    out = lk.with_values(split, values)
    assert out.X.shape == (2, lk.INPUT_DAYS, 8) and (out.X[:, :, :3] == 0).all()
    assert np.allclose(out.X[0, :, 3:], values.loc[val_q[1]].to_numpy()[None, :])  # its own window, every input day
    with pytest.raises(ValueError, match="no retrieved values"):
        lk.with_values(Split(X=split.X, query_dates=pd.Series(pd.to_datetime(["2012-01-01", "2012-01-02"]))), values)
    with pytest.raises(ValueError, match="twice"):
        lk.window_values(train_q, train_q[:2], tr, va)


def test_stage2_reading_applies_the_rule_the_control_and_p19():
    def t(delta, hi):
        return {"delta": delta, "ci_low": delta - 0.01, "ci_high": hi}

    assert lk.stage2_reading({"vs C3-hop|all": t(-0.004, 0.002)}, "Tmax") == {
        "helps": False, "control": "not needed", "P19": True}
    assert lk.stage2_reading({"vs C3-hop|all": t(-0.020, -0.005)}, "Tmax") == {
        "helps": True, "control": "due", "P19": False}  # a gain above RS-7's 0.014 on B3
    both = {"vs C3-hop|all": t(-0.010, -0.002), "vs the RL-rand control|all": t(-0.006, -0.001)}
    assert lk.stage2_reading(both, "Tmax") == {"helps": True, "control": "passed", "P19": True}
    both["vs the RL-rand control|all"] = t(-0.001, 0.004)
    assert lk.stage2_reading(both, "Tmax")["control"] == "failed"
    assert lk.stage2_lines("Tmax", {"status": "not complete"})[-2] == "Not complete yet (not complete)."


def test_the_random_control_uses_equal_weights():
    change = np.arange(20, dtype=float).reshape(4, 5)
    idx = np.array([[2, 0, 1], [3, 1, 0]])
    assert np.allclose(lk.random_values(idx, change, 2), [change[[2, 0]].mean(axis=0), change[[3, 1]].mean(axis=0)])
    with pytest.raises(ValueError, match="fewer than m"):
        lk.random_values(np.array([[2, -1]]), change, 2)
