"""v2_fix/ecmwf_trigger.py and build_test_hourly.py (proposed A9) on hand-made data (offline)."""
import numpy as np
import pandas as pd
import pytest

from v2.risk_control import crc_threshold
from v2_fix import build_test_hourly as bt
from v2_fix import ecmwf_trigger as fx


def season_days(years=(2024, 2025, 2026)) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.concatenate([pd.date_range(f"{y}-03-15", f"{y}-09-30").to_numpy() for y in years]))


def test_each_seasons_threshold_comes_from_the_other_seasons():
    days = season_days()
    rng = np.random.default_rng(0)
    event = pd.Series(rng.uniform(size=len(days)) < 0.4, index=days)
    score = pd.Series(event.to_numpy() * 2.0 + rng.normal(0, 1, len(days)), index=days)
    score[days.year == 2025] += 50.0  # if 2025 calibrated itself, its threshold would move with it
    fire, lams = fx.loso(score, event, 0.20)
    for y in (2024, 2025, 2026):
        cal = days.year != y
        assert lams[y] == crc_threshold(score[cal].to_numpy(), event[cal].to_numpy(bool), 0.20)
    assert (fire[days.year == 2025] == 1.0).all()  # far above the others' thresholds: always fires
    assert set(fire.unique()) <= {0.0, 1.0}


def test_the_rates_handle_averaged_fires():
    days = pd.date_range("2024-05-01", periods=6)
    event = pd.Series([True, True, True, False, False, False], index=days)
    fire = pd.Series([1.0, 0.5, 0.0, 0.0, 0.2, 1.0], index=days)  # seeds' fires averaged, as model_fire returns
    r = fx.rates(fire, event)
    assert r["miss_rate"] == pytest.approx((0 + 0.5 + 1) / 3) and r["false_alarm_rate"] == pytest.approx(1.2 / 3)
    assert r["peirce"] == pytest.approx(1 - 0.5 - 0.4) and r["triggers_per_season"] == {2024: pytest.approx(2.7)}


def test_all_triggers_use_the_same_in_season_days():
    days = pd.date_range("2023-12-01", "2026-12-31")
    event = pd.Series(days.dayofyear % 3 == 0, index=days)
    full = pd.Series(np.arange(len(days), dtype=float), index=days)
    short = full[days >= "2025-02-19"]  # like AIFS Single
    idx = fx.common_days([full, short, full.where(days.month != 6)], event)
    assert idx.min() >= pd.Timestamp("2025-03-15") and idx.max() <= pd.Timestamp("2026-09-30")
    assert not (idx.month == 6).any() and ((idx.month >= 3) & (idx.month <= 9)).all()
    ec = {"X": {1: short}}
    out = fx.run(ec, {1: full}, {1: full}, {1: pd.Series(0.5, index=days)}, event, 0.2)
    row = out["X"][1]
    assert row["days"] == len(fx.common_days([short, full, full, pd.Series(0.5, index=days)], event))
    assert set(row["triggers"]) == {"ECMWF", "C3-hop", "persistence", fx.REGISTERED}
    assert row["seasons"] == [2025, 2026]


def test_persistence_uses_the_issue_days_value_and_the_ensemble_its_seed_mean():
    days = pd.date_range("2024-05-01", periods=5)
    rest = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=days)
    p = fx.persistence_scores(rest, leads=(1, 2))
    assert list(p[1]) == [1.0, 2.0, 3.0, 4.0] and p[2].index[0] == days[2] and p[2].iloc[0] == 1.0
    pred = pd.DataFrame({"lead": [1, 1, 1, 1], "target_date": [days[0], days[0], days[1], days[1]],
                         "seed": [0, 1, 0, 1], "pred": [30.0, 32.0, 28.0, 29.0]})
    e = fx.ensemble_scores(pred)
    assert list(e[1]) == [31.0, 28.5]


def test_the_dev_check_matches_to_noise_and_catches_real_differences():
    t = pd.date_range("2018-12-31 22:00", periods=3, freq="h")
    a = pd.DataFrame({"time": t.repeat(2), "cell": [1, 2] * 3, "wbgt": [30.0, 31.0, 29.0, 28.0, np.nan, 27.5]})
    b = a.sample(frac=1.0, random_state=1)[["cell", "wbgt", "time"]]  # other row and column order
    assert bt.same_rows(a, b)[0]
    noisy = a.assign(wbgt=a["wbgt"] * (1 + 1e-15))
    assert bt.same_rows(noisy, b)[0]
    assert not bt.same_rows(a.assign(wbgt=a["wbgt"] + 0.01), b)[0]
    assert not bt.same_rows(a.iloc[1:], b)[0]
