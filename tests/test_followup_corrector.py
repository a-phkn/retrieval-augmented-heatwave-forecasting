"""followup/corrector.py (P3-2) on synthetic data: no forecast archive, nothing from the test years."""
import numpy as np
import pandas as pd

from followup import corrector as co


def test_the_running_bias_uses_only_the_previous_60_target_days():
    t = np.arange(100)
    err = np.arange(100, dtype=float)
    m = co.running_bias(t, t, err)  # lead 1: the target day is the query day
    assert np.isclose(m[80], err[20:80].mean())  # target days 20-79
    assert np.isclose(m[25], err[0:25].mean())  # 25 rows, enough
    assert np.isnan(m[10])  # 10 rows, fewer than 20
    later = co.running_bias(t, t + 3, err)  # lead 4: target days run 3 ahead of the query day
    assert np.isclose(later[80], err[17:77].mean())  # target days 20-79 are rows 17-76


def test_the_hot_correction_needs_ten_earlier_hot_rows():
    t = np.arange(0, 200, 5)
    err = np.arange(len(t), dtype=float)
    m = co.earlier_mean(t, t, err)
    assert np.isnan(m[9]) and np.isclose(m[10], err[:10].mean()) and np.isclose(m[30], err[:30].mean())


def test_the_blend_weight_recovers_a_known_mix_and_is_clipped():
    rng = np.random.default_rng(0)
    n = 120
    t = np.arange(n)
    g, c = rng.normal(size=n), rng.normal(size=n)
    w = co.blend_weight(t, t, 0.3 * c + 0.7 * g, g, c)
    assert np.isclose(w[100], 0.3) and w[10] == 0.0  # fewer than 20 rows: no blend
    assert np.isclose(co.blend_weight(t, t, 2 * c - g, g, c)[100], 1.0)  # least squares gives 2: clipped
    assert np.isclose(co.blend_weight(t, t, 2 * g - c, g, c)[100], 0.0)  # least squares gives -1: clipped


def test_corrections_remove_a_steady_bias_and_a_separate_hot_day_bias():
    q = pd.date_range("2024-01-01", periods=150, freq="D")
    rows = []
    for lead in (1, 2):
        actual = 30 + np.sin(np.arange(150) / 7.0)
        hot = (np.arange(150) % 3) == 0
        pred = actual + np.where(hot, 3.0, 1.0)
        rows.append(pd.DataFrame({"query_date": q, "lead": lead, "target_date": q + pd.Timedelta(days=lead - 1),
                                  "actual": actual, "pred": pred,
                                  "thr": np.where(hot, pred - 0.1, np.inf)}))
    df = pd.concat(rows, ignore_index=True)
    b = co.correct_b(df)
    assert np.allclose(b[:10], df["pred"].to_numpy()[:10])  # no 20-day history yet: raw
    c = co.correct_c(df, b)
    late_hot = (df["query_date"] >= "2024-03-01").to_numpy() & np.isfinite(df["thr"].to_numpy())
    assert np.allclose(c[late_hot], df["actual"].to_numpy()[late_hot])  # the hot-row bias of 3 is removed exactly
    late_other = (df["query_date"] >= "2024-03-01").to_numpy() & ~np.isfinite(df["thr"].to_numpy())
    assert np.allclose(c[late_other], b[late_other])  # other rows keep (b)


def test_the_reading_rule():
    assert co.verdict({"ci_high": -0.01}, 0.02, 9) == "improves"
    assert co.verdict({"ci_high": -0.01}, 0.06, 9) == "does not improve"  # heatwave days worse by > 0.05
    assert co.verdict({"ci_high": 0.01}, -0.5, 9) == "does not improve"
    assert co.verdict({"ci_high": -0.01}, 0.0, 4) == "descriptive"  # fewer than 5 clusters
    assert co.verdict({"error": "too few clusters"}, 0.0, 9) == "descriptive"
