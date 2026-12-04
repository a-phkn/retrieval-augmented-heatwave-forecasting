"""Smoke tests for the paper's figures: each one builds from the committed result files, and the numbers it plots
are the ones those files hold."""
from __future__ import annotations

import pytest

from paper import make_figures as mf


def test_every_key_keeps_one_colour_and_marker():
    assert set(mf.KEY_COLOURS) == set(mf.KEY_MARKERS)
    assert len(set(mf.KEY_COLOURS.values())) == len(mf.KEY_COLOURS)
    assert len(set(mf.KEY_MARKERS.values())) == len(mf.KEY_MARKERS)
    assert mf.CONTROL_GREY not in mf.KEY_COLOURS.values()


def test_fig2_numbers_come_from_the_step_reports():
    ladder = mf.ladder_deltas(mf.load("step1"), "Tmax")
    assert set(ladder) == {(lvl, key) for lvl in mf.LEVELS for key in ("R0", "RAFT")}
    d, lo, hi = ladder[("B0", "R0")]
    assert d == pytest.approx(-0.13360045458666114)  # step1.json: B0|R0 vs R0-rand|all
    assert lo < d < hi
    hourly = mf.hourly_deltas(mf.load("step1e"))
    assert set(hourly) == {(s, h) for s in ("S12", "S96") for h in ("H0", "H1")}
    assert hourly[("S12", "H0")][0] == pytest.approx(-0.10606192829815697)  # step1e.json: S12, H0|RAFT vs RAFT-rand


def test_fig3_numbers_come_from_the_step_reports():
    dg = mf.diagnostics(mf.load("step1"), "WBGT")
    assert dg["leads"] == [1, 2, 3, 4, 5]
    assert dg["bias"]["RAFT"][0] == pytest.approx(-2.8470774774332406)  # step1.json: WBGT cold_days_by_lead, lead 1
    assert dg["rank"][("R0", "heatwave")] == pytest.approx(50.883472962680884)
    assert dg["spearman"][("RAFT", "all")] == pytest.approx(0.061937903855549245)
    assert -0.3 < dg["oracle_bias"] < 0  # the best windows in the pool are nearly unbiased


def test_fig4_numbers_come_from_the_step_reports():
    eff = mf.upper_air_effects()
    assert eff["c3hop"][("WBGT", "direct")][0] == pytest.approx(-0.08257411146521898)  # step4.json
    assert eff["c3hop"][("WBGT", "Rz")][0] == pytest.approx(-0.02331651915676014)  # evaluation_v2/rz_gate.json
    assert eff["test"][("WBGT", "Rz")][0] == pytest.approx(-0.004249415669645984)  # test_results.json side-check
    assert eff["weeks"][("Tmax", "direct")][0] == pytest.approx(-0.0307, abs=5e-5)  # step9.json: B4 vs B3
    assert ("Tmax", "Rz") not in eff["c3hop"]  # never trained: its screen failed for Tmax


def test_fig5_numbers_come_from_the_step_reports():
    num = mf.learned_key_numbers()
    assert num["rank"][("Tmax", "RL")] == pytest.approx(72.33567001930305)  # step7.json diagnostics
    assert num["rank"][("Tmax", "R0")] == pytest.approx(59.95123437976227)  # step1.json diagnostics
    assert num["ladder"][("Tmax", "B0")][0] == pytest.approx(-0.29764202002883344)  # step7.json: B0|RL vs none|all
    assert num["c3hop"]["all days"][0] == pytest.approx(0.005545720765053108)  # step8.json stage 2


def test_fig6_numbers_come_from_the_step_reports():
    num = mf.week_numbers()
    assert num["skill"][("Tmax", "Ratnam-style")][2] == pytest.approx(100 * (1 - 0.9810300283210134), abs=1e-9)
    assert max(num["skill"][("WBGT", m)][2] for m in mf.WEEK_MODELS) == pytest.approx(100 * (1 - 0.949260141338),
                                                                                       abs=1e-6)  # B2 is best
    assert len(num["keys"][("WBGT", "Rz")]) == 3


@pytest.mark.parametrize("build", [mf.fig1, mf.fig2, mf.fig3, mf.fig4, mf.fig5, mf.fig6])
def test_figures_build(tmp_path, build):
    paths = build(tmp_path)
    assert [p.suffix for p in paths] == [".png", ".pdf"]
    assert all(p.stat().st_size > 1_000 for p in paths)
