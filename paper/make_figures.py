"""
Figures for the lead paper ("When does retrieval help a weather forecast?").

Every number comes from a committed result file in retrieval_study/results/ (or the other result folders named per
figure); nothing is recomputed from data, so a figure can only show what the reports already say.

Style (one look for every figure):
- each retrieval key keeps one colour in every figure (KEY_COLOURS, a colour-blind-checked categorical order);
  random-window controls and baselines are grey;
- a second cue besides colour: each key also has its own marker shape;
- thin marks, hairline grey grid and axes, text in ink colours, never in the series colour;
- sized for Scientific Reports: 183 mm double column, 7-8 pt Arial (DejaVu Sans where Arial is missing).

Run from the repo root:
    python -m paper.make_figures            -> every figure built so far
    python -m paper.make_figures --fig 2    -> one figure
Outputs go to paper/figures/ as PNG (300 dpi) and PDF.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be set first)
from matplotlib.lines import Line2D  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "retrieval_study" / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures"

MM = 1 / 25.4  # inches per millimetre
DOUBLE_COLUMN = 183 * MM

# One colour per key, in the validated categorical order (dataviz reference palette, light mode). The order is
# what keeps neighbouring colours apart for colour-blind readers; never reassign a key to another slot.
KEY_COLOURS = {
    "R0": "#257de0",      # slot 1, blue: our analogue key
    "RAFT": "#f47230",    # slot 2, orange
    "Rz": "#00b894",      # slot 3, aqua: the 500 hPa pattern, retrieved
    "LW": "#6a4ce2",      # slot 7, violet: the season so far (yellow fails the colour check beside RAFT's orange)
    "RL": "#ee7fac",      # slot 5, magenta: the learned key (shown only beside grey keys: it fails beside orange)
    "direct": "#008a17",  # slot 6, green: information given directly
    "Rg": "#f2a600",      # slot 4, yellow: regional key (in no figure)
    "AnEn": "#ec4647",    # slot 8, red: the ECMWF-keyed analogue ensemble (in no figure)
}
KEY_MARKERS = {"R0": "o", "RAFT": "s", "Rz": "D", "LW": "^", "RL": "v", "direct": "p", "Rg": "h", "AnEn": "X"}
CONTROL_GREY = "#9c9c9c"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

LEVELS = ("B0", "B1", "B2", "B3")
LEVEL_LABELS = {"B0": "B0\nhistory", "B1": "B1\n+season", "B2": "B2\n+Delhi", "B3": "B3\n+region"}


def apply_style() -> None:
    """The shared matplotlib look."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,  # editable text in the PDF
        "savefig.dpi": 300,
    })


def load(name: str, folder: Path = RESULTS) -> dict:
    """A committed result file, e.g. load("step1") reads retrieval_study/results/step1.json."""
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    """Write the figure as PNG and PDF and return both paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"]
    for p in paths:
        fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def interval(test: dict) -> tuple[float, float, float]:
    """(delta, CI low, CI high) of one paired cluster-jackknife comparison."""
    return test["delta"], test["ci_low"], test["ci_high"]


def panel_label(ax: plt.Axes, letter: str, title: str) -> None:
    """Bold panel letter, then the panel title, at the top left."""
    ax.set_title(f"$\\bf{{{letter}}}$  {title}", loc="left", pad=6)


def point(ax: plt.Axes, x: float, est: tuple[float, float, float], colour: str, marker: str,
          filled: bool = True) -> None:
    """One estimate with its 95% interval: a vertical line and a marker ringed in white."""
    d, lo, hi = est
    ax.plot([x, x], [lo, hi], color=colour, lw=1.2, solid_capstyle="round", zorder=2)
    ax.plot([x], [d], marker=marker, ms=5, color=colour, mfc=colour if filled else "white", mec="white" if filled
            else colour, mew=0.9 if filled else 1.1, ls="none", zorder=3)


def zero_line(ax: plt.Axes) -> None:
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)


# ---------------------------------------------------------------------------------------------- Fig. 2


def ladder_deltas(step1: dict, family: str) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Each key against its own random-window control at each information level, all days:
    {(level, key): (delta, CI low, CI high)}, delta = RMSE(key) - RMSE(random windows) in deg C."""
    tests = step1[family]["tests"]
    return {(lvl, key): interval(tests[f"{lvl}|{key} vs {key}-rand|all"]) for lvl in LEVELS for key in ("R0", "RAFT")}


def hourly_deltas(step1e: dict) -> dict[tuple[str, str], tuple[float, float, float]]:
    """RAFT against its random-window control on hourly data: {(window, base): (delta, lo, hi)}, window S12 or S96,
    base H0 (the input window only) or H1 (plus the time of day and year)."""
    return {(s, h): interval(step1e[s]["tests"][f"{h}|RAFT vs RAFT-rand"]) for s in ("S12", "S96") for h in ("H0", "H1")}


def fig2(out_dir: Path = OUT_DIR) -> list[Path]:
    """The information ladder: each key's gain over random windows as the model learns more (a, b), and RAFT where
    its benchmarks live, on hourly data (c)."""
    apply_style()
    step1, step1e = load("step1"), load("step1e")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN, 62 * MM), gridspec_kw={"width_ratios": [1, 1, 0.78]})
    off = {"R0": -0.13, "RAFT": 0.13}

    for ax, (letter, family, title) in zip(axes[:2], (("a", "Tmax", "Tmax, 1–5 days"),
                                                       ("b", "WBGT", "WBGT, 1–5 days"))):
        deltas = ladder_deltas(step1, family)
        zero_line(ax)
        for i, lvl in enumerate(LEVELS):
            for key in ("R0", "RAFT"):
                point(ax, i + off[key], deltas[(lvl, key)], KEY_COLOURS[key], KEY_MARKERS[key])
        d0 = deltas[("B0", "R0")][0]
        ax.annotate(f"R0  {d0:+.3f}".replace("-", "−"), (0 + off["R0"], d0), xytext=(6, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=6.5, color=INK)
        if letter == "a":  # name the other series once, beside its first point
            ax.annotate("RAFT", (0 + off["RAFT"], deltas[("B0", "RAFT")][2]), xytext=(0, 5),
                        textcoords="offset points", va="bottom", ha="center", fontsize=6.5, color=INK)
        ax.set_xticks(range(len(LEVELS)), [LEVEL_LABELS[lvl] for lvl in LEVELS])
        ax.set_xlim(-0.55, len(LEVELS) - 0.45)
        ax.set_ylim(-0.17, 0.025)
        panel_label(ax, letter, title)
    axes[1].tick_params(labelleft=False)
    axes[0].set_ylabel("RMSE change vs random windows (°C)")

    ax = axes[2]
    hd = hourly_deltas(step1e)
    zero_line(ax)
    for i, s in enumerate(("S12", "S96")):
        point(ax, i - 0.12, hd[(s, "H0")], KEY_COLOURS["RAFT"], KEY_MARKERS["RAFT"], filled=True)
        point(ax, i + 0.12, hd[(s, "H1")], KEY_COLOURS["RAFT"], KEY_MARKERS["RAFT"], filled=False)
    d12 = hd[("S12", "H0")][0]
    ax.annotate(f"{d12:+.3f}".replace("-", "−"), (-0.12, d12), xytext=(6, 0), textcoords="offset points",
                va="center", ha="left", fontsize=6.5, color=INK)
    ax.set_xticks([0, 1], ["12-hour\nwindow", "96-hour\nwindow"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.15, 0.02)
    ax.set_ylabel("RMSE change vs random windows (°C)")
    panel_label(ax, "c", "RAFT on hourly data")
    ax.legend(handles=[
        Line2D([], [], marker="s", ms=5, color=KEY_COLOURS["RAFT"], mec="white", ls="none", label="window only"),
        Line2D([], [], marker="s", ms=5, color=KEY_COLOURS["RAFT"], mfc="white", mew=1.1, ls="none",
               label="+ time of day and year"),
    ], loc="lower right", handletextpad=0.3, borderaxespad=0.2)

    fig.legend(handles=[
        Line2D([], [], marker=KEY_MARKERS["R0"], ms=5, color=KEY_COLOURS["R0"], mec="white", ls="none",
               label="R0, our analogue key"),
        Line2D([], [], marker=KEY_MARKERS["RAFT"], ms=5, color=KEY_COLOURS["RAFT"], mec="white", ls="none",
               label="RAFT (Han et al. 2025)"),
    ], loc="upper left", bbox_to_anchor=(0.06, 1.07), ncol=2, handlelength=1.2, columnspacing=1.6)
    fig.tight_layout(w_pad=1.2)
    return save(fig, out_dir, "fig2_information_ladder")


# ---------------------------------------------------------------------------------------------- Fig. 3

RAFT_BENCHMARK_SPEARMAN = 0.60  # RAFT's reported key-value correlation on ETTh1 (Han et al. 2025), quoted in RS-1


def diagnostics(step1: dict, family: str) -> dict:
    """The RS-1d diagnostics of one family: key-value Spearman and the oracle analogues' median rank (each for
    "all" queries and "heatwave" queries), the analogues' bias on heatwave target days by lead, and the oracle
    analogues' bias on the same rows (all leads pooled)."""
    dg = step1[family]["diagnostics"]
    out: dict = {"spearman": {}, "rank": {}}
    for key, name in (("R0", "r0"), ("RAFT", "raft")):
        for subset, label in (("all", "all"), ("heatwave", "heatwave queries")):
            out["spearman"][(key, subset)] = dg["key_value_spearman"][f"{name}, {label}"]
            out["rank"][(key, subset)] = dg["oracle_rank_median"][f"{name}, {label}"]
    rows = dg["cold_days_by_lead"]
    out["leads"] = [r["lead"] for r in rows]
    out["bias"] = {"R0": [r["r0_bias"] for r in rows], "RAFT": [r["raft_bias"] for r in rows]}
    out["oracle_bias"] = dg["forecasts"]["oracle"]["heatwave days"]["bias"]
    return out


def fig3(out_dir: Path = OUT_DIR) -> list[Path]:
    """Why the analogues fail: similar pasts are not followed by similar futures (a), the keys cannot find the windows
    whose futures match (b), and the analogues are far too cold on heatwave days although the pool holds hot futures
    (c, d)."""
    apply_style()
    step1 = load("step1")
    dg = {fam: diagnostics(step1, fam) for fam in ("Tmax", "WBGT")}
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COLUMN, 62 * MM))
    off = {("R0", "all"): -0.24, ("R0", "heatwave"): -0.08, ("RAFT", "all"): 0.08, ("RAFT", "heatwave"): 0.24}

    for ax, what, letter, title in ((axes[0], "spearman", "a", "Key–value correlation"),
                                    (axes[1], "rank", "b", "Rank of the best windows")):
        for i, fam in enumerate(("Tmax", "WBGT")):
            for (key, subset), dx in off.items():
                v = dg[fam][what][(key, subset)]
                ax.plot([i + dx], [v], marker=KEY_MARKERS[key], ms=5, ls="none", color=KEY_COLOURS[key],
                        mfc=KEY_COLOURS[key] if subset == "all" else "white",
                        mec="white" if subset == "all" else KEY_COLOURS[key], mew=0.9 if subset == "all" else 1.1,
                        zorder=3)
        ax.set_xticks([0, 1], ["Tmax", "WBGT"])
        ax.set_xlim(-0.6, 1.6)
        panel_label(ax, letter, title)
    ax = axes[0]
    zero_line(ax)
    ax.axhline(RAFT_BENCHMARK_SPEARMAN, color=INK_SECONDARY, lw=0.8, zorder=1)
    ax.text(0.5, RAFT_BENCHMARK_SPEARMAN - 0.02, "RAFT's benchmark (ETTh1)", ha="center", va="top", fontsize=6.5,
            color=INK_SECONDARY)
    ax.set_ylim(-0.1, 0.7)
    ax.set_ylabel("Spearman correlation")
    ax = axes[1]
    ax.axhline(50, color=INK_SECONDARY, lw=0.8, zorder=1)
    ax.text(0.5, 48.8, "chance", ha="center", va="top", fontsize=6.5, color=INK_SECONDARY)
    ax.set_ylim(40, 100)
    ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
    ax.set_ylabel("Median rank (percentile; 100 = first)")

    for ax, fam, letter in ((axes[2], "Tmax", "c"), (axes[3], "WBGT", "d")):
        d = dg[fam]  # no zero line here: the best windows' bias (about 0 °C) is the reference
        ax.axhline(d["oracle_bias"], color=CONTROL_GREY, lw=1.2, zorder=1)
        for key in ("R0", "RAFT"):
            ax.plot(d["leads"], d["bias"][key], color=KEY_COLOURS[key], lw=1.4, marker=KEY_MARKERS[key], ms=4.5,
                    mec="white", mew=0.8, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.annotate(key, (d["leads"][-1], d["bias"][key][-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=6.5, color=INK)
        ax.annotate("best windows in the pool", (5.85, d["oracle_bias"]), xytext=(0, -3), textcoords="offset points",
                    va="top", ha="right", fontsize=6.5, color=INK_SECONDARY)
        ax.set_xticks(d["leads"])
        ax.set_xlim(0.7, 5.9)
        ax.set_ylim(-5.2, 0.5)
        ax.set_xlabel("Lead (days)")
        panel_label(ax, letter, f"{fam} heatwave days")
    axes[2].set_ylabel("Bias of the analogues' forecast (°C)")
    axes[3].tick_params(labelleft=False)

    fig.legend(handles=[
        Line2D([], [], marker=KEY_MARKERS["R0"], ms=5, color=KEY_COLOURS["R0"], mec="white", ls="none",
               label="R0, our analogue key"),
        Line2D([], [], marker=KEY_MARKERS["RAFT"], ms=5, color=KEY_COLOURS["RAFT"], mec="white", ls="none",
               label="RAFT"),
        Line2D([], [], marker="o", ms=5, color=INK_SECONDARY, mec="white", ls="none", label="all queries"),
        Line2D([], [], marker="o", ms=5, color=INK_SECONDARY, mfc="white", mew=1.1, ls="none",
               label="queries with a heatwave target day"),
    ], loc="upper left", bbox_to_anchor=(0.06, 1.07), ncol=4, handlelength=1.2, columnspacing=1.6)
    fig.tight_layout(w_pad=1.0)
    return save(fig, out_dir, "fig3_why_analogues_fail")


# ---------------------------------------------------------------------------------------------- Fig. 4

UPPER_AIR_PANELS = (("ridge", "a", "Ridge (B3), 1–5 days"), ("c3hop", "b", "C3-hop, 1–5 days"),
                    ("test", "c", "C3-hop, 2019–2021"), ("weeks", "d", "Ridge (B3), weeks 2–3"))
UPPER_AIR_KINDS = ("Rz", "direct", "control")


def upper_air_effects() -> dict[str, dict[tuple[str, str], tuple[float, float, float]]]:
    """The 500 hPa pattern retrieved (Rz), given directly, and the shuffled-year control of the direct input, each
    against the same model without it, all days: {panel: {(family, kind): (delta, CI low, CI high)}}.

    Sources: ridge = step2 (B3 + Rz / + its 20 PCs vs B3); c3hop = step4 (direct and its control) and
    evaluation_v2/rz_gate (C3-hop + Rz, WBGT; never trained for Tmax, whose screen failed); test = step6 (direct,
    2019-2021) and the test run's Rz side-check (WBGT); weeks = step9 (B3 + Rz vs B3, and B4 vs B3, where B4 adds the
    500 hPa PCs and the last 60 days to B3)."""
    s2, s4, s6, s9 = load("step2"), load("step4"), load("step6"), load("step9")
    gate = load("rz_gate", REPO_ROOT / "evaluation_v2")["gate"]
    side = load("test_results", REPO_ROOT / "evaluation_test")["exploratory"]["rz_side_check"]["all"]
    out: dict[str, dict] = {panel: {} for panel, _, _ in UPPER_AIR_PANELS}
    for fam in ("Tmax", "WBGT"):
        out["ridge"][(fam, "Rz")] = interval(s2[fam]["info"]["tests"]["Rz vs B3|all"])
        out["ridge"][(fam, "direct")] = interval(s2[fam]["info"]["tests"]["Rz-direct vs B3|all"])
        out["c3hop"][(fam, "direct")] = interval(s4[fam]["tests"]["vs C3-hop|all"])
        out["c3hop"][(fam, "control")] = interval(s4[fam]["control vs C3-hop"]["all"])
        out["test"][(fam, "direct")] = interval(s6[fam]["tests"]["vs C3-hop|all"])
        out["weeks"][(fam, "Rz")] = interval(s9["results"][fam]["tests"]["Rz@B3 vs B3"])
        out["weeks"][(fam, "direct")] = interval(s9["results"][fam]["tests"]["B4 vs B3"])
    out["c3hop"][("WBGT", "Rz")] = interval(gate["ctrl_all"])
    out["test"][("WBGT", "Rz")] = interval(side)
    return out


def fig4(out_dir: Path = OUT_DIR) -> list[Path]:
    """Direct against retrieved upper-air information: wherever the 500 hPa pattern helps, it helps more given
    directly than retrieved, in the ridge and in C3-hop, on the development years, on 2019-2021 and at 2-3 weeks."""
    apply_style()
    eff = upper_air_effects()
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COLUMN, 62 * MM), sharey=True)
    off = {"Rz": -0.2, "direct": 0.0, "control": 0.2}
    colour = {"Rz": KEY_COLOURS["Rz"], "direct": KEY_COLOURS["direct"], "control": CONTROL_GREY}
    marker = {"Rz": KEY_MARKERS["Rz"], "direct": KEY_MARKERS["direct"], "control": KEY_MARKERS["direct"]}
    for ax, (panel, letter, title) in zip(axes, UPPER_AIR_PANELS):
        zero_line(ax)
        for i, fam in enumerate(("Tmax", "WBGT")):
            for kind in UPPER_AIR_KINDS:
                est = eff[panel].get((fam, kind))
                if est is not None:
                    point(ax, i + off[kind], est, colour[kind], marker[kind])
                elif kind == "Rz":  # Rz was never trained into C3-hop for Tmax: say so where its marker would be
                    ax.text(i + off[kind], 0.008, "not\nrun", ha="center", va="bottom", fontsize=5.5,
                            color=INK_SECONDARY, linespacing=0.9)
        ax.set_xticks([0, 1], ["Tmax", "WBGT"])
        ax.set_xlim(-0.55, 1.55)
        panel_label(ax, letter, title)
    for kind, dx in (("Rz", -6), ("direct", 6)):  # name the two values the text compares, in panel b
        d = eff["c3hop"][("WBGT", kind)][0]
        ax = axes[1]
        ax.annotate(f"{d:+.3f}".replace("-", "−"), (1 + off[kind], d), xytext=(dx, 0), textcoords="offset points",
                    va="center", ha="right" if dx < 0 else "left", fontsize=6.5, color=INK)
    axes[0].set_ylim(-0.17, 0.06)
    axes[0].set_ylabel("RMSE change vs the same model without it (°C)")
    fig.legend(handles=[
        Line2D([], [], marker=KEY_MARKERS["Rz"], ms=5, color=KEY_COLOURS["Rz"], mec="white", ls="none",
               label="Rz: 500 hPa pattern, retrieved"),
        Line2D([], [], marker=KEY_MARKERS["direct"], ms=5.5, color=KEY_COLOURS["direct"], mec="white", ls="none",
               label="the same information given directly"),
        Line2D([], [], marker=KEY_MARKERS["direct"], ms=5.5, color=CONTROL_GREY, mec="white", ls="none",
               label="control: another year's pattern on the same dates"),
    ], loc="upper left", bbox_to_anchor=(0.06, 1.07), ncol=3, handlelength=1.2, columnspacing=1.6)
    fig.tight_layout(w_pad=0.8)
    return save(fig, out_dir, "fig4_direct_vs_retrieved")


# ---------------------------------------------------------------------------------------------- Fig. 5


def learned_key_numbers() -> dict:
    """The learned key (RL) beside the hand-made keys: oracle-analogue median rank and key-value Spearman on all
    queries (step1 for R0 and RAFT, step7 for RL); RL's gain over no retrieval on the ridge by level (step7); and
    C3-hop retrained with RL's values against C3-hop, Tmax (step8 stage 2)."""
    s1, s7, s8 = load("step1"), load("step7")["results"], load("step8")
    out: dict = {"rank": {}, "spearman": {}, "ladder": {}}
    for fam in ("Tmax", "WBGT"):
        dg = s1[fam]["diagnostics"]
        for key, name in (("R0", "r0"), ("RAFT", "raft")):
            out["rank"][(fam, key)] = dg["oracle_rank_median"][f"{name}, all"]
            out["spearman"][(fam, key)] = dg["key_value_spearman"][f"{name}, all"]
        out["rank"][(fam, "RL")] = s7[fam]["diagnostics"]["oracle_rank_median"]["all"]
        out["spearman"][(fam, "RL")] = s7[fam]["diagnostics"]["key_value_spearman"]["all"]
        for lvl in LEVELS:
            out["ladder"][(fam, lvl)] = interval(s7[fam]["tests"][f"{lvl}|RL vs none|all"])
    st2 = s8["stage2"]["Tmax"]["tests"]
    out["c3hop"] = {"all days": interval(st2["vs C3-hop|all"]), "heatwave days": interval(st2["vs C3-hop|extreme"])}
    return out


def fig5(out_dir: Path = OUT_DIR) -> list[Path]:
    """A learned retriever finds the right windows (a, b) and helps the ridge at every level (c), but adds nothing to
    C3-hop (d). The hand-made keys are grey here so that the learned key stands out."""
    apply_style()
    num = learned_key_numbers()
    rl = KEY_COLOURS["RL"]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COLUMN, 62 * MM), gridspec_kw={"width_ratios": [0.8, 0.8, 1.5, 0.7]})
    off = {"R0": -0.22, "RAFT": 0.0, "RL": 0.22}
    for ax, what, letter, title, ylab in ((axes[0], "rank", "a", "Rank of the best windows",
                                           "Median rank (percentile; 100 = first)"),
                                          (axes[1], "spearman", "b", "Key–value correlation", "Spearman correlation")):
        for i, fam in enumerate(("Tmax", "WBGT")):
            for key in ("R0", "RAFT", "RL"):
                colour = rl if key == "RL" else CONTROL_GREY
                ax.plot([i + off[key]], [num[what][(fam, key)]], marker=KEY_MARKERS[key], ms=5.5 if key == "RL" else 5,
                        color=colour, mec="white", mew=0.9, ls="none", zorder=3)
        ax.set_xticks([0, 1], ["Tmax", "WBGT"])
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylabel(ylab)
        panel_label(ax, letter, title)
    axes[0].axhline(50, color=INK_SECONDARY, lw=0.8, zorder=1)
    axes[0].text(0.5, 48.8, "chance", ha="center", va="top", fontsize=6.5, color=INK_SECONDARY)
    axes[0].set_ylim(40, 100)
    zero_line(axes[1])
    axes[1].set_ylim(-0.05, 0.6)
    for ax, what in ((axes[0], "rank"), (axes[1], "spearman")):  # name the learned key once, at its WBGT value
        v = num[what][("WBGT", "RL")]
        ax.annotate("learned", (1 + off["RL"], v), xytext=(0, 6), textcoords="offset points", ha="center",
                    va="bottom", fontsize=6.5, color=INK)

    ax = axes[2]
    zero_line(ax)
    xs = {("Tmax", lvl): i for i, lvl in enumerate(LEVELS)} | {("WBGT", lvl): i + 5 for i, lvl in enumerate(LEVELS)}
    for (fam, lvl), x in xs.items():
        point(ax, x, num["ladder"][(fam, lvl)], rl, KEY_MARKERS["RL"])
    ax.set_xticks(list(xs.values()), [lvl for _, lvl in xs])
    for x, fam in ((1.5, "Tmax"), (6.5, "WBGT")):  # group names inside the plot, where no interval reaches
        ax.text(x, -0.33, fam, ha="center", va="center", fontsize=7, color=INK)
    ax.set_xlim(-0.6, 8.6)
    ax.set_ylim(-0.36, 0.02)
    ax.set_ylabel("RMSE change vs no retrieval (°C)")
    panel_label(ax, "c", "The ridge, by information level")

    ax = axes[3]
    zero_line(ax)
    for i, stratum in enumerate(("all days", "heatwave days")):
        point(ax, i, num["c3hop"][stratum], rl, KEY_MARKERS["RL"])
    ax.set_xticks([0, 1], ["all\ndays", "heatwave\ndays"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.25, 0.12)
    ax.set_ylabel("RMSE change vs C3-hop (°C)")
    panel_label(ax, "d", "C3-hop, Tmax")

    fig.legend(handles=[
        Line2D([], [], marker=KEY_MARKERS["RL"], ms=5.5, color=rl, mec="white", ls="none",
               label="RL, the learned key"),
        Line2D([], [], marker=KEY_MARKERS["R0"], ms=5, color=CONTROL_GREY, mec="white", ls="none", label="R0"),
        Line2D([], [], marker=KEY_MARKERS["RAFT"], ms=5, color=CONTROL_GREY, mec="white", ls="none", label="RAFT"),
    ], loc="upper left", bbox_to_anchor=(0.06, 1.07), ncol=3, handlelength=1.2, columnspacing=1.6)
    fig.tight_layout(w_pad=1.0)
    return save(fig, out_dir, "fig5_learned_retriever")


# ---------------------------------------------------------------------------------------------- Fig. 6

WEEKS = ("week 1", "week 2", "week 3")
WEEK_MODELS = ("damped persistence", "Ratnam-style", "B1", "B2", "B3", "B4")
WEEK_KEYS = ("RAFT", "Rz", "LW")


def week_numbers() -> dict:
    """Two to three weeks ahead (step9): each model's skill over climatology by week, 100 x (1 - RMSE / RMSE of
    climatology), and each key's change against its random control at B3 by week."""
    r = load("step9")["results"]
    out: dict = {"skill": {}, "keys": {}}
    for fam in ("Tmax", "WBGT"):
        clim = r[fam]["rmse"]["climatology"]
        for m in WEEK_MODELS:
            out["skill"][(fam, m)] = [100 * (1 - r[fam]["rmse"][m][w] / clim[w]) for w in WEEKS]
        for key in WEEK_KEYS:
            out["keys"][(fam, key)] = [interval(r[fam]["tests"][f"{key}@B3 vs {key}-rand@B3, {w}"]) for w in WEEKS]
    return out


def fig6(out_dir: Path = OUT_DIR) -> list[Path]:
    """Two to three weeks ahead: little is predictable (a, b), and no key's gain over random windows grows with the
    lead (c, d)."""
    apply_style()
    num = week_numbers()
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COLUMN, 62 * MM))
    x = [1, 2, 3]
    for ax, fam, letter in ((axes[0], "Tmax", "a"), (axes[1], "WBGT", "b")):
        zero_line(ax)
        best = max(WEEK_MODELS, key=lambda m: num["skill"][(fam, m)][2])
        for m in WEEK_MODELS:
            if m != best:
                ax.plot(x, num["skill"][(fam, m)], color=AXIS, lw=1.0, zorder=2, solid_capstyle="round")
        ax.plot(x, num["skill"][(fam, best)], color=INK, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.6, zorder=3,
                solid_capstyle="round")
        v3 = num["skill"][(fam, best)][2]  # the label sits above every line from week 2 on
        ax.text(3.25, 17, f"best at week 3:\n{best}, {v3:.1f}%", ha="right", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks(x, ["week 1", "week 2", "week 3"])
        ax.set_xlim(0.7, 3.3)
        ax.set_ylim(-3, 30)
        panel_label(ax, letter, f"{fam}: skill over climatology")
    axes[0].set_ylabel("Skill over climatology (%)")
    axes[1].tick_params(labelleft=False)
    axes[1].sharey(axes[0])

    off = {"RAFT": -0.2, "Rz": 0.0, "LW": 0.2}
    for ax, fam, letter in ((axes[2], "Tmax", "c"), (axes[3], "WBGT", "d")):
        zero_line(ax)
        for key in WEEK_KEYS:
            for i, est in enumerate(num["keys"][(fam, key)]):
                point(ax, x[i] + off[key], est, KEY_COLOURS[key], KEY_MARKERS[key])
        ax.set_xticks(x, ["week 1", "week 2", "week 3"])
        ax.set_xlim(0.6, 3.4)
        panel_label(ax, letter, f"{fam}: keys vs random windows")
    lo = min(e[1] for v in num["keys"].values() for e in v)
    hi = max(e[2] for v in num["keys"].values() for e in v)
    pad = 0.15 * (hi - lo)
    axes[2].set_ylim(lo - pad, hi + pad)
    axes[3].sharey(axes[2])
    axes[3].tick_params(labelleft=False)
    axes[2].set_ylabel("RMSE change vs random windows (°C)")

    fig.legend(handles=[
        Line2D([], [], color=INK, lw=1.6, label="best model at week 3"),
        Line2D([], [], color=AXIS, lw=1.0, label="other models"),
        Line2D([], [], marker=KEY_MARKERS["RAFT"], ms=5, color=KEY_COLOURS["RAFT"], mec="white", ls="none",
               label="RAFT"),
        Line2D([], [], marker=KEY_MARKERS["Rz"], ms=5, color=KEY_COLOURS["Rz"], mec="white", ls="none",
               label="Rz, 500 hPa pattern"),
        Line2D([], [], marker=KEY_MARKERS["LW"], ms=5, color=KEY_COLOURS["LW"], mec="white", ls="none",
               label="LW, the last 60 days"),
    ], loc="upper left", bbox_to_anchor=(0.06, 1.07), ncol=5, handlelength=1.4, columnspacing=1.4)
    fig.tight_layout(w_pad=1.0)
    return save(fig, out_dir, "fig6_two_to_three_weeks")


# ---------------------------------------------------------------------------------------------- Fig. 1 (schematic)

BOX = "#f2f2f2"
LADDER = (("B0", "the target's last 14 days only"),
          ("B1", "+ the season (day of year, normal)"),
          ("B2", "+ every Delhi input"),
          ("B3", "+ the region (Rg's readings)"),
          ("B4", "+ 500 hPa pattern, last 60 days"))
KEY_ROWS = (("R0", "Delhi's last 14 days", "ridge, networks"),
            ("Rg", "27 upwind points, 3 days", "networks"),
            ("Rz", "500 hPa fields, 3 days", "ridge, C3-hop"),
            ("RAFT", "shape of the last 14 days", "ridge, add-on"),
            ("LW", "the last 60 days", "ridge"),
            ("RL", "learned from B3's inputs", "ridge, C3-hop"),
            ("AnEn", "ECMWF's forecast", "Tmax, 2016–18"))


def fig1(out_dir: Path = OUT_DIR) -> list[Path]:
    """Study design: the years (a), what the ridge testbed knows at each level (b), and the retrieval keys with their
    controls (c). A schematic: no data."""
    apply_style()
    fig = plt.figure(figsize=(DOUBLE_COLUMN, 104 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.36, 1], width_ratios=[1, 1.12], hspace=0.28, wspace=0.08)
    ax_t, ax_l, ax_k = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for ax in (ax_t, ax_l, ax_k):
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    # a: the years, drawn to a schematic scale (the training years are compressed) and labelled with the real years
    ax = ax_t
    segments = [(0.00, 0.30, "#e7e7e7", INK, "1980–2006: training years"),
                (0.30, 0.38, "#c2c2c2", INK, "f1"), (0.38, 0.46, "#b0b0b0", INK, "f2"),
                (0.46, 0.54, "#c2c2c2", INK, "f3"), (0.54, 0.62, "#b0b0b0", INK, "f4"),
                (0.62, 1.00, INK, "white", "2019 – Sep 2026: scored once")]
    for x0, x1, fill, ink, label in segments:
        ax.add_patch(plt.Rectangle((x0, 0.42), x1 - x0 - 0.004, 0.24, color=fill, lw=0))
        ax.text((x0 + x1) / 2, 0.54, label, ha="center", va="center", fontsize=6.5, color=ink)
    ax.text(0.46, 0.72, "development: validation blocks 2007–2018", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.text(0.81, 0.72, "locked test, frozen on 19 Oct 2026", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.text(0.46, 0.36, "retrieval study, steps 1–9,\neach pre-registered before it ran", ha="center", va="top",
            fontsize=6.5, color=INK_SECONDARY)
    ax.text(0.81, 0.36, "later looks (2019–2021 upper air,\nECMWF) are descriptive", ha="center", va="top",
            fontsize=6.5, color=INK_SECONDARY)
    ax.text(0.15, 0.36, "each fold trains on\nall earlier years", ha="center", va="top", fontsize=6.5,
            color=INK_SECONDARY)
    ax.text(0.0, 1.02, r"$\bf{a}$  The years (not to scale)", ha="left", va="bottom", fontsize=7.5, color=INK)

    # b: the information ladder
    ax = ax_l
    ax.text(0.0, 1.02, r"$\bf{b}$  The ridge testbed: what the model knows", ha="left", va="bottom", fontsize=7.5,
            color=INK)
    h, gap, y0 = 0.15, 0.035, 0.08
    for i, (lvl, desc) in enumerate(LADDER):
        y = y0 + i * (h + gap)
        fill = "#e6f3e8" if lvl == "B4" else BOX
        ax.add_patch(plt.Rectangle((0.12, y), 0.86, h, color=fill, lw=0))
        ax.text(0.155, y + h / 2, lvl, ha="left", va="center", fontsize=7, color=INK, fontweight="bold")
        ax.text(0.27, y + h / 2, desc, ha="left", va="center", fontsize=6.5, color=INK)
    top = y0 + 4 * (h + gap) + h
    ax.annotate("", xy=(0.05, top), xytext=(0.05, y0), arrowprops={"arrowstyle": "-|>", "color": INK_SECONDARY,
                                                                   "lw": 0.8, "shrinkA": 0, "shrinkB": 0})
    ax.text(0.02, (y0 + top) / 2, "more information", rotation=90, ha="right", va="center", fontsize=6.5,
            color=INK_SECONDARY)

    # c: the keys
    ax = ax_k
    ax.text(0.0, 1.02, r"$\bf{c}$  Retrieval keys: what each one matches on", ha="left", va="bottom", fontsize=7.5,
            color=INK)
    ax.text(1.0, 0.955, "tested in", ha="right", va="center", fontsize=6.5, color=INK_SECONDARY)
    rows = list(KEY_ROWS) + [("control", "random past windows", "beside every key"),
                             ("direct", "the key's numbers as inputs", "ridge, C3-hop")]
    step = 0.88 / len(rows)
    for i, (key, what, where) in enumerate(rows):
        y = 0.88 - i * step
        colour = CONTROL_GREY if key == "control" else KEY_COLOURS[key]
        marker = "o" if key == "control" else KEY_MARKERS[key]
        ax.plot([0.03], [y], marker=marker, ms=5.5, color=colour, mec="white", mew=0.8, ls="none")
        ax.text(0.07, y, key, ha="left", va="center", fontsize=6.5, color=INK, fontweight="bold")
        ax.text(0.24, y, what, ha="left", va="center", fontsize=6.5, color=INK)
        ax.text(1.0, y, where, ha="right", va="center", fontsize=6.5, color=INK_SECONDARY)
    return save(fig, out_dir, "fig1_study_design")


FIGURES = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--fig", type=int, choices=sorted(FIGURES), help="build one figure (default: all)")
    args = ap.parse_args()
    for n in ([args.fig] if args.fig else sorted(FIGURES)):
        for p in FIGURES[n]():
            print(p.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
