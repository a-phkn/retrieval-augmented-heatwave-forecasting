"""
Tables for the lead paper, built only from committed result files (as paper/make_figures.py is).

Table 1: the locked test (2019-01-01 to 2026-09-06). Part (a) is each model's RMSE; part (b) the four pre-registered
hypotheses. Sources: evaluation_test/test_results.json (our models and the ridges) and
evaluation_post_test/foundation_baselines.json (climatology, persistence and the two foundation models, scored on the
same windows after the test).

Table 2 (the 24 pre-registered predictions) is prose from context/decisions_retrieval.md and lives in the draft.

Run from the repo root:  python -m paper.make_tables   -> paper/tables/table1.md
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "paper" / "tables"
MINUS = "−"

FAMILIES = (("WBGT (physical)", "WBGT"), ("Tmax", "Tmax"))
# (label, source, key in that source)
MODELS = (("C3-hop (ours)", "test", "C3-hop"), ("C3-hop + Rg", "test", "C3hop_Rg"),
          ("Delhi-only LSTM", "test", "control"), ("LSTM + Rg", "test", "Rg"),
          ("Ridge", "test", "ridge"), ("Ridge, hot days weighted", "test", "ridge_hw5"),
          ("Chronos-2, zero-shot", "fb", "Chronos-2 (Amazon)"), ("TimesFM 3.0, zero-shot", "fb", "TimesFM 3.0 (Google)"),
          ("Persistence", "fb", "persistence"), ("Climatology", "fb", "climatology"))
HYPOTHESES = (("H1", "C3-hop vs the Delhi-only LSTM", "all days"),
              ("H2", "C3-hop vs the Delhi-only LSTM", "heatwave days"),
              ("H3", "C3-hop vs the hot-day-weighted ridge", "heatwave days"),
              ("H4", "LSTM + Rg vs the Delhi-only LSTM", "all days"))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def f3(x: float, sign: bool = False) -> str:
    return (f"{x:+.3f}" if sign else f"{x:.3f}").replace("-", MINUS)


def pval(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def model_rmse() -> dict[str, dict[tuple[str, str], float]]:
    """{model label: {(family, stratum): RMSE}}, stratum "all" or "extreme" (heatwave days)."""
    test = load(REPO_ROOT / "evaluation_test" / "test_results.json")["exploratory"]
    fb = load(REPO_ROOT / "evaluation_post_test" / "foundation_baselines.json")
    out: dict[str, dict] = {}
    for label, src, key in MODELS:
        out[label] = {}
        for fam, short in FAMILIES:
            for stratum in ("all", "extreme"):
                if src == "test":
                    out[label][(short, stratum)] = test[fam]["rmse"][key][stratum]["rmse"]
                else:
                    out[label][(short, stratum)] = fb[fam][key][f"rmse_{stratum}"]
    return out


def table1() -> str:
    """Table 1 as Markdown: (a) RMSE by model, (b) H1-H4."""
    rmse = model_rmse()
    cols = [("WBGT", "all"), ("WBGT", "extreme"), ("Tmax", "all"), ("Tmax", "extreme")]
    lines = ["| Model | WBGT, all days | WBGT, heatwave days | Tmax, all days | Tmax, heatwave days |",
             "|---|---|---|---|---|"]
    for label, _, _ in MODELS:
        lines.append(f"| {label} | " + " | ".join(f3(rmse[label][c]) for c in cols) + " |")
    primary = load(REPO_ROOT / "evaluation_test" / "test_results.json")["primary"]
    lines += ["", "| Hypothesis | Comparison (WBGT) | Days | ΔRMSE (°C) [95% CI] | p | Holm p | Supported |",
              "|---|---|---|---|---|---|---|"]
    for h, comparison, days in HYPOTHESES:
        t = primary[h]
        lines.append(f"| {h} | {comparison} | {days} | {f3(t['delta'], True)} [{f3(t['ci_low'], True)}, "
                     f"{f3(t['ci_high'], True)}] | {pval(t['p_value'])} | {pval(t['p_holm'])} | "
                     f"{'yes' if t['supported'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "table1.md"
    out.write_text(table1(), encoding="utf-8")
    print(out.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
