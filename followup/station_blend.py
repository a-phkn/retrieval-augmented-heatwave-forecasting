"""
P3-3 (iii), the step that waited for P3-2 (pre-registered 2026-11-05 in context/decisions_phase3.md, with the
clarifications of 2026-11-10 and 2026-12-01): the P3-2 variants against the station, Tmax. Post-test and descriptive.

- Station truth: the records rebuilt in P3-7, which replaced the GHCN file (P3-7 step 3): Safdarjung's `tmax`, and
  Palam's hourly maximum as a descriptive second station.
- Forecasts: P3-2's variants of each P3-1 model (raw, (b), (c), (d)) and C3-hop's ensemble mean, raw and (b), computed
  by followup.corrector exactly as in its run (the corrections are fitted on ERA5 errors). The script first checks
  that it reproduces followup/results/corrector.json's all-day RMSEs.
- Scores and tests as P3-3 (followup.station_check): each forecast against ERA5, against the station and
  station-mapped; each variant against C3-hop under each truth on all days, the heat season and station heatwave days
  (label rule), with the clear-change rule; R-point warnings; the cold-bias split on station heatwave days.
- Added, descriptive: P3-2's own comparisons ((b), (c), (d) against the raw forecast; (d) against (b)) with the
  station as the truth.

Run from repo root:  python -m followup.station_blend  -> followup/results/station_blend.{md,json}
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from followup import corrector as co
from followup import global_models as gm
from followup import station_check as sc

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "followup" / "results"
CORRECTOR_JSON = OUT_DIR / "corrector.json"
FAMILY = "Tmax"
FORECASTS = ("raw", "(b)", "(c)", "(d)", "C3-hop", "C3-hop (b)")
VARIANTS = ("raw", "(b)", "(c)", "(d)")
P32_PAIRS = (("raw", "(b)"), ("raw", "(c)"), ("raw", "(d)"), ("(b)", "(d)"))
TOLERANCE = 1e-9


def p32_frames(extract: pd.DataFrame) -> dict[str, dict[str, pd.DataFrame]]:
    """{model: {forecast: frame}}: P3-2's Tmax forecasts on each model's rows, as followup.corrector computes them."""
    c3 = co.c3_rows(FAMILY)
    c3_b = c3.assign(pred=co.correct_b(c3))
    out = {}
    for model in co.MODELS:
        series = co.by_lead_series(extract, model, co.TARGET[FAMILY])
        if not series:
            continue
        g = gm.align(c3, series, model)
        rows = g[gm.KEY]
        c3_at, c3_b_at = gm.restrict(c3, rows), gm.restrict(c3_b, rows)
        b = co.correct_b(g)
        c = co.correct_c(g, b)
        d, _ = co.blend(g, b, c3_b_at["pred"].to_numpy())
        out[model] = {"raw": co._frame(g, g["pred"].to_numpy(), model), "(b)": co._frame(g, b, f"{model} (b)"),
                      "(c)": co._frame(g, c, f"{model} (c)"), "(d)": co._frame(g, d, f"{model} (d)"),
                      "C3-hop": co._frame(g, c3_at["pred"].to_numpy(), "C3-hop"),
                      "C3-hop (b)": co._frame(g, c3_b_at["pred"].to_numpy(), "C3-hop (b)")}
    return out


def reproduction_check(frames: dict[str, dict[str, pd.DataFrame]], committed: dict) -> float:
    """The largest difference between these forecasts' all-day RMSE against ERA5 and P3-2's committed one. Raises if
    any differs by more than TOLERANCE, or if a model or forecast is missing on either side."""
    worst = 0.0
    for model, fr in frames.items():
        for name in FORECASTS:
            ref = committed[FAMILY][model]["scores"][name]["all"]["rmse"]
            diff = abs(co._rmse(fr[name]) - ref)
            if not diff <= TOLERANCE:
                raise ValueError(f"{model} {name}: RMSE differs from corrector.json by {diff}")
            worst = max(worst, diff)
    if set(frames) != {m for m in committed[FAMILY] if m != "C3-hop, every test row"}:
        raise ValueError("the models differ from corrector.json's")
    return worst


def one_model(fr: dict[str, pd.DataFrame], st: pd.DataFrame, thr_era5: pd.Series, coef: dict[int, dict]) -> dict | None:
    """Every forecast of one model on the days the station observed, scored and tested as P3-3's (iii)."""
    rows = {name: sc.station_rows(fr[name], st, thr_era5, coef) for name in FORECASTS}
    if rows["raw"].empty:
        return None
    vs_c3 = {v: sc.paired(rows["C3-hop"], rows[v]) for v in VARIANTS}
    return {**sc._period(rows["raw"]),
            "views": {name: sc.three_views(r) for name, r in rows.items()},
            "vs_c3hop": vs_c3,
            "clear_change": {v: {s: sc.clear_change(t["era5"][s], t["station"][s]) for s in sc.TEST_STRATA}
                             for v, t in vs_c3.items()},
            "p32_vs_station": {f"{c} vs {p}": sc.paired(rows[p], rows[c]) for p, c in P32_PAIRS},
            "warnings": {name: sc.warnings_table(r) for name, r in rows.items()},
            "cold_bias": {name: sc.cold_bias(r) for name, r in rows.items()}}


# ------------------------------------------------------------------ report


def _rm(views: dict, view: str, stratum: str) -> str:
    return sc._num(views[view][stratum]["rmse"])


def _d(t: dict) -> str:
    if "error" in t or "delta" not in t:
        return "no test"
    if not np.isfinite(t.get("ci_low", np.nan)):
        return f"{t['delta']:+.3f} (no CI)"
    return f"{t['delta']:+.3f} [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}]"


def write_report(res: dict) -> None:
    L = ["# P3-3 (iii), second step: the P3-2 variants against the station (Tmax)", "",
         "Pre-registered 2026-11-05 in `context/decisions_phase3.md` (P3-3, with the clarifications of 2026-11-10 and "
         "2026-12-01). Post-test and descriptive. The forecasts are P3-2's (`followup/results/corrector.md`), on the "
         "days the station observed (to August 2025). RMSE in °C; Δ = new minus old (negative = better); [95% CI] from "
         "the paired cluster jackknife (none below 5 clusters, fragile below 10). Station heatwave days: the label "
         "rule (normal + 3) on the station's own record.", "",
         f"Reproduction check: every all-day RMSE against ERA5 equals `corrector.json`'s (largest difference "
         f"{res['reproduction']:.1e}).", ""]
    for station, models in res["stations"].items():
        L += [f"## {sc.ISD_TITLES[station]}", ""]
        for model, r in models.items():
            tag = " (added after P3-1's first results)" if model in gm.ADDED_LATER else ""
            L += [f"### {model}{tag}", "",
                  f"Target days {r['first_target']} to {r['last_target']}; {r['rows']} rows, {r['clusters']} clusters.",
                  "", "| Forecast | All days vs ERA5 | All days vs station | Station-mapped | Station heatwave days vs "
                  "ERA5 | Station heatwave days vs station | Cold bias there (forecast - station) |",
                  "|---|---|---|---|---|---|---|"]
            for name in FORECASTS:
                v, cb = r["views"][name], r["cold_bias"][name]["label"]["all_leads"]
                L.append(f"| {name} | {_rm(v, 'era5', 'all')} | {_rm(v, 'station', 'all')} | "
                         f"{_rm(v, 'station_mapped', 'all')} | {_rm(v, 'era5', 'st_label')} | "
                         f"{_rm(v, 'station', 'st_label')} | {sc._num(cb.get('forecast_minus_station'), '+.2f')} |")
            L += ["", "| P3-2's comparison | All days, vs ERA5 | All days, vs station | Station heatwave days, vs station |",
                  "|---|---|---|---|"]
            for key, t in r["p32_vs_station"].items():
                L.append(f"| {key} | {_d(t['era5']['all'])} | {_d(t['station']['all'])} | "
                         f"{_d(t['station']['st_label'])} |")
            L += ["", "| Against C3-hop | All days, vs ERA5 | All days, vs station | Clear change of order? |",
                  "|---|---|---|---|"]
            for v, t in r["vs_c3hop"].items():
                cc = [s for s, flag in r["clear_change"][v].items() if flag]
                L.append(f"| {v} | {_d(t['era5']['all'])} | {_d(t['station']['all'])} | "
                         f"{'yes: ' + ', '.join(cc) if cc else 'no'} |")
            L.append("")
    L += ["## Notes", "",
          "- GraphCast 2020 is not run: P3-2a and its download were dropped (2026-11-21).",
          "- WBGT is not part of the station check (no humidity in the station's daily maximum).",
          f"- Global-model values: `{gm.EXTRACT.relative_to(REPO_ROOT).as_posix()}`, SHA-256 {res['extract_sha256']}."]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "station_blend.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    from training import test_lock

    test_lock.require()  # every phase 3 script, before reading 2019+ data
    extract = pd.read_parquet(gm.EXTRACT)
    frames = p32_frames(extract)
    worst = reproduction_check(frames, json.loads(CORRECTOR_JSON.read_text(encoding="utf-8")))
    era5 = sc.era5_daily()
    res = {"reproduction": worst, "extract_sha256": hashlib.sha256(gm.EXTRACT.read_bytes()).hexdigest(),
           "series": {}, "stations": {}}
    for station, column in sc.ISD_SERIES.items():
        path = sc.ISD_DIR / f"isd_daily_{station}.csv"
        st = sc.station_frame(sc.load_isd(station, column))
        coef = sc.fit_mapping(era5["era5"], st["station"])
        res["series"][station] = {"file": path.relative_to(REPO_ROOT).as_posix(), "column": column,
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        res["stations"][station] = {}
        for model, fr in frames.items():
            r = one_model(fr, st, era5["thr_era5"], coef)
            if r is not None:
                res["stations"][station][model] = r
        print(f"{station}: done")
    write_report(res)
    (OUT_DIR / "station_blend.json").write_text(json.dumps(co._json_safe(res), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_DIR / 'station_blend.md'}")


if __name__ == "__main__":
    main()
