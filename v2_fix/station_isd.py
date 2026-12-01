"""
Proposed amendment A8 (`docs/PROPOSED_A8_isd_station_records.md`): the study's four station-reading analyses rerun
with the station Tmax records rebuilt from NOAA ISD (P3-7 on the branch `phase3-extras`) in place of the GHCN files.

The study's code runs unchanged. As in A7, only the station-file paths it reads and the folder it writes to are
redirected. Here they point to the rebuilt records, written in the two formats the study reads.

Run from repo root:
    python -m v2_fix.station_safe_years --check   (first: the shared patching still reproduces results_v2)
    python -m v2_fix.station_isd                  -> results_v2_fix/station_isd/ (4 JSON files) and comparison.md
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from v2_fix.station_safe_years import ORIGINAL, OUT_ROOT, OUTPUTS, REPO_ROOT, ci, decision, get, num, run_study

ISD_DIR = REPO_ROOT / "v2_fix" / "data" / "isd"
# P3-7's daily files (phase3-extras, followup/data/isd_daily_<station>.csv, last changed in ea17959): SHA-256 of
# their text with LF line ends, so a checkout with CRLF line ends passes too
ISD_FILES = {"safdarjung": "547e70bf94cadb974b90c61fb4d2343a26e0a78e6e785cd60612df9806d7fcb1",
             "ahmedabad": "90938093d843e085e8c9eb87ff2a38fb8c517629809ce0b63a93141d7089712d",
             "chennai": "da5c4c0fab518e05c2f6d85482efcbc2fe9e21ef5dac4abb08de77c1b71aa3f0"}
CITY_IDS = {"ahmedabad": "IN005010600", "chennai": "IN020040900"}
A7_DIR = OUT_ROOT / "station_to_2010"
OUT_DIR = OUT_ROOT / "station_isd"


def sha256_lf(path: Path) -> str:
    """SHA-256 of a text file with its line ends read as LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_isd(name: str, folder: Path = ISD_DIR, expected: dict[str, str] | None = ISD_FILES) -> pd.Series:
    """A rebuilt record's daily Tmax (°C, its `tmax` column) by date. Days without a value are left out. The file
    must be P3-7's (SHA-256 checked) unless expected is None."""
    path = folder / f"isd_daily_{name}.csv"
    if expected is not None and sha256_lf(path) != expected[name]:
        raise ValueError(f"{path.name} is not P3-7's file (SHA-256 differs)")
    d = pd.read_csv(path, usecols=["date", "tmax"], parse_dates=["date"]).dropna(subset=["tmax"])
    s = d.set_index("date")["tmax"].astype("float64").sort_index()
    if s.index.has_duplicates:
        raise ValueError(f"{path.name} has duplicate dates")
    return s


def write_tidy(tmax: pd.Series, dst: Path) -> None:
    """The study's Safdarjung format. Only Tmax is filled, since the study reads only Tmax; no value is flagged."""
    out = pd.DataFrame({"date": tmax.index.strftime("%Y-%m-%d"), "tmax_c": tmax.to_numpy(), "tmin_c": "",
                        "prcp_mm": "", "tmax_qflag": "", "tmax_sflag": ""})
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False, lineterminator="\n")


def write_ghcn_access(tmax: pd.Series, station_id: str, dst: Path) -> None:
    """The GHCN-Daily access format the study reads for Ahmedabad and Chennai: TMAX in tenths of °C, no flags."""
    out = pd.DataFrame({"STATION": station_id, "DATE": tmax.index.strftime("%Y-%m-%d"),
                        "TMAX": np.rint(tmax.to_numpy() * 10).astype(int).astype(str), "TMAX_ATTRIBUTES": ",,"})
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False, quoting=csv.QUOTE_ALL, lineterminator="\n")


def run(out_dir: Path = OUT_DIR, folder: Path = ISD_DIR) -> dict[str, dict]:
    """The study's four analyses on the rebuilt records, into out_dir. Returns what each record holds."""
    series = {name: load_isd(name, folder) for name in ("safdarjung", *CITY_IDS)}
    work = Path(tempfile.mkdtemp(prefix="v2fix_isd_"))
    try:
        saf, ghcn = work / "safdarjung_daily_tidy.csv", work / "ghcn"
        write_tidy(series["safdarjung"], saf)
        for city, sid in CITY_IDS.items():
            write_ghcn_access(series[city], sid, ghcn / f"{sid}.csv")
        run_study(saf, ghcn, out_dir)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {name: {"days": int(len(s)), "first": str(s.index.min().date()), "last": str(s.index.max().date()),
                   "sha256": ISD_FILES[name]} for name, s in series.items()}


# ------------------------------------------------------------------ comparison report


def h_a_holm(h_a: dict, family: dict) -> dict:
    """H-A's decision as the study makes it (A2.2, A2.5): the two-sided jackknife p of the primary difference
    (moderate work, acclimatised), Holm-corrected with the registered p-values of H-C and E5, which read no station
    data. Supported if rejected and the difference is positive. No test below 5 clusters."""
    from scipy import stats as sp_stats

    from v2.calibration_v2 import holm

    d = h_a["moderate/acclimatised"]["primary_diff"]
    se = d.get("se")
    if se is None or se != se or not se > 0 or d["n_clusters"] < 5:
        return {"p": None, "p_holm": None, "supported": None, "n_clusters": d["n_clusters"]}
    p = float(2 * sp_stats.t.sf(abs(d["estimate"] / se), d["n_clusters"] - 1))
    h = holm({"H-A": p, "H-C": family["H-C"]["p"], "E5": family["E5"]["p"]})["H-A"]
    return {"p": p, "p_holm": h["p_holm"], "supported": bool(h["reject"] and d["estimate"] > 0),
            "n_clusters": d["n_clusters"]}


def _three(versions: list[dict | None], f) -> str:
    """f applied to the registered, A7 and A8 versions, joined; '-' for a version that is missing."""
    return " / ".join("-" if v is None else f(v) for v in versions)


def comparison(orig: dict[str, dict], a7: dict[str, dict] | None, a8: dict[str, dict], info: dict[str, dict],
               decisions: list[dict | None] | None = None) -> str:
    vs = [orig, a7, a8]
    ends = [f"{c} on {info[c]['last']}" for c in CITY_IDS if c in info]
    pick = lambda name: [None if v is None else v[name] for v in vs]  # noqa: E731
    L = ["# Station records rebuilt from NOAA ISD: the registered numbers, A7 and A8", "",
         "Proposed amendment A8 (`docs/PROPOSED_A8_isd_station_records.md`). The study's code ran unchanged, reading "
         "the station records rebuilt from NOAA ISD (P3-7, branch `phase3-extras`) in place of the GHCN files. Each "
         "cell reads registered / A7 / A8: registered = `results_v2/`; A7 = the GHCN files cut at 2010 "
         "(`results_v2_fix/station_to_2010/`); A8 = this folder. Full detail is in the JSON files here.", "",
         "Records used: " + "; ".join(f"{k} {v['days']} days, {v['first']} to {v['last']}" for k, v in info.items())
         + ".", "",
         "How to read it:",
         "- \"No CI\" means fewer than 5 year clusters remain, so no decision is possible. It is not a rejection.",
         "- H-A and A1 test on the alert days of 2007-2018. A7 keeps only 2007-2010. A8 keeps 2007-2018, with "
         "Safdarjung's values correctly dated.",
         ("- The rebuilt city records end " + " and ".join(ends) + ", when their 12-hour readings give way to "
          "24-hour ones." if ends else "- The rebuilt city records are not used here."), ""]
    w1 = "share_outside W1 12-4 pm (HAP p.155)"
    h = pick("h_a_delhi.json")
    L += ["## H-A, Delhi window test (`h_a_delhi.json`)", "",
          "| Work / status | Alert days | Best window minus W1 | Supported | Unsafe hours outside 12-4 pm |",
          "|---|---|---|---|---|"]
    for key in (k for k in orig["h_a_delhi.json"] if "/" in k):
        rows = [None if v is None else v.get(key, {}) for v in h]
        L.append(f"| {key} | {_three(rows, lambda r: str(r.get('alert_days')))} | "
                 f"{_three(rows, lambda r: ci(r.get('primary_diff')))} | {_three(rows, decision)} | "
                 f"{_three(rows, lambda r: num(get(r, w1, 'estimate'), '{:.2f}'))} |")
    if decisions:
        p = lambda r: "no test" if r["p"] is None else f"p {r['p']:.3f}, Holm {r['p_holm']:.3f}, supported {r['supported']}"  # noqa: E731
        L += ["", "The Supported column is each row's 95% CI rule, before the Holm correction. H-A as the study decides "
              "it (A2.2 and A2.5: the two-sided jackknife p of the primary row, moderate work acclimatised, "
              "Holm-corrected with H-C's and E5's registered p-values): " + _three(decisions, p) + "."]
    sens = [None if v is None else v.get("sensitivity_alert_population", {}) for v in h]
    if sens[0]:
        L += ["", "Alert-population sensitivities:", "", "| Population | Alert days | Best window minus W1 |",
              "|---|---|---|"]
        for key in sens[0]:
            rows = [None if s is None else s.get(key, {}) for s in sens]
            L.append(f"| {key} | {_three(rows, lambda r: str(get(r, 'alert_days')))} | "
                     f"{_three(rows, lambda r: ci(get(r, 'primary_diff')))} |")
    g = pick("graded_delhi.json")
    share = "share_rest_outside W1 12-4 pm (HAP p.155)"
    L += ["", "## A1, graded analysis (`graded_delhi.json`, h_a1)", "",
          "| Work / level / WBGT | Alert days | Best window minus W1 | Rest needed outside 12-4 pm |", "|---|---|---|---|"]
    for i, o in enumerate(get(orig["graded_delhi.json"], "h_a1", default=[])):
        rows = [None if v is None else get(v, "h_a1", i, default={}) for v in g]
        L.append(f"| {o.get('work')} / {o.get('level')} / {o.get('wbgt')} | "
                 f"{_three(rows, lambda r: str(r.get('alert_days')))} | "
                 f"{_three(rows, lambda r: ci(r.get('diff_best_minus_W1')))} | "
                 f"{_three(rows, lambda r: num(get(r, share, 'estimate'), '{:.2f}'))} |")
    s = pick("station_checks.json")
    L += ["", "## A5, station checks (`station_checks.json`)", "",
          "| City | Days | ERA5 minus station, in season (°C) |", "|---|---|---|"]
    for city in ("delhi", "ahmedabad", "chennai"):
        rows = [None if v is None else get(v, city, "bias", default={}) for v in s]
        L.append(f"| {city} | {_three(rows, lambda r: str(r.get('days')))} | "
                 f"{_three(rows, lambda r: num(r.get('mean_diff_era5_minus_station'), '{:+.2f}'))} |")
    L += ["", "| City | Trigger | Station years | Seasons paid, station trigger | Same years, ERA5 trigger |",
          "|---|---|---|---|---|"]
    for city in ("delhi", "ahmedabad"):
        for i, o in enumerate(get(orig["station_checks.json"], city, "insurance_station", default=[])):
            rows = [None if v is None else get(v, city, "insurance_station", i, default={}) for v in s]
            L.append(f"| {city} | {o.get('trigger')} | {_three(rows, lambda r: str(r.get('station_years')))} | "
                     f"{_three(rows, lambda r: num(get(r, 'station_trigger_9cell_rest', 'share_seasons_paid'), '{:.2f}'))} | "
                     f"{_three(rows, lambda r: num(get(r, 'era5_per_cell_same_years', 'share_seasons_paid'), '{:.2f}'))} |")
    L += ["", "Chennai's station H-A (Minambakkam alert days):", "",
          "| Rule | Alert days, 2007-2018 | Best window minus W1 | Supported |", "|---|---|---|---|"]
    for key in get(orig["station_checks.json"], "chennai", "h_a_station", default={}):
        rows = [None if v is None else get(v, "chennai", "h_a_station", key, default={}) for v in s]
        L.append(f"| {key} | {_three(rows, lambda r: str(r.get('alert_days_2007_2018')))} | "
                 f"{_three(rows, lambda r: ci(r.get('primary_diff')))} | {_three(rows, decision)} |")
    a = pick("alert_gap.json")
    L += ["", "## Section 18, alert gap (`alert_gap.json`)", "",
          "| City | Alert days | Any-unsafe-hour days alerted | Rest-heavy days alerted |", "|---|---|---|---|"]
    for city in ("delhi", "ahmedabad", "chennai"):
        rows = [None if v is None else get(v, city, default={}) for v in a]
        L.append(f"| {city} | {_three(rows, lambda r: str(r.get('alert_days')))} | "
                 f"{_three(rows, lambda r: num(get(r, 'any_unsafe_hour', 'share_with_alert')))} | "
                 f"{_three(rows, lambda r: num(get(r, 'rest_hours_ge_R', 'share_with_alert')))} |")
    L += ["", "Ahmedabad's alert gap uses the ERA5 rule (no station series), so it does not change.", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Proposed A8: the station records rebuilt from NOAA ISD.").parse_args(argv)
    info = run(OUT_DIR)
    load = lambda root: {n: json.loads((root / n).read_text(encoding="utf-8")) for n in OUTPUTS}  # noqa: E731
    a7 = load(A7_DIR) if all((A7_DIR / n).exists() for n in OUTPUTS) else None
    orig, a8 = load(ORIGINAL), load(OUT_DIR)
    family = json.loads((ORIGINAL / "h_c_e5.json").read_text(encoding="utf-8"))["holm"]
    decisions = [None if v is None else h_a_holm(v["h_a_delhi.json"], family) for v in (orig, a7, a8)]
    (OUT_DIR / "comparison.md").write_text(comparison(orig, a7, a8, info, decisions) + "\n", encoding="utf-8")
    (OUT_DIR / "records.json").write_text(json.dumps({"records": info, "h_a_decision": dict(zip(
        ("registered", "a7", "a8"), decisions))}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_DIR.relative_to(REPO_ROOT).as_posix()}/ (4 JSON files, records.json and comparison.md)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
