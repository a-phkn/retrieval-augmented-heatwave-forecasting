"""
Proposed A9 (`docs/PROPOSED_A9_ecmwf_trigger.md`): E5's trigger on ECMWF's WBGT forecasts, 2024-2026, beside
C3-hop's and persistence's, all with the study's conformal risk control fitted leave-one-season-out. Post-test and
descriptive: no CI, no test.

The study's functions are imported unchanged. The event is E5's (rest-hours >= R on the target day, in season); the
scores are each forecast of the target day's daily maximum WBGT, or persistence's issue-day rest-hours.

Run from repo root, after python -m v2_fix.build_test_hourly:  python -m v2_fix.ecmwf_trigger
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v2_fix.station_safe_years import OUT_ROOT, REPO_ROOT

EXTRACT = REPO_ROOT / "v2_fix" / "data" / "open_meteo_runs_daily.parquet"
EXTRACT_SHA256 = "58ceaaaca724b4dbffbd79ea21717d9aa322efddc4ec5cec8b9d6e64660c4ccd"  # P3-1's, phase3-extras
MODELS = ("IFS", "IFS HRES 9 km, 12 UTC run", "AIFS Single")  # IFS first: the primary
YEARS = (2024, 2026)
LEADS = (1, 2, 3, 4, 5)
OUT_DIR = OUT_ROOT / "ecmwf_trigger"
REGISTERED = "E5 as registered (C3-hop, 2017-2018 calibration)"


def ecmwf_scores(path: Path = EXTRACT, sha256: str | None = EXTRACT_SHA256) -> dict[str, dict[int, pd.Series]]:
    """Each ECMWF model's forecast of the target day's daily maximum WBGT (9-cell mean), by lead and target date."""
    if sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"{path.name} is not P3-1's extract (SHA-256 differs)")
    d = pd.read_parquet(path)
    d = d[d["target"] == "wbgt"]
    out = {}
    for model in MODELS:
        g = d[d["model"] == model]
        out[model] = {int(L): s.set_index(pd.DatetimeIndex(s["date"]).normalize())["value"].astype("float64")
                      .sort_index() for L, s in g.groupby("lead")}
    return out


def ensemble_scores(pred: pd.DataFrame) -> dict[int, pd.Series]:
    """C3-hop's forecast by lead and target date: the mean over its seeds."""
    m = pred.groupby(["lead", "target_date"])["pred"].mean()
    return {int(L): s.droplevel("lead").sort_index() for L, s in m.groupby(level="lead")}


def persistence_scores(rest: pd.Series, leads=LEADS) -> dict[int, pd.Series]:
    """Persistence: the issue day's observed rest-hours, as v2.run_test_v2.persistence_fire."""
    return {L: rest.shift(L, freq="D").reindex(rest.index).dropna() for L in leads}


def common_days(series: list[pd.Series], event: pd.Series, years: tuple[int, int] = YEARS) -> pd.DatetimeIndex:
    """In-season days of `years` that every score and the event have."""
    from v2.calibration_v2 import in_season

    idx = event.dropna().index
    for s in series:
        idx = idx.intersection(s.dropna().index)
    idx = idx[(idx.year >= years[0]) & (idx.year <= years[1])]
    return idx[in_season(idx)]


def loso(score: pd.Series, event: pd.Series, alpha: float) -> tuple[pd.Series, dict[int, float]]:
    """Fire (1.0 or 0.0) on each day, each season's threshold fitted by conformal risk control on the other seasons'
    days. Returns the fires and each season's threshold."""
    from v2.risk_control import crc_threshold

    years = score.index.year
    fire, lams = pd.Series(np.nan, index=score.index), {}
    for y in sorted(set(years)):
        cal = years != y
        lam = crc_threshold(score[cal].to_numpy(), event[cal].to_numpy(bool), alpha)
        lams[int(y)] = float(lam)
        fire[years == y] = (score[years == y].to_numpy() >= lam).astype(float)
    return fire, lams


def rates(fire: pd.Series, event: pd.Series) -> dict:
    """Miss rate, false-alarm rate (POFD) and Peirce score of fires (fractions allowed: the registered trigger
    averages its seeds), and the triggers per season."""
    ev = event.to_numpy(bool)
    f = fire.reindex(event.index).to_numpy(dtype=np.float64)
    n_ev, n_no = int(ev.sum()), int((~ev).sum())
    miss = float((1 - f[ev]).sum() / n_ev) if n_ev else float("nan")
    pofd = float(f[~ev].sum() / n_no) if n_no else float("nan")
    per = pd.Series(f, index=event.index).groupby(event.index.year).sum()
    return {"miss_rate": miss, "false_alarm_rate": pofd, "peirce": (1 - miss) - pofd,
            "triggers_per_season": {int(y): float(v) for y, v in per.items()}}


def run(scores_ec: dict[str, dict[int, pd.Series]], c3: dict[int, pd.Series], pers: dict[int, pd.Series],
        registered: dict[int, pd.Series], event: pd.Series, alpha: float) -> dict:
    """Every ECMWF model and lead: the four triggers on the same days."""
    out = {}
    for model, by_lead in scores_ec.items():
        out[model] = {}
        for L in LEADS:
            if L not in by_lead:
                continue
            days = common_days([by_lead[L], c3[L], pers[L], registered[L]], event)
            if len(days) == 0:
                continue
            e = event.reindex(days).astype(bool)
            row = {"days": int(len(days)), "events": int(e.sum()), "first": str(days.min().date()),
                   "last": str(days.max().date()), "seasons": sorted({int(y) for y in days.year}),
                   "triggers": {}, "thresholds": {}}
            for name, s in (("ECMWF", by_lead[L]), ("C3-hop", c3[L]), ("persistence", pers[L])):
                fire, lams = loso(s.reindex(days), e, alpha)
                row["triggers"][name], row["thresholds"][name] = rates(fire, e), lams
            row["triggers"][REGISTERED] = rates(registered[L].reindex(days), e)
            out[model][L] = row
    return out


# ------------------------------------------------------------------ report


def _n(x, fmt: str = "{:.2f}") -> str:
    return "-" if x is None or x != x else fmt.format(x)


def report(res: dict) -> str:
    names = ("ECMWF", "C3-hop", "persistence", REGISTERED)
    L = ["# E5's trigger on ECMWF's forecasts, 2024-2026 (proposed A9, descriptive)", "",
         "Proposed amendment A9 (`docs/PROPOSED_A9_ecmwf_trigger.md`). Post-test and descriptive: no CI and no test. "
         f"Event: the target day's rest-hours >= {res['R']} (moderate work, TLV, sun WBGT, 9-cell mean), in season. "
         f"Each trigger fires when its score reaches a threshold set by the study's conformal risk control "
         f"(alpha = {res['alpha']}), fitted leave-one-season-out: each season's threshold comes from the other seasons. "
         "The registered E5 trigger keeps its own threshold, fitted per seed on 2017-2018, with its seeds' fires "
         "averaged.", "",
         "Each cell reads miss rate / false-alarm rate / Peirce score. The miss rate is the share of event days with no "
         "trigger, the false-alarm rate the share of the other in-season days with one, and Peirce = 1 - miss rate - "
         "false-alarm rate (0 = no skill, 1 = perfect).", ""]
    for model, by_lead in res["models"].items():
        if not by_lead:
            continue
        first = next(iter(by_lead.values()))
        L += [f"## {model}", "", f"Days: {first['first']} to {first['last']} (seasons {', '.join(map(str, first['seasons']))}).",
              "", "| Lead | Days (events) | " + " | ".join(names) + " |", "|---" * (2 + len(names)) + "|"]
        for lead, r in by_lead.items():
            cells = []
            for n in names:
                t = r["triggers"][n]
                cells.append(f"{_n(t['miss_rate'])} / {_n(t['false_alarm_rate'])} / {_n(t['peirce'], '{:+.2f}')}")
            L.append(f"| {lead} | {r['days']} ({r['events']}) | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Notes", "",
          "- The ECMWF scores are P3-1's daily extract (`v2_fix/data/open_meteo_runs_daily.parquet`): Liljegren WBGT "
          "from each model's forecast fields, the daily maximum per cell, then the 9-cell mean.",
          "- C3-hop's score is its test-fold forecast, the mean over its 10 seeds. Persistence's score is the issue "
          "day's observed rest-hours.",
          "- With two or three seasons, a single season's weather moves these rates a lot; they are descriptive only.",
          f"- The 2019+ hourly file was built with the study's own builder (`python -m v2_fix.build_test_hourly`), its "
          "1980-2018 rows checked against the received development file.", ""]
    return "\n".join(L)


def main() -> int:
    from v2 import test_lock_v2
    from v2.build_delhi_hourly import OUT as WBGT_DIR
    from v2.calibration_v2 import ALPHA
    from v2.run_calibration_v2 import R
    from v2.run_test_v2 import PRED, model_fire, rest_hours

    test_lock_v2.require()
    test_file = WBGT_DIR / "delhi_hourly_test.parquet"
    if not test_file.exists():
        raise FileNotFoundError(f"{test_file} is missing: run python -m v2_fix.build_test_hourly first")
    rest = pd.concat([rest_hours(WBGT_DIR / "delhi_hourly_dev_shade.parquet").loc["2016-12-01":],
                      rest_hours(test_file)]).sort_index()
    rest = rest[~rest.index.duplicated()]
    event = rest >= R
    inner, val = pd.read_parquet(PRED / "test_stop.parquet"), pd.read_parquet(PRED / "test.parquet")
    registered = {L: model_fire(inner, val, event, L) for L in LEADS}
    res = {"alpha": ALPHA, "R": R, "years": list(YEARS),
           "models": run(ecmwf_scores(), ensemble_scores(val), persistence_scores(rest), registered, event, ALPHA)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "ecmwf_trigger.json").write_text(json.dumps(res, indent=2, default=float) + "\n", encoding="utf-8")
    (OUT_DIR / "report.md").write_text(report(res) + "\n", encoding="utf-8")
    print(f"wrote {OUT_DIR.relative_to(REPO_ROOT).as_posix()}/ (ecmwf_trigger.json and report.md)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
