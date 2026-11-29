"""v2_fix/station_isd.py (proposed A8): the rebuilt records reach the study's own readers unchanged."""
import json

import pandas as pd
import pytest

from v2 import run_station_checks, window_test
from v2_fix import station_isd as fx
from v2_fix import station_safe_years as a7

DAYS = pd.to_datetime(["2010-05-01", "2010-05-02", "2013-06-01", "2020-06-02"])  # the last is after 2018
TMAX = pd.Series([41.1, 39.95, 44.0, 16.0], index=DAYS)


def test_the_tidy_file_reads_back_through_the_study_readers(tmp_path, monkeypatch):
    path = tmp_path / "safdarjung_daily_tidy.csv"
    fx.write_tidy(TMAX, path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == "date,tmax_c,tmin_c,prcp_mm,tmax_qflag,tmax_sflag"
    pd.testing.assert_series_equal(window_test._station_tmax(pd.read_csv(path)), TMAX, check_names=False,
                                   check_index_type=False, check_freq=False)
    monkeypatch.setattr(run_station_checks, "SAFDARJUNG", path)
    back = run_station_checks.safdarjung_tmax()  # stops at the development years, like the study
    assert list(back.index) == list(DAYS[:3]) and list(back) == [41.1, 39.95, 44.0]


def test_the_ghcn_access_file_reads_back_in_tenths(tmp_path, monkeypatch):
    fx.write_ghcn_access(TMAX.round(1), "IN005010600", tmp_path / "IN005010600.csv")
    first = (tmp_path / "IN005010600.csv").read_text(encoding="utf-8").splitlines()[:2]
    assert first == ['"STATION","DATE","TMAX","TMAX_ATTRIBUTES"', '"IN005010600","2010-05-01","411",",,"']
    monkeypatch.setattr(run_station_checks, "GHCN", tmp_path)
    back = run_station_checks.ghcn_tmax("IN005010600")
    assert list(back.index) == list(DAYS[:3]) and list(back) == [41.1, 40.0, 44.0]  # 39.95 rounds to 40.0 first


def test_only_p3_7s_files_are_read_and_line_ends_do_not_matter(tmp_path):
    text = "date,tmax_reported,tmax,tmax_source\n2010-05-01,41.1,41.1,12utc\n2010-05-02,,,\n"
    (tmp_path / "isd_daily_x.csv").write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    sha = fx.hashlib.sha256(text.encode("utf-8")).hexdigest()
    s = fx.load_isd("x", tmp_path, {"x": sha})
    assert list(s.index) == list(pd.to_datetime(["2010-05-01"])) and list(s) == [41.1]
    with pytest.raises(ValueError, match="SHA-256"):
        fx.load_isd("x", tmp_path, {"x": "0" * 64})


def test_the_committed_records_are_p3_7s():
    for name, sha in fx.ISD_FILES.items():
        assert fx.sha256_lf(fx.ISD_DIR / f"isd_daily_{name}.csv") == sha, name


def test_the_h_a_decision_reproduces_the_registered_holm_values():
    family = json.loads((a7.ORIGINAL / "h_c_e5.json").read_text(encoding="utf-8"))["holm"]
    d = fx.h_a_holm(json.loads((a7.ORIGINAL / "h_a_delhi.json").read_text(encoding="utf-8")), family)
    assert d["p"] == pytest.approx(family["H-A"]["p"], rel=1e-9)
    assert d["p_holm"] == pytest.approx(family["H-A"]["p_holm"], rel=1e-9) and d["supported"] is False
    few = {"moderate/acclimatised": {"primary_diff": {"estimate": 0.01, "se": float("nan"), "n_clusters": 4}}}
    assert fx.h_a_holm(few, family)["supported"] is None


def test_the_comparison_sets_the_three_versions_side_by_side():
    load = lambda root: {n: json.loads((root / n).read_text(encoding="utf-8")) for n in a7.OUTPUTS}  # noqa: E731
    reg = load(a7.ORIGINAL)
    info = {"safdarjung": {"days": 10, "first": "1980-01-02", "last": "2025-08-22"},
            "chennai": {"days": 5, "first": "1982-01-01", "last": "2013-04-30"}}
    family = json.loads((a7.ORIGINAL / "h_c_e5.json").read_text(encoding="utf-8"))["holm"]
    dec = fx.h_a_holm(reg["h_a_delhi.json"], family)
    text = fx.comparison(reg, None, reg, info, [dec, None, dec])
    assert "p 0.082, Holm 0.164, supported False / - / p 0.082, Holm 0.164, supported False" in text
    assert "The rebuilt city records end chennai on 2013-04-30" in text
    for part in ("## H-A, Delhi window test", "## A1, graded analysis", "## A5, station checks",
                 "Chennai's station H-A", "## Section 18, alert gap", "safdarjung 10 days, 1980-01-02 to 2025-08-22"):
        assert part in text, part
    key = next(k for k in reg["h_a_delhi.json"] if "/" in k)
    row = next(line for line in text.splitlines() if line.startswith(f"| {key} |"))
    assert row.count(" / - / ") >= 2  # A7 missing: shown as '-'
