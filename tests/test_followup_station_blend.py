"""followup/station_blend.py (P3-3 (iii), second step) on synthetic data: the reproduction check."""
import numpy as np
import pandas as pd
import pytest

from followup import station_blend as sb


def _frame(errors) -> pd.DataFrame:
    return pd.DataFrame({"error": np.asarray(errors, dtype=float)})


def test_the_reproduction_check_passes_on_equal_rmse_and_stops_on_any_difference():
    frames = {"IFS": {name: _frame([1.0, -1.0, 2.0]) for name in sb.FORECASTS}}
    rmse = float(np.sqrt(np.mean([1.0, 1.0, 4.0])))
    committed = {sb.FAMILY: {"C3-hop, every test row": {},
                             "IFS": {"scores": {name: {"all": {"rmse": rmse}} for name in sb.FORECASTS}}}}
    assert sb.reproduction_check(frames, committed) <= sb.TOLERANCE
    committed[sb.FAMILY]["IFS"]["scores"]["(d)"]["all"]["rmse"] = rmse + 1e-6
    with pytest.raises(ValueError, match=r"IFS \(d\)"):
        sb.reproduction_check(frames, committed)
    committed[sb.FAMILY]["IFS"]["scores"]["(d)"]["all"]["rmse"] = rmse
    committed[sb.FAMILY]["GFS"] = committed[sb.FAMILY]["IFS"]
    with pytest.raises(ValueError, match="models differ"):
        sb.reproduction_check(frames, committed)
