"""
Proposed A9 (`docs/PROPOSED_A9_ecmwf_trigger.md`): the study's 2019+ hourly WBGT file, built here with the study's
own builder (`v2.build_delhi_hourly.build`, unchanged) after its test lock passes. The 1980-2018 rows it builds must
equal the received `delhi_hourly_dev.parquet` (to floating-point noise); otherwise nothing is written. The received
file is not overwritten: only `delhi_hourly_test.parquet` is written.

Run from repo root:  python -m v2_fix.build_test_hourly
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2 import test_lock_v2
from v2.build_delhi_hourly import LAST_DEV_YEAR, OUT, build

DEV = OUT / "delhi_hourly_dev.parquet"
TEST = OUT / "delhi_hourly_test.parquet"


def same_rows(built: pd.DataFrame, received: pd.DataFrame, rel: float = 1e-9) -> tuple[bool, float]:
    """Whether two hourly frames hold the same rows: the same columns, (time, cell) keys and non-numeric values, and
    numbers equal within rel (relative, absolute floor 1e-9; NaN equals NaN). Returns (match, largest difference)."""
    if set(built.columns) != set(received.columns) or len(built) != len(received):
        return False, float("inf")
    cols = list(received.columns)
    a = built[cols].sort_values(["time", "cell"]).reset_index(drop=True)
    b = received.sort_values(["time", "cell"]).reset_index(drop=True)
    worst = 0.0
    for c in cols:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(x):
            xv, yv = x.to_numpy(dtype=np.float64), y.to_numpy(dtype=np.float64)
            both = ~(np.isnan(xv) & np.isnan(yv))
            if (np.isnan(xv) != np.isnan(yv)).any():
                return False, float("inf")
            d = np.abs(xv[both] - yv[both])
            worst = max(worst, float(d.max()) if len(d) else 0.0)
            if not np.allclose(xv[both], yv[both], rtol=rel, atol=1e-9):
                return False, worst
        elif not x.equals(y):
            return False, float("inf")
    return True, worst


def main() -> int:
    test_lock_v2.require()
    if not DEV.exists():
        raise FileNotFoundError(f"{DEV} is missing: the received development file is needed for the check")
    h = build()
    dev, test = h[h["time"].dt.year <= LAST_DEV_YEAR], h[h["time"].dt.year > LAST_DEV_YEAR]
    ok, worst = same_rows(dev, pd.read_parquet(DEV))
    if not ok:
        raise RuntimeError(f"the rebuilt 1980-2018 rows differ from {DEV.name} (largest difference {worst:.3g}); "
                           "the 2019+ file is not written")
    test.to_parquet(TEST, index=False)
    print(f"1980-2018 rows equal {DEV.name} (largest difference {worst:.1e}); wrote {TEST.name} with {len(test)} rows, "
          f"{test['time'].min()} to {test['time'].max()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
