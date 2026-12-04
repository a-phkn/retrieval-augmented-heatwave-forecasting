"""Table 1 of the paper is built from the committed test results; these rows are the ones the text quotes."""
from __future__ import annotations

import re

from paper import make_tables as mt


def test_table1_rows_match_the_test_results():
    t = mt.table1()
    assert "| C3-hop (ours) | 2.258 | 3.023 | 2.234 | 2.307 |" in t
    assert "| Climatology | 2.568 | 4.749 | 2.868 | 4.447 |" in t
    assert "| H4 | LSTM + Rg vs the Delhi-only LSTM | all days | −0.042 [−0.080, −0.004] | 0.033 | 0.066 | no |" in t
    assert len(re.findall(r"^\| H\d \|", t, flags=re.M)) == 4  # H1-H4, not the "Hypothesis" header
