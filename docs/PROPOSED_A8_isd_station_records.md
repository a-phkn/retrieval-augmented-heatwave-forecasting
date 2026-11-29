# Proposed amendment A8 to `docs/PROTOCOL_V2.md`: station records rebuilt from NOAA ISD

Proposed on 29 Nov 2026 by Sudarshan, on the branch `v2-station-fix` (made from `experiments-v2` at 5534094), for the
study's author to accept or reject. It was written before any A8 number was computed. It changes no file of the
study: the rerun uses the study's own code unchanged. It is an alternative to A7 (`docs/PROPOSED_A7_station_years.md`).

## Why

- A7 drops the station values after 2010, because the GHCN files are misdated or nearly empty from 2011. That leaves
  H-A only the 2007-2010 alert days: 4 year clusters, too few for a CI.
- P3-7 on the branch `phase3-extras` (`context/decisions_phase3.md`, 25-27 Nov) rebuilt the three stations' daily
  maxima from NOAA's Integrated Surface Database (ISD) reports, with correct dates:
  - **Safdarjung**: the 12 UTC (17:30 IST) maximum-thermometer reading, which matches the GHCN file on 1980-2008. From
    2016, on days without it, it uses the 24-hour maximum of the next morning's 03 UTC report, which matched the
    12 UTC reading on the days both exist (mean absolute difference 0.02 °C, 940 days). It has a value on 95-98% of
    days in every block of 1980-2025. In a dating check the same day fits best in every block.
  - **Ahmedabad** (IN005010600) and **Chennai, Minambakkam** (IN020040900): the 12-hour maximum-thermometer readings,
    which match the GHCN files on 1980-2008 (99.9% and 100% of days within 0.5 °C). They are correct through 2015, but
    have only 840 of the 1,826 days of 2011-2015 and none from 2016. Their later readings are 24-hour ones, which
    did not pass the rebuild's check.

## Change

Every analysis that reads station Tmax reads the rebuilt record instead of the GHCN file:
- Safdarjung, in the study's tidy format (`date, tmax_c, tmin_c, prcp_mm, tmax_qflag, tmax_sflag`): `tmax_c` is the
  rebuilt Tmax. The other columns are empty, since the study reads only Tmax.
- Ahmedabad and Chennai, in the GHCN access format the study reads: `DATE`, `TMAX` in tenths of °C, and
  `TMAX_ATTRIBUTES` with no flag.
- A day without a rebuilt value is a day with no station value, which the code already handles as missing.

The data are P3-7's daily files (`followup/data/isd_daily_<station>.csv` on `phase3-extras`, last changed in
ea17959), copied into `v2_fix/data/isd/`. The driver checks their SHA-256, over the text with LF line ends:
- safdarjung 547e70bf94cadb974b90c61fb4d2343a26e0a78e6e785cd60612df9806d7fcb1;
- ahmedabad 90938093d843e085e8c9eb87ff2a38fb8c517629809ce0b63a93141d7089712d;
- chennai da5c4c0fab518e05c2f6d85482efcbc2fe9e21ef5dac4abb08de77c1b71aa3f0.

The outputs affected are A7's four: `h_a_delhi.json` (H-A and its S1 and S3 alert populations), `graded_delhi.json`
(A1), `station_checks.json` (A5, with Chennai's station H-A) and `alert_gap.json` (Section 18). Nothing computed
from ERA5 alone changes.

## How it is run

`python -m v2_fix.station_isd`
- The study's four runners run unchanged, with their station-file paths pointed at the converted records.
- Their outputs go to `results_v2_fix/station_isd/`, with `comparison.md` setting the registered numbers, A7 and A8
  side by side.
- Tests check that the study's own readers return the rebuilt values exactly.
- `python -m v2_fix.station_safe_years --check` is run first. It confirms that the shared patching code still
  reproduces `results_v2`.

## Reporting

- The registered results stay as they are. A8's numbers are reported beside them and A7's, as a correction for
  station data quality found after the results, not as a new test.
- If an H-A decision changes, all versions are reported, and the text says which one rests on correctly dated
  station data.
- **Expected (written now):**
  - H-A gets back the alert days of 2007-2018, so its CI can be computed again;
  - Delhi's in-season ERA5-minus-station gap moves to about -0.4 °C. This is informed by P3-7, which found -0.38 °C
    for ERA5 against the rebuilt record in the heat seasons of 1980-2018;
  - Ahmedabad's and Chennai's gaps stay close to A7's, since their files were already right to 2010;
  - the H-A window result keeps its direction.

## Note added 29 Nov, after the run (`results_v2_fix/station_isd/comparison.md`)

- **A correction to "Why".** The rebuilt Ahmedabad and Chennai records end on 2013-04-30, not in 2015. Their 12-hour
  readings stop that day, when 24-hour ones begin (at Safdarjung too). The counts above are right: their 840 days
  of 2011-2015 all fall before May 2013. Both records start on 1982-01-01.
- **The expectations.**
  - Held: H-A has all 12 clusters of 2007-2018 again, so its CI is computed. It keeps its direction in every row.
    Ahmedabad's and Chennai's gaps stay close to A7's (-1.25 against -1.26 °C, -1.47 against -1.48 °C).
  - Not held: Delhi's in-season gap is -0.56 °C, not about -0.4 °C. P3-7's -0.38 °C was for its own heat season
    (15 Mar - 31 Jul) of 1980-2018. The study's days differ, and they include 2011-2018, when the rebuilt record's gap
    is larger (about -0.85 °C a year in P3-7's step 3).
- **H-A's decision does not change.** For the primary row (moderate work, acclimatised), the difference is
  +0.0037 [+0.00006, +0.0074], so its 95% CI now just excludes 0 (registered: +0.0032 [-0.0005, +0.0068]). As the
  study decides it (A2.2 and A2.5), the two-sided p goes from 0.082 to 0.047. Holm-corrected with H-C's and E5's
  registered p-values, that is 0.164 and 0.094: not supported in either version.
