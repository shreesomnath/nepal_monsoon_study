"""Step 95: ENSO and Indian Ocean Dipole state of each season and the withdrawal anomalies.

Indices: Oceanic Nino Index (NOAA CPC, inputs/oni.ascii.txt, ERSSTv5 Nino-3.4 anomaly, 3-month means) taken for
August-October (ASO); Dipole Mode Index (HadISST, NOAA PSL, inputs/dmi.had.long.data) averaged over
September-October. Withdrawal anomalies: the gauge WiKS station-anomaly composite of step 69 (all stations,
fixed set), the declared date, both relative to their 1981-2017 means.

Output: outputs/rev_enso_iod.csv (per year) and printed correlations for 1981-2023 and the 2018-2023 values.

Author: Somnath Luitel
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OUT, WORK  # noqa: E402

oni = pd.read_csv(WORK / "inputs" / "oni.ascii.txt", sep=r"\s+")
oni = oni[oni.SEAS == "ASO"].set_index("YR")["ANOM"].rename("oni_aso")
rows = []
for line in (WORK / "inputs" / "dmi.had.long.data").read_text().splitlines()[1:]:
    p = line.split()
    if len(p) == 13 and p[0].isdigit():
        rows.append([int(p[0])] + [float(v) for v in p[1:]])
dmi = pd.DataFrame(rows).set_index(0)
dmi = dmi.where(dmi > -99)
dmi_so = dmi[[9, 10]].mean(axis=1).rename("dmi_so")

rec = pd.read_csv(OUT / "recent_years_withdrawal_by_year.csv").set_index("year")
cols = {"Gauge WiKS | fixed (>=30 before, >=4 after) | withdrawal": "gauge_fixed",
        "Gauge WiKS | east of 86E (fixed) | withdrawal": "gauge_east86",
        "ERA5 WiKS | fixed (>=30 before, >=4 after) | withdrawal": "era5_fixed",
        "DHM declared |  | withdrawal": "declared"}
D = rec[list(cols)].rename(columns=cols).join(oni).join(dmi_so)
D.to_csv(OUT / "rev_enso_iod.csv")
rows = []
for c in cols.values():
    for idx in ("oni_aso", "dmi_so"):
        ok = D[[c, idx]].dropna()
        r, p = stats.pearsonr(ok[c], ok[idx])
        rows.append(dict(series=c, index=idx, n=len(ok), r=r, p=p))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(D.loc[2018:2023].round(2).to_string())
q = D.loc[1981:2017]
for idx in ("oni_aso", "dmi_so"):
    print(idx, "1981-2017 sd", round(q[idx].std(), 2), "| 2018-2023 mean", round(D.loc[2018:2023, idx].mean(), 2))
