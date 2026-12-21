"""Step 73: recompute the composite-trend summary numbers from the output tables for verification.

Author: Somnath Luitel
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import INP, OUT  # noqa: E402

yrs = np.arange(1981, 2018)
sp = pd.read_csv(INP / "station_province.csv", dtype={"station_id": str})
sp["region"] = np.where(sp.province.isin(["Sudur Pashchim", "Karnali", "Lumbini"]), "West",
                        np.where(sp.province == "Gandaki", "Central", "East"))
dec = pd.read_csv(OUT / "dhm_declared_dates.csv")
print("1. DECLARED SERIES")
for lab, sub in (("1981-2017", dec[(dec.year >= 1981) & (dec.year <= 2017)]), ("1968-2024", dec)):
    for col in ("onset_doy", "withdrawal_doy", "length_d"):
        z = sub.dropna(subset=[col])
        print(f"  {lab} {col}: slope {stats.theilslopes(z[col], z.year)[0] * 10:+.2f}/decade, Kendall p {stats.kendalltau(z.year, z[col])[1]:.1e}, n {len(z)}")

wk = pd.read_csv(OUT / "wiks_station_dates_qc.csv", dtype={"station_id": str}).merge(sp[["station_id", "region", "lon"]], on="station_id")
cb = pd.read_csv(OUT / "cb_station_dates.csv", dtype={"station_id": str}).merge(sp[["station_id", "region", "lon"]], on="station_id")
SETS = {"All": lambda d: d, "East provinces": lambda d: d[d.region == "East"], "East of 86E": lambda d: d[d.lon >= 86.0]}
d = dec.set_index("year")
print("\n2/3. GAUGE COMPOSITES: slope (95% CI), n stations, correlation with declared (Pearson, Spearman)")
for name, df, pre in (("WiKS", wk, ""), ("two-knot", cb, "cb_")):
    for sname, fn in SETS.items():
        for ev, dc in (("onset", "onset_doy"), ("withdrawal", "withdrawal_doy")):
            P = fn(df).pivot(index="station_id", columns="year", values=pre + ev).reindex(columns=yrs)
            P = P[P.notna().sum(axis=1) >= 30]
            c = P.median(axis=0).dropna()
            sl, ic, lo, hi = stats.theilslopes(c.to_numpy(float), c.index.to_numpy(float))
            dd = d[dc].reindex(c.index)
            print(f"  {name:9s} {sname:15s} {ev:10s} n={len(P):3d} slope {sl * 10:+.2f} ({lo * 10:+.2f} to {hi * 10:+.2f})  "
                  f"r={np.corrcoef(c, dd)[0, 1]:+.2f}  rho={stats.spearmanr(c, dd)[0]:+.2f}")

print("\n4. LATE-SEASON MEASURES (robust_late_season_trends.csv)")
R = pd.read_csv(OUT / "robust_late_season_trends.csv")
print(R[R.variable.isin(["late_share", "d95"]) & R.region.isin(["All", "East"])].round(2).to_string(index=False))

print("\n5. OLR")
olr = pd.read_csv(OUT / "olr_dates.csv")
for s in ("east_4cells", "all_15cells"):
    for col in [c for c in olr.columns if c.startswith("wd_")]:
        z = olr[olr.series == s].dropna(subset=[col])
        z = z[(z.year >= 1981) & (z.year <= 2017)]
        sl, ic, lo, hi = stats.theilslopes(z[col], z.year)
        print(f"  {s} {col}: {sl * 10:+.2f} ({lo * 10:+.2f} to {hi * 10:+.2f})  excludes +6.2: {not (lo * 10 <= 6.2 <= hi * 10)}  n={len(z)}")
