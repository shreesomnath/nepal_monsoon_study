"""Step 94: sensitivity checks on block length, elevation, multiple testing, and station selection.

(a) Block length: moving-block bootstrap intervals of the withdrawal slopes (composites and the
    declared-minus-composite difference) for blocks of 2, 3, 4, 6 and 8 years.
(b) High-mountain stations: composites without stations at or above 2000 m, where the synthetic tests
    showed the weakest withdrawal detection.
(c) Multiple testing: Benjamini-Hochberg false discovery rate over the family of regional slope tests
    (three regions, two definitions, onset and withdrawal), with bootstrap p-values.
(d) Recent seasons: the 2018-2023 withdrawal anomaly for station sets chosen without regard to the
    recent record: all stations with at least 30 dates in 1981-2017, and the stations with
    at least 30 dates in 1981-2017 and at least 5 of the 6 recent seasons.

Outputs: outputs/rev_block_length.csv, rev_no_high_mountain.csv, rev_fdr_regional.csv, rev_recent_selection.csv

Author: Somnath Luitel
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import INP, OUT  # noqa: E402

rng = np.random.default_rng(94)
NB = 4000
BASE = np.arange(1981, 2018)
ALL = np.arange(1981, 2024)

sp = pd.read_csv(INP / "station_province.csv", dtype={"station_id": str})
sp["region"] = np.where(sp.province.isin(["Sudur Pashchim", "Karnali", "Lumbini"]), "West",
                        np.where(sp.province == "Gandaki", "Central", "East"))
meta = sp[["station_id", "region", "lon", "elev"]]
wk = pd.read_csv(OUT / "wiks_station_dates_qc.csv", dtype={"station_id": str}).merge(meta, on="station_id")
cbd = pd.read_csv(OUT / "cb_station_dates.csv", dtype={"station_id": str}).merge(meta, on="station_id")
dec = pd.read_csv(OUT / "dhm_declared_dates.csv").set_index("year")["withdrawal_doy"].reindex(BASE).to_numpy(float)
DEFS = {"WiKS": (wk, ""), "two-knot": (cbd, "cb_")}
SETS = {"All": lambda d: d, "East provinces": lambda d: d[d.region == "East"], "East of 86E": lambda d: d[d.lon >= 86.0]}


def composite(d, col, yrs=BASE, min_n=30):
    P = d.pivot(index="station_id", columns="year", values=col).reindex(columns=yrs)
    P = P[P.notna().sum(axis=1) >= min_n]
    return P.median(axis=0).to_numpy(float), len(P)


def block(n, L):
    s = rng.integers(0, n - L + 1, int(np.ceil(n / L)))
    return np.concatenate([np.arange(a, a + L) for a in s])[:n]


def boot_slopes(y, L, yrs=BASE):
    out = []
    for _ in range(NB):
        i = block(len(y), L)
        i = i[np.isfinite(y[i])]
        if len(np.unique(i)) >= 15:
            out.append(stats.theilslopes(y[i], yrs[i].astype(float))[0] * 10)
    return np.array(out)


def ts(y, yrs=BASE):
    ok = np.isfinite(y)
    return stats.theilslopes(y[ok], yrs[ok].astype(float))[0] * 10


# (a) block length
rows = []
for dname, (d, pre) in DEFS.items():
    for sname, f in SETS.items():
        y, n = composite(f(d), pre + "withdrawal")
        for what, z in (("composite", y), ("declared minus composite", dec - y)):
            row = dict(definition=dname, set=sname, series=what, n_stations=n, slope=ts(z))
            for L in (2, 3, 4, 6, 8):
                b = boot_slopes(z, L)
                row[f"L{L}_lo"], row[f"L{L}_hi"] = np.percentile(b, 2.5), np.percentile(b, 97.5)
            rows.append(row)
A = pd.DataFrame(rows)
A.to_csv(OUT / "rev_block_length.csv", index=False)

# (b) without high-mountain stations
rows = []
for dname, (d, pre) in DEFS.items():
    for sname, f in SETS.items():
        for lab, dd in (("all elevations", f(d)), ("below 2000 m", f(d)[f(d).elev < 2000])):
            y, n = composite(dd, pre + "withdrawal")
            b = boot_slopes(y, 4)
            bd = boot_slopes(dec - y, 4)
            rows.append(dict(definition=dname, set=sname, stations=lab, n_stations=n, slope=ts(y),
                             lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), diff_slope=ts(dec - y),
                             diff_lo=np.percentile(bd, 2.5), diff_hi=np.percentile(bd, 97.5)))
B = pd.DataFrame(rows)
B.to_csv(OUT / "rev_no_high_mountain.csv", index=False)

# (c) false discovery rate over the regional tests
rows = []
for dname, (d, pre) in DEFS.items():
    for reg in ("West", "Central", "East"):
        for ev in ("onset", "withdrawal"):
            y, n = composite(d[d.region == reg], pre + ev)
            b = boot_slopes(y, 4)
            p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
            rows.append(dict(definition=dname, region=reg, event=ev, n_stations=n, slope=ts(y),
                             lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), p_boot=p))
C = pd.DataFrame(rows)
o = np.argsort(C.p_boot.to_numpy())
m = len(C)
q = np.empty(m)
q[o] = np.minimum.accumulate((C.p_boot.to_numpy()[o] * m / np.arange(1, m + 1))[::-1])[::-1]
C["q_fdr"] = np.minimum(q, 1.0)
C.to_csv(OUT / "rev_fdr_regional.csv", index=False)

# (d) recent seasons with station sets chosen independently of the recent record
w2 = pd.read_csv(OUT / "wiks_station_dates_2018_2023.csv", dtype={"station_id": str}).merge(meta, on="station_id")
full = pd.concat([wk, w2])
rows = []
for sname, f in SETS.items():
    P = f(full).pivot(index="station_id", columns="year", values="withdrawal").reindex(columns=ALL)
    nb, nr = P.loc[:, 1981:2017].notna().sum(axis=1), P.loc[:, 2018:2023].notna().sum(axis=1)
    for lab, keep in (("30+ dates before 2018 (any recent)", nb >= 30), ("30+ before 2018 and 5+ of 6 recent", (nb >= 30) & (nr >= 5))):
        Q = P[keep]
        Aq = Q.sub(Q.loc[:, 1981:2017].mean(axis=1), axis=0)
        cnt = Aq.notna().sum(axis=0)
        comp = Aq.median(axis=0).where(cnt >= (5 if sname != "All" else 15))
        rec, base = comp.loc[2018:2023], comp.loc[1981:2017]
        diff = rec.mean() - base.mean()
        bs = []
        for _ in range(2000):
            Bq = Aq.iloc[rng.integers(len(Aq), size=len(Aq))]
            c = Bq.median(axis=0)
            bs.append(c.loc[2018:2023].mean() - c.loc[1981:2017].mean())
        rows.append(dict(set=sname, selection=lab, n_stations=int(keep.sum()), recent_years=int(rec.notna().sum()),
                         min_stations_recent=int(cnt.loc[2018:2023].min()), diff=diff,
                         lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
D = pd.DataFrame(rows)
D.to_csv(OUT / "rev_recent_selection.csv", index=False)

pd.set_option("display.width", 250)
for name, T in (("block length", A), ("no high mountain", B), ("FDR regional", C), ("recent selection", D)):
    print(f"\n== {name}")
    print(T.round(2).to_string(index=False))
