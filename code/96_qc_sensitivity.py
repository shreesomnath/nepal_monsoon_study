"""Step 96: sensitivity of the withdrawal composites to the quality-control choices.

Variants of the station WiKS dates of step 51 (same frozen RULE):
  baseline   observed days only (status 0), station-year analysed when 85% of 22 March-10 December is observed
  looser     suspect values kept (status 0 or 3: June-September months recorded as exactly zero at wet
             stations, and runs of five or more identical positive values)
  stricter   as baseline but 95% of 22 March-10 December observed
Composites (median over stations with at least 30 dates, 1981-2017) for all stations, the East provinces and the
stations east of 86 E, with Theil-Sen slopes, moving-block bootstrap intervals (blocks of 4 years, 4,000 draws)
and the slope of declared minus composite. The null-based screening of step 56 is not applied to any variant,
so the three are compared on equal terms.

Outputs: outputs/rev_qc_station_dates_<variant>.csv, outputs/rev_qc_sensitivity.csv

Author: Somnath Luitel
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wiks  # noqa: E402
from config import INP, OUT, RULE, SPAN, YEARS  # noqa: E402

VARIANTS = {"baseline": ((0,), 0.85), "looser": ((0, 3), 0.85), "stricter": ((0,), 0.95)}
BASE = np.arange(1981, 2018)


def work(args):
    sid, y, x = args
    r = wiks.detect(x, **RULE)
    return dict(station_id=sid, year=y, withdrawal=r["withdrawal"], onset=r["onset"])


def station_dates(X, status, sid, yr, keep, share):
    V = np.where(np.isin(status, keep), X, np.nan)
    jobs = []
    for i in range(len(sid)):
        for y in YEARS:
            v = V[i, yr == y]
            if v.size == 366:
                v = np.delete(v, 59)
            if np.isfinite(v[SPAN]).mean() >= share:
                jobs.append((sid[i], y, v))
    with Pool(8) as pool:
        return pd.DataFrame(pool.map(work, jobs, chunksize=25))


def block(rng, n, L=4):
    s = rng.integers(0, n - L + 1, int(np.ceil(n / L)))
    return np.concatenate([np.arange(a, a + L) for a in s])[:n]


def slope_ci(rng, y):
    ok = np.isfinite(y)
    s = stats.theilslopes(y[ok], BASE[ok].astype(float))[0] * 10
    bs = []
    for _ in range(4000):
        i = block(rng, len(y))
        i = i[np.isfinite(y[i])]
        if len(np.unique(i)) >= 15:
            bs.append(stats.theilslopes(y[i], BASE[i].astype(float))[0] * 10)
    return s, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


if __name__ == "__main__":
    d = np.load(INP / "daily_qc.npz", allow_pickle=True)
    X, status, sid = d["X"], d["status"], d["station_id"]
    yr = pd.to_datetime(d["dates"]).year.to_numpy()
    sp = pd.read_csv(INP / "station_province.csv", dtype={"station_id": str})
    sp["region"] = np.where(sp.province.isin(["Sudur Pashchim", "Karnali", "Lumbini"]), "West",
                            np.where(sp.province == "Gandaki", "Central", "East"))
    dec = pd.read_csv(OUT / "dhm_declared_dates.csv").set_index("year")["withdrawal_doy"].reindex(BASE).to_numpy(float)
    rng = np.random.default_rng(96)
    rows = []
    for name, (keep, share) in VARIANTS.items():
        path = OUT / f"rev_qc_station_dates_{name}.csv"
        if path.exists():
            df = pd.read_csv(path, dtype={"station_id": str})
        else:
            df = station_dates(X, status, sid, yr, keep, share)
            df.to_csv(path, index=False)
        df = df.merge(sp[["station_id", "region", "lon"]], on="station_id")
        for sname, sub in (("All", df), ("East provinces", df[df.region == "East"]), ("East of 86E", df[df.lon >= 86.0])):
            P = sub.pivot(index="station_id", columns="year", values="withdrawal").reindex(columns=BASE)
            P = P[P.notna().sum(axis=1) >= 30]
            y = P.median(axis=0).to_numpy(float)
            s, lo, hi = slope_ci(rng, y)
            ds, dlo, dhi = slope_ci(rng, dec - y)
            rows.append(dict(variant=name, set=sname, station_years=len(sub), n_stations=len(P),
                             slope=s, lo=lo, hi=hi, diff_slope=ds, diff_lo=dlo, diff_hi=dhi))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "rev_qc_sensitivity.csv", index=False)
    print(R.round(2).to_string(index=False))
