"""Step 92: circulation-based monsoon withdrawal dates and their comparison with the declared and rainfall dates
Tests whether the later declared withdrawal reflects a later reversal of the large-scale
circulation even where rainfall has already weakened.

Definitions, fixed before looking at the trends:
  TTG          large-scale thermal contrast (Goswami and Xavier 2005; Xavier et al. 2007): mean 200-600 hPa
               temperature over 5-35 N, 40-100 E minus that over 15 S-5 N, 40-100 E, area weighted.
               Withdrawal is the day after the last day from 1 August on which the 5-day running mean is positive.
  MFC east     moisture-flux convergence (minus the vertically integrated moisture divergence) over eastern
               Nepal, 26.5-28.5 N, 86-88.25 E. Withdrawal from the two-knot fit to the cumulative series
               (code/cb.py), the moisture-budget analogue of Walker and Bordoni (2016).
  MFC Nepal    the same over all of Nepal, 26.5-30.5 N, 80-88.25 E.
  MFC east WiKS  WiKS (code/wiks.py) applied to the daily MFC series over eastern Nepal.
The Webster-Yang shear index (850 minus 200 hPa zonal wind, 0-20 N, 40-110 E) is kept for the composites of
step 93 but is not used for a date: its zero crossing falls in November, after the monsoon has left Nepal.

Comparison for 1981 to 2017 with the declared withdrawal and the fixed-station gauge composites of step 76:
Theil-Sen slope with a moving-block bootstrap interval (blocks of 4 years, 4,000 draws), the step after 1997
(blocks of 3 years), correlations, and the slope of declared minus circulation date.

Outputs: outputs/circ_dates.csv, outputs/circ_tests.csv

Author: Somnath Luitel
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cb  # noqa: E402
import wiks  # noqa: E402
from config import INP, OUT, RULE  # noqa: E402

import os
CIRC = Path(os.environ.get("ERA5_CIRC", Path(__file__).resolve().parents[1] / "era5_circ"))
rng = np.random.default_rng(92)
NB = 4000
YRS = np.arange(1981, 2023)
BASE = np.arange(1981, 2018)


def noleap(s):
    s = s[~((s.index.month == 2) & (s.index.day == 29))]
    assert len(s) == 365, len(s)
    return s.to_numpy(float)


def box_mean(da, lat, lon):
    sub = da.sel(latitude=slice(*lat), longitude=slice(*lon))
    w = np.cos(np.deg2rad(sub.latitude))
    return sub.weighted(w).mean(["latitude", "longitude"]).to_series()


def ttg_withdrawal(x):
    r = pd.Series(x).rolling(5, center=True, min_periods=3).mean().to_numpy()
    idx = np.arange(365)
    pos = np.where((r > 0) & (idx >= 212))[0]        # from 1 August (index 212)
    on = np.where((r > 0) & (idx >= 90))[0]          # from 1 April
    return (pos[-1] + 2 if len(pos) else np.nan), (on[0] + 1 if len(on) else np.nan)


def series_for_year(y):
    c = xr.open_dataset(CIRC / f"circ_{y}.nc")
    v = xr.open_dataset(CIRC / f"vimd_{y}.nc")
    ttg = noleap(box_mean(c.tt, (5, 35), (40, 100)) - box_mean(c.tt, (-15, 5), (40, 100)))
    # vimd store has descending latitude
    mfc_e = -noleap(v.vimd.sel(latitude=slice(28.5, 26.5), longitude=slice(86, 88.25)).mean(["latitude", "longitude"]).to_series()) * 86400
    mfc_n = -noleap(v.vimd.sel(latitude=slice(30.5, 26.5), longitude=slice(80, 88.25)).mean(["latitude", "longitude"]).to_series()) * 86400
    c.close()
    v.close()
    return ttg, mfc_e, mfc_n


def dates():
    rows = []
    for y in YRS:
        if not ((CIRC / f"circ_{y}.nc").exists() and (CIRC / f"vimd_{y}.nc").exists()):
            continue
        ttg, mfc_e, mfc_n = series_for_year(y)
        w_ttg, o_ttg = ttg_withdrawal(ttg)
        ce, cn = cb.detect(mfc_e), cb.detect(mfc_n)
        we = wiks.detect(mfc_e, **RULE)
        rows.append(dict(year=y, ttg_onset=o_ttg, ttg_withdrawal=w_ttg,
                         mfc_east_onset=ce["onset"], mfc_east_withdrawal=ce["withdrawal"],
                         mfc_nepal_onset=cn["onset"], mfc_nepal_withdrawal=cn["withdrawal"],
                         mfc_east_wiks_onset=we["onset"], mfc_east_wiks_withdrawal=we["withdrawal"]))
    return pd.DataFrame(rows)


def gauge_composites():
    sp = pd.read_csv(INP / "station_province.csv", dtype={"station_id": str})
    sp["region"] = np.where(sp.province.isin(["Sudur Pashchim", "Karnali", "Lumbini"]), "West",
                            np.where(sp.province == "Gandaki", "Central", "East"))
    wk = pd.read_csv(OUT / "wiks_station_dates_qc.csv", dtype={"station_id": str}).merge(sp[["station_id", "region", "lon"]], on="station_id")
    sets = {"gauge_all": wk, "gauge_east_prov": wk[wk.region == "East"], "gauge_east86": wk[wk.lon >= 86.0]}
    out = {}
    for k, d in sets.items():
        P = d.pivot(index="station_id", columns="year", values="withdrawal").reindex(columns=BASE)
        P = P[P.notna().sum(axis=1) >= 30]
        out[k] = P.median(axis=0)
    return pd.DataFrame(out)


def block(n, L):
    s = rng.integers(0, n - L + 1, int(np.ceil(n / L)))
    return np.concatenate([np.arange(a, a + L) for a in s])[:n]


def slope_ci(y, yrs):
    ok = np.isfinite(y)
    s = stats.theilslopes(y[ok], yrs[ok].astype(float))[0] * 10
    bs = []
    for _ in range(NB):
        i = block(len(y), 4)
        i = i[np.isfinite(y[i])]
        if len(np.unique(i)) >= 15:
            bs.append(stats.theilslopes(y[i], yrs[i].astype(float))[0] * 10)
    return s, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def step_ci(y, yrs):
    late = yrs >= 1997
    d = np.nanmean(y[late]) - np.nanmean(y[~late])
    bs = []
    for _ in range(NB):
        a = y[~late][block(int((~late).sum()), 3)]
        b = y[late][block(int(late.sum()), 3)]
        bs.append(np.nanmean(b) - np.nanmean(a))
    return d, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    D = dates()
    dec = pd.read_csv(OUT / "dhm_declared_dates.csv").set_index("year")["withdrawal_doy"]
    G = gauge_composites()
    D = D.set_index("year").join(dec.rename("declared")).join(G)
    D.to_csv(OUT / "circ_dates.csv")
    B = D.loc[D.index.isin(BASE)]
    yrs = B.index.to_numpy()
    rows = []
    for col in ["declared", "gauge_all", "gauge_east_prov", "gauge_east86", "ttg_withdrawal",
                "mfc_east_withdrawal", "mfc_nepal_withdrawal", "mfc_east_wiks_withdrawal"]:
        y = B[col].to_numpy(float)
        s, lo, hi = slope_ci(y, yrs)
        st, slo, shi = step_ci(y, yrs)
        r = dict(series=col, n=int(np.isfinite(y).sum()), mean_doy=np.nanmean(y), sd=np.nanstd(y, ddof=1),
                 slope=s, slope_lo=lo, slope_hi=hi, step1997=st, step_lo=slo, step_hi=shi)
        for ref in ["declared", "gauge_east86", "gauge_all"]:
            ok = np.isfinite(y) & np.isfinite(B[ref].to_numpy(float))
            r[f"r_{ref}"] = stats.pearsonr(y[ok], B[ref].to_numpy(float)[ok])[0] if ok.sum() > 5 and col != ref else np.nan
        if col.startswith(("ttg", "mfc")):
            dd = B["declared"].to_numpy(float) - y
            r["diff_slope"], r["diff_lo"], r["diff_hi"] = slope_ci(dd, yrs)
            # do years in which the declaration is late relative to rainfall also have a late circulation?
            a = B["declared"].to_numpy(float) - B["gauge_east86"].to_numpy(float)
            b = y - B["gauge_east86"].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            r["r_declag_circlag"] = stats.pearsonr(a[ok], b[ok])[0]
        if (D.index >= 2018).any():
            r["recent_anom"] = np.nanmean(D.loc[D.index >= 2018, col]) - np.nanmean(y) if col in D else np.nan
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "circ_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(D.describe().round(1).T[["count", "mean", "std", "min", "max"]])
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
