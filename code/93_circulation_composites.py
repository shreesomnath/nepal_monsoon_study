"""Step 93: circulation around the declared and rainfall-based withdrawal dates,
and the figure of the circulation check.

Daily regional indices, 1981-2022 (steps 90 and 91):
  TTG       tropospheric temperature gradient (K), as in step 92
  WYI       Webster-Yang shear, 850 minus 200 hPa zonal wind over 0-20 N, 40-110 E (m/s)
  MFC       moisture-flux convergence over eastern Nepal, 26.5-28.5 N, 86-88.25 E (mm/day)
  TCWV      total column water vapour over eastern Nepal (kg m-2)
  Z200      200 hPa height over 25-35 N, 80-100 E, the Tibetan anticyclone (m)
Event-centred composites (lags -30 to +30 days) are formed for three reference dates in each year of 1981-2017:
the declared withdrawal, the gauge WiKS composite east of 86 E, and the TTG withdrawal. For each composite the
change across the date (mean of lags +1 to +10 minus lags -10 to -1) is reported; a sharper change means the
index turns at that date.

Outputs: outputs/circ_event_composites.csv, outputs/circ_event_changes.csv,
figures/manuscript_R1/Fig7_circulation.png/.pdf.

Author: Somnath Luitel
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIG, OUT  # noqa: E402

import os
CIRC = Path(os.environ.get("ERA5_CIRC", Path(__file__).resolve().parents[1] / "era5_circ"))
BASE = np.arange(1981, 2018)
LAGS = np.arange(-30, 31)
OKABE = dict(declared="#D55E00", gauge_east86="#0072B2", ttg_withdrawal="#009E73")
LABEL = dict(declared="Declared (DHM)", gauge_east86="Gauge WiKS, east of 86°E", ttg_withdrawal="TTG reversal")


def bm(da, lat, lon):
    sub = da.sel(latitude=slice(*lat), longitude=slice(*lon))
    w = np.cos(np.deg2rad(sub.latitude))
    return sub.weighted(w).mean(["latitude", "longitude"]).to_series()


def noleap(s):
    return s[~((s.index.month == 2) & (s.index.day == 29))].to_numpy(float)


def indices(y):
    c = xr.open_dataset(CIRC / f"circ_{y}.nc")
    v = xr.open_dataset(CIRC / f"vimd_{y}.nc")
    out = dict(
        TTG=noleap(bm(c.tt, (5, 35), (40, 100)) - bm(c.tt, (-15, 5), (40, 100))),
        WYI=noleap(bm(c.u850 - c.u200, (0, 20), (40, 110))),
        MFC=-noleap(v.vimd.sel(latitude=slice(28.5, 26.5), longitude=slice(86, 88.25)).mean(["latitude", "longitude"]).to_series()) * 86400,
        TCWV=noleap(bm(c.tcwv, (26.5, 28.5), (85.5, 88.5))),
        Z200=noleap(bm(c.z200, (25, 35), (80, 100))),
    )
    c.close()
    v.close()
    return out


def main():
    dates = pd.read_csv(OUT / "circ_dates.csv").set_index("year")
    IDX = {y: indices(y) for y in BASE}
    names = list(IDX[BASE[0]])
    rows, chg = [], []
    comp = {}
    for ref in OKABE:
        for nm in names:
            M = []
            for y in BASE:
                d = dates.loc[y, ref]
                if not np.isfinite(d):
                    continue
                i = int(d) - 1 + LAGS
                if i.min() < 0 or i.max() >= 365:
                    continue
                M.append(IDX[y][nm][i])
            M = np.array(M)
            m = M.mean(axis=0)
            comp[(ref, nm)] = (m, M.std(axis=0, ddof=1) / np.sqrt(len(M)))
            for lag, val in zip(LAGS, m):
                rows.append(dict(reference=ref, index=nm, lag=lag, mean=val))
            after, before = M[:, (LAGS >= 1) & (LAGS <= 10)].mean(axis=1), M[:, (LAGS >= -10) & (LAGS <= -1)].mean(axis=1)
            d = after - before
            chg.append(dict(reference=ref, index=nm, n_years=len(M), change=d.mean(),
                            se=d.std(ddof=1) / np.sqrt(len(d)), sd_index=np.std([IDX[y][nm][212:304] for y in BASE])))
    pd.DataFrame(rows).to_csv(OUT / "circ_event_composites.csv", index=False)
    C = pd.DataFrame(chg)
    C["change_in_sd"] = C.change / C.sd_index
    C.to_csv(OUT / "circ_event_changes.csv", index=False)
    print(C.round(3).to_string(index=False))

    # figure: (a) dates by year; (b-e) event composites (same style as code/60_figures.py).
    INK, LIGHT, MM = "#222222", "#D9D9D9", 1 / 25.4
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.edgecolor": INK,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})

    def clean(a):
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
        a.grid(axis="y", color=LIGHT, lw=0.5)
        a.set_axisbelow(True)

    def letter(a, t, title):
        a.set_title(title, loc="left")
        a.text(-0.035, 1.035, t, transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")

    fig = plt.figure(figsize=(180 * MM, 175 * MM), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    D = dates.loc[1981:2022]
    MFC_COL = INK   # purple is kept for OLR in the other figures
    for col, lab, c, mk in (("declared", LABEL["declared"], OKABE["declared"], "o"), ("gauge_east86", LABEL["gauge_east86"], OKABE["gauge_east86"], "o"),
                            ("ttg_withdrawal", LABEL["ttg_withdrawal"], OKABE["ttg_withdrawal"], "s"),
                            ("mfc_east_withdrawal", "End of moisture-flux convergence, eastern Nepal", MFC_COL, "^")):
        ax.plot(D.index, D[col], marker=mk, ms=2.6, lw=1.0, color=c, label=lab)
    ax.axvspan(2017.5, 2022.5, color="#EBEBEB", lw=0, zorder=0)
    ax.set_ylabel("Withdrawal (day of year)"); ax.set_xlabel("Year")
    ax.set_ylim(232, 320); ax.set_xlim(1980, 2023)
    ax.legend(ncol=2, frameon=False, loc="upper left")
    clean(ax); letter(ax, "a", "Withdrawal dates by definition")
    units = dict(TTG="Gradient (K)", MFC="Convergence (mm per day)", TCWV="Water vapour (kg m$^{-2}$)", Z200="Height (m)")
    full = dict(TTG="Tropospheric temperature gradient", MFC="Moisture-flux convergence, eastern Nepal",
                TCWV="Column water vapour, eastern Nepal", Z200="200 hPa height, 25–35°N, 80–100°E")
    for k, nm in enumerate(["TTG", "MFC", "TCWV", "Z200"]):
        a = fig.add_subplot(gs[1 + k // 2, k % 2])
        for ref in OKABE:
            m, se = comp[(ref, nm)]
            a.fill_between(LAGS, m - 1.96 * se, m + 1.96 * se, color=OKABE[ref], alpha=0.15, lw=0)
            a.plot(LAGS, m, color=OKABE[ref], lw=1.2, label=LABEL[ref])
        a.axvline(0, color=INK, lw=0.6)
        a.set_xlim(-30, 30); a.set_xticks([-30, -20, -10, 0, 10, 20, 30])
        a.set_xlabel("Days from the reference withdrawal date")
        a.set_ylabel(units[nm])
        clean(a); letter(a, "bcde"[k], full[nm])
        if k == 0:
            a.legend(frameon=False, title="Reference date", title_fontsize=7, loc="lower left")
    for ext in ("png", "pdf"):
        (FIG / "manuscript_R1").mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "manuscript_R1" / f"Fig7_circulation.{ext}", dpi=600)
    print("figure written")


if __name__ == "__main__":
    main()

