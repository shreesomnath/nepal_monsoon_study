"""Step 99: supplementary tables as Markdown, built from the outputs of steps 94 to 97.
Output: outputs/supplement_tables_R1.md.

Author: Somnath Luitel
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OUT, WORK  # noqa: E402


def ci(v, lo, hi, d=1):
    f = lambda x: f"{x:+.{d}f}".replace("-", "−")
    return f"{f(v)} ({f(lo)} to {f(hi)})"


def md(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)) + "\n"


parts = ["# Supplementary tables\n",
         "Slopes in days per decade, 1981 to 2017, with moving-block bootstrap 95% intervals (blocks of 4 years, 4,000 draws) unless stated. "
         "'Difference' is the declared withdrawal minus the composite withdrawal; positive means the declared date is later.\n"]

q = pd.read_csv(OUT / "rev_qc_sensitivity.csv")
q["Composite slope"] = [ci(*r) for r in q[["slope", "lo", "hi"]].to_numpy()]
q["Difference slope"] = [ci(*r) for r in q[["diff_slope", "diff_lo", "diff_hi"]].to_numpy()]
q["variant"] = q.variant.map({"baseline": "Baseline (observed days, 85% complete)", "looser": "Suspect values kept", "stricter": "95% of days observed"})
parts += ["## Table S1. Sensitivity of the WiKS withdrawal composites to quality control\n",
          "Station dates recomputed for each variant without the null-based screening, so the three are compared on equal terms.\n",
          md(q[["variant", "set", "n_stations", "station_years", "Composite slope", "Difference slope"]].rename(
              columns={"variant": "Variant", "set": "Station set", "n_stations": "Composite stations", "station_years": "Analysed station-years"})),
          "Composite stations are those with at least 30 withdrawal dates in 1981–2017, the rule for inclusion in each composite. Analysed station-years are all station-years of the station group that pass the completeness rule in 1981–2017, before the composite rule is applied.\n"]

b = pd.read_csv(OUT / "rev_block_length.csv")
cols = ["definition", "set", "series", "slope"] + [f"L{L}" for L in (2, 3, 4, 6, 8)]
for L in (2, 3, 4, 6, 8):
    b[f"L{L}"] = [f"{lo + 1e-9:+.1f} to {hi + 1e-9:+.1f}".replace("-", "−") for lo, hi in b[[f"L{L}_lo", f"L{L}_hi"]].to_numpy()]
b["slope"] = b.slope.map(lambda x: f"{x + 1e-9:+.1f}".replace("-", "−"))
parts += ["## Table S2. Bootstrap intervals for block lengths of 2 to 8 years\n",
          md(b[cols].rename(columns={"definition": "Definition", "set": "Station set", "series": "Series", "slope": "Slope",
                                     **{f"L{L}": f"{L}-year blocks" for L in (2, 3, 4, 6, 8)}}))]

h = pd.read_csv(OUT / "rev_no_high_mountain.csv")
h["Composite slope"] = [ci(*r) for r in h[["slope", "lo", "hi"]].to_numpy()]
h["Difference slope"] = [ci(*r) for r in h[["diff_slope", "diff_lo", "diff_hi"]].to_numpy()]
parts += ["## Table S3. Withdrawal composites with and without stations at or above 2000 m\n",
          md(h[["definition", "set", "stations", "n_stations", "Composite slope", "Difference slope"]].rename(
              columns={"definition": "Definition", "set": "Station set", "stations": "Stations used", "n_stations": "Stations"}))]

s = pd.read_csv(OUT / "rev_realistic_synthetic.csv")
s["band"] = pd.cut(s.elev, [0, 1000, 2000, 5000], labels=["below 1000 m", "1000 to 2000 m", "2000 m and above"])
g = s.groupby(["width", "band"], observed=True)
S = pd.DataFrame({"Stations": g.station_id.nunique(), "Seasons": g.size(),
                  "Within 7 days (%)": (g.err.apply(lambda e: (e.abs() <= 7).mean()) * 100).round(0).astype(int),
                  "Median absolute error (days)": g.err.apply(lambda e: e.abs().median()).round(1),
                  "Mean error (days)": g.err.mean().round(1)}).reset_index()
S["width"] = S.width.map({0: "abrupt", 20: "20 days"})
parts += ["## Table S4. WiKS withdrawal on synthetic seasons resampled from each station's observed rainfall\n",
          "Seven-day blocks of each station's 1981–2017 pre-monsoon (1 April–31 May), core-monsoon (15 July–31 August) and post-monsoon (15 October–30 November) days; true withdrawal drawn from 5 September–15 October; 5% of days missing; four seasons per station and width.\n",
          md(S.rename(columns={"width": "Transition", "band": "Elevation"}))]

f = pd.read_csv(OUT / "rev_fdr_regional.csv")
f["Slope"] = [ci(*r) for r in f[["slope", "lo", "hi"]].to_numpy()]
f["p"] = f.p_boot.round(2)
f["q (FDR)"] = f.q_fdr.round(2)
parts += ["## Table S5. Regional slope tests with the Benjamini-Hochberg false discovery rate\n",
          "p from the bootstrap distribution (twice the share of draws on the other side of zero); q over the 12 tests.\n",
          md(f[["definition", "region", "event", "n_stations", "Slope", "p", "q (FDR)"]].rename(
              columns={"definition": "Definition", "region": "Region", "event": "Event", "n_stations": "Stations"}))]

r = pd.read_csv(OUT / "rev_recent_selection.csv")
r["Difference 2018–2023 minus 1981–2017 (days)"] = r["diff"].map(lambda x: f"{x + 1e-9:+.1f}".replace("-", "−"))
parts += ["## Table S6. Sensitivity of the recent withdrawal anomaly to station selection and recent reporting\n",
          "Median of station anomalies from each station's own 1981–2017 mean (gauge WiKS). The first row of each set uses only the record before 2018; the second also requires reports in at least five of the six recent seasons.\n",
          md(r[["set", "selection", "n_stations", "min_stations_recent", "Difference 2018–2023 minus 1981–2017 (days)"]].rename(
              columns={"set": "Station set", "selection": "Selection", "n_stations": "Stations", "min_stations_recent": "Fewest reporting in a recent year"}))]

e = pd.read_csv(OUT / "rev_enso_iod.csv").set_index("year").loc[2018:2023].reset_index().round(2)
parts += ["## Table S7. Withdrawal anomalies and climate modes in the recent seasons\n",
          "Anomalies in days from the 1981–2017 mean; ONI for August–October, DMI for September–October. Over 1981–2023 none of the four series correlates with either index (|r| ≤ 0.23, p ≥ 0.14).\n",
          md(e.rename(columns={"year": "Year", "gauge_fixed": "Gauge, fixed set", "gauge_east86": "Gauge, east of 86°E", "era5_fixed": "ERA5, fixed set",
                               "declared": "Declared", "oni_aso": "ONI (ASO)", "dmi_so": "DMI (SO)"}))]

(OUT / "supplement_tables_R1.md").write_text("\n".join(parts), encoding="utf-8")
print("written")
