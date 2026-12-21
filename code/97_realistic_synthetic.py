"""Step 97: WiKS withdrawal accuracy on synthetic seasons built from each station's own observed rainfall
using block resampling of observed station records.

For each station with at least 30 analysed seasons, synthetic seasons are made by block resampling (blocks of
7 consecutive observed days, which keeps wet and dry spells, breaks and clustered heavy days) from three pools
of the station's 1981-2017 record: pre-monsoon (1 April-31 May), core monsoon (15 July-31 August) and
post-monsoon (15 October-30 November). The season runs pre-monsoon until a true onset drawn from 1-30 June,
core monsoon until a true withdrawal drawn from 5 September-15 October, and post-monsoon after it. Transitions
are abrupt (width 0) or gradual (width 20 days, in which the probability of drawing a day from the later pool
rises linearly). 5% of days are set missing at random. Detection uses wiks.detect with the frozen RULE.

Reported by elevation band: share of withdrawals detected within 7 days, median absolute error and mean
error (bias).

Output: outputs/rev_realistic_synthetic.csv (per season), printed summary.

Author: Somnath Luitel
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wiks  # noqa: E402
from config import INP, OUT, RULE, YEARS  # noqa: E402

REPS = 4
WIDTHS = (0, 20)
BL = 7


def pool_days(v, a, b):
    """Blocks of BL consecutive fully observed days from day-of-year index window [a, b] of all years."""
    blocks = []
    for x in v:
        seg = x[a:b + 1]
        for s in range(0, len(seg) - BL + 1, BL):
            blk = seg[s:s + BL]
            if np.isfinite(blk).all():
                blocks.append(blk)
    return blocks


def draw(rng, blocks, n):
    out = []
    while len(out) < n:
        out.extend(blocks[rng.integers(len(blocks))])
    return np.array(out[:n])


def make_season(rng, pools, onset, wd, width):
    pre, mon, post = (draw(rng, p, 365) for p in pools)
    t = np.arange(365)
    p_on = np.clip((t - (onset - width / 2)) / max(width, 1e-9), 0, 1) if width else (t >= onset).astype(float)
    p_off = np.clip((t - (wd - width / 2)) / max(width, 1e-9), 0, 1) if width else (t >= wd).astype(float)
    u = rng.random(365)
    x = np.where(u < p_off, post, np.where(u < p_on, mon, pre))
    x[rng.random(365) < 0.05] = np.nan
    return x


def work(args):
    sid, elev, pools, seed = args
    rng = np.random.default_rng(seed)
    rows = []
    for width in WIDTHS:
        for _ in range(REPS):
            onset = int(rng.integers(151, 181))     # 1-30 June (0-based index)
            wd = int(rng.integers(247, 288))         # 5 September-15 October
            r = wiks.detect(make_season(rng, pools, onset, wd, width), **RULE)
            rows.append(dict(station_id=sid, elev=elev, width=width, true_withdrawal=wd + 1,
                             detected=r["withdrawal"], err=r["withdrawal"] - (wd + 1)))
    return rows


if __name__ == "__main__":
    d = np.load(INP / "daily_qc.npz", allow_pickle=True)
    X, status, sid, elev = d["X"], d["status"], d["station_id"], d["elev"]
    yr = pd.to_datetime(d["dates"]).year.to_numpy()
    good = pd.read_csv(OUT / "wiks_station_dates_qc.csv", dtype={"station_id": str}).groupby("station_id").withdrawal.count()
    good = set(good[good >= 30].index)
    V = np.where(status == 0, X, np.nan)
    jobs = []
    for i, s in enumerate(sid):
        if str(s) not in good:
            continue
        v = []
        for y in YEARS:
            x = V[i, yr == y]
            v.append(np.delete(x, 59) if x.size == 366 else x)
        pools = [pool_days(v, 90, 150), pool_days(v, 195, 242), pool_days(v, 287, 333)]
        if min(len(p) for p in pools) < 20:
            continue
        jobs.append((str(s), int(elev[i]), pools, 97000 + i))
    with Pool(8) as p:
        rows = [r for rs in p.map(work, jobs) for r in rs]
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "rev_realistic_synthetic.csv", index=False)
    R["band"] = pd.cut(R.elev, [0, 1000, 2000, 5000], labels=["below 1000 m", "1000-2000 m", "2000 m and above"])
    R["within7"] = R.err.abs() <= 7
    g = R.groupby(["width", "band"], observed=True)
    S = pd.DataFrame({"stations": g.station_id.nunique(), "seasons": g.size(), "detected_share": g.detected.apply(lambda s: s.notna().mean()),
                      "within_7d": g.within7.mean(), "median_abs_err": g.err.apply(lambda e: e.abs().median()), "bias": g.err.mean()})
    print(S.round(2).to_string())
    print("\nAll stations:", R.groupby("width").apply(lambda q: pd.Series({"within_7d": q.within7.mean(), "bias": q.err.mean()})).round(2).to_string())
