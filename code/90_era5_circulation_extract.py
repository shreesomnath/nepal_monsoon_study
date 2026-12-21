"""Step 90: daily ERA5 circulation fields for the monsoon withdrawal check.

Source: the public WeatherBench2 copy of ERA5 (6-hourly, 1.5 degree, conservative regridding),
gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr,
anonymous access. The store ends on 10 January 2023, so the circulation analysis covers 1981 to 2022,
the same period as the OLR check.

Daily means of the four 6-hourly fields (00, 06, 12, 18 UTC) are written for the domain 15 S to 45 N,
30 to 120 E:
    tt      mean temperature of the 200, 250, 300, 400, 500 and 600 hPa levels (K)
    u850    zonal wind at 850 hPa (m/s)
    v850    meridional wind at 850 hPa (m/s)
    u200    zonal wind at 200 hPa (m/s)
    z200    geopotential at 200 hPa divided by g (m)
    tcwv    total column water vapour (kg m-2)
    q700    specific humidity at 700 hPa (kg/kg)

The moisture divergence of this store is missing (all values NaN), so it is taken from the 0.25 degree
ARCO store by step 91.

One file per year: era5_circ/circ_YYYY.nc. Resumable: finished years are skipped.

    python -u -W ignore code/90_era5_circulation_extract.py [--years 1981 1982] [--threads 12]

Author: Somnath Luitel
"""
import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")
STORE = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
import os
OUT = Path(os.environ.get("ERA5_CIRC", Path(__file__).resolve().parents[1] / "era5_circ"))
LAT = slice(-15, 45)
LON = slice(30, 120)
TT_LEVELS = [200, 250, 300, 400, 500, 600]
G = 9.80665


def fetch(da, sl, tries=6):
    for k in range(tries):
        try:
            return da.isel(time=sl).values
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def extract_year(ds, tidx, year, threads):
    t0 = pd.Timestamp(f"{year}-01-01 00:00")
    t1 = pd.Timestamp(f"{year}-12-31 18:00")
    i0, i1 = tidx.get_loc(t0), tidx.get_loc(t1) + 1
    # slices of 8 time steps aligned with the store chunks
    starts = list(range(i0 - i0 % 8, i1, 8))
    sls = [slice(max(s, i0), min(s + 8, i1)) for s in starts]
    sub = ds.sel(latitude=LAT, longitude=LON)
    lev = list(ds["level"].values)
    pieces = {
        "tt": (sub["temperature"].sel(level=TT_LEVELS), lambda a: a.mean(axis=1)),
        "u850": (sub["u_component_of_wind"].sel(level=850), None),
        "v850": (sub["v_component_of_wind"].sel(level=850), None),
        "u200": (sub["u_component_of_wind"].sel(level=200), None),
        "z200": (sub["geopotential"].sel(level=200), lambda a: a / G),
        "tcwv": (sub["total_column_water_vapour"], None),
        "q700": (sub["specific_humidity"].sel(level=700), None),
    }
    assert all(l in lev for l in TT_LEVELS + [200, 700, 850])
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    out = {}
    for name, (da, f) in pieces.items():
        with ThreadPoolExecutor(threads) as ex:
            arrs = list(ex.map(lambda s: fetch(da, s), sls))
        a = np.concatenate(arrs, axis=0).astype("float64")
        if f is not None:
            a = f(a)
        assert a.shape[0] == 4 * len(days), (name, a.shape)
        daily = a.reshape(len(days), 4, *a.shape[1:]).mean(axis=1).astype("float32")
        # the store is (time, longitude, latitude); write (time, latitude, longitude)
        out[name] = (("time", "latitude", "longitude"), np.swapaxes(daily, 1, 2))
    return xr.Dataset(out, coords=dict(time=days, latitude=sub["latitude"].values, longitude=sub["longitude"].values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=list(range(1981, 2023)))
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "extract.log", "a")
    ds = xr.open_zarr(STORE, chunks=None, storage_options=dict(token="anon"))
    tidx = pd.DatetimeIndex(ds["time"].values)
    for y in a.years:
        path = OUT / f"circ_{y}.nc"
        if path.exists():
            continue
        t = time.time()
        res = extract_year(ds, tidx, y, a.threads)
        for v in res.data_vars:
            assert np.isfinite(res[v].values).all(), (y, v)
        tmp = path.with_suffix(".tmp.nc")
        res.to_netcdf(tmp, encoding={v: dict(zlib=True, complevel=4) for v in res.data_vars})
        os.replace(tmp, path)
        msg = (f"{time.strftime('%H:%M:%S')} {y}: {time.time() - t:.0f}s; "
               f"Nepal-box JJA tcwv {float(res.tcwv.sel(latitude=slice(27, 30), longitude=slice(81, 88)).sel(time=res.time.dt.month.isin([6, 7, 8])).mean()):.1f} kg/m2")
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
    sys.stdout.flush()
    os._exit(0)  # avoid the gcsfs shutdown hang on Windows


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        os._exit(0)
