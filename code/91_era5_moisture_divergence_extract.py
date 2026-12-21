"""Step 91: daily ERA5 vertically integrated moisture divergence around Nepal.

Source: Google's public ARCO-ERA5 store (0.25 degree, hourly),
gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3, variable
vertical_integral_of_divergence_of_moisture_flux (kg m-2 s-1; negative is convergence).
The WeatherBench2 copy used by step 90 has this field missing.

Daily means of 00, 06, 12 and 18 UTC for the box 24 to 32 N, 78 to 90 E, 1981 to 2023.
One file per year: era5_circ/vimd_YYYY.nc. Resumable.

    python -u -W ignore code/91_era5_moisture_divergence_extract.py [--years 1981] [--threads 16]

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
STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VAR = "vertical_integral_of_divergence_of_moisture_flux"
import os
OUT = Path(os.environ.get("ERA5_CIRC", Path(__file__).resolve().parents[1] / "era5_circ"))
BOX = dict(latitude=slice(32, 24), longitude=slice(78, 90))  # latitude descending in this store


def fetch(da, i, tries=6):
    for k in range(tries):
        try:
            return da.isel(time=i).values
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=list(range(1981, 2024)))
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "extract_vimd.log", "a")
    ds = xr.open_zarr(STORE, chunks=None, storage_options=dict(token="anon"))
    tidx = pd.DatetimeIndex(ds["time"].values)
    da = ds[VAR].sel(**BOX)
    for y in a.years:
        path = OUT / f"vimd_{y}.nc"
        if path.exists():
            continue
        t = time.time()
        times = pd.date_range(f"{y}-01-01 00:00", f"{y}-12-31 18:00", freq="6h")
        idx = [tidx.get_loc(s) for s in times]
        with ThreadPoolExecutor(a.threads) as ex:
            arrs = list(ex.map(lambda i: fetch(da, i), idx))
        x = np.stack(arrs).astype("float64")
        assert np.isfinite(x).all(), y
        days = pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D")
        daily = x.reshape(len(days), 4, *x.shape[1:]).mean(axis=1).astype("float32")
        res = xr.Dataset(dict(vimd=(("time", "latitude", "longitude"), daily)),
                         coords=dict(time=days, latitude=da["latitude"].values, longitude=da["longitude"].values))
        res["vimd"].attrs = dict(units="kg m-2 s-1", comment="daily mean of 00, 06, 12, 18 UTC; negative is convergence")
        tmp = path.with_suffix(".tmp.nc")
        res.to_netcdf(tmp, encoding=dict(vimd=dict(zlib=True, complevel=4)))
        os.replace(tmp, path)
        jja = float(res.vimd.sel(time=res.time.dt.month.isin([6, 7, 8]), latitude=slice(30, 27), longitude=slice(81, 88)).mean())
        msg = f"{time.strftime('%H:%M:%S')} {y}: {time.time() - t:.0f}s; Nepal JJA mean divergence {jja * 86400:.2f} mm/day"
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        os._exit(0)  # avoid the gcsfs shutdown hang on Windows
