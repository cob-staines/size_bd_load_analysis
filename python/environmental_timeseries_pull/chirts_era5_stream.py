"""
CHIRTS-ERA5 daily Tmax for many grid cells, one year at a time, by spatial tile
==============================================================================
Reads one yearly CHIRTS-ERA5 file, from a local copy if there is one, otherwise by byte-range
HTTP streaming from the CHC server, and returns the daily series at a set of grid-cell centers.

Why by tile: each yearly file (~7.2 GB) is stored in compressed chunks of 19 days x 137 latitude
rows x 379 longitude columns (~7 x 19 degrees). Our cells fall in ~15 of the 361 spatial tiles.
For each tile we read the small box spanning its cells, so only those chunks are transferred:
~1 GB and ~20 min per year at 800 kB/s (tested 2026-12-21, campus VPN; streamed 2017 values were
identical to the local file). Reading cell by cell would fetch the same chunks many times.

The CHC server rate-limits (HTTP 429) off campus; on the UCSB VPN it did not. A 429 is retried
after a wait, a few times, then raised.

Used by update_env_cache.py (fetch_era5); can also be run alone to test one year:
    python chirts_era5_stream.py --year 2010 --cells env_cache/chirps.parquet
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

URL = ("https://data.chc.ucsb.edu/experimental/CHIRTS-ERA5/"
       "tmax/netcdf/daily/CHIRTS-ERA5.daily_Tmax.{year}.nc")
FILENAME = "CHIRTS-ERA5.daily_Tmax.{year}.nc"

log = logging.getLogger("chirts_era5_stream")


def _is_429(exc):
    # fsspec reports a 429 on open as FileNotFoundError; the real cause is in the chain
    while exc is not None:
        if "429" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _with_retries(fn, what, retries, wait):
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:
            if _is_429(exc) and attempt < retries:
                log.warning(f"  429 on {what}; waiting {wait:.0f} s (retry {attempt + 1} of {retries})")
                time.sleep(wait)
                continue
            raise


def local_file(local_dir, year):
    """The local yearly file, if present and not an empty leftover from a failed download."""
    if local_dir is None:
        return None
    path = Path(local_dir) / FILENAME.format(year=year)
    return path if path.exists() and path.stat().st_size > 0 else None


def extract_year(year, cells, local_dir=None, block_size=2**20, retries=3, wait=300):
    """
    Daily Tmax (deg C) for one year at each cell center.

    cells: DataFrame with cell_id, lon, lat (cell centers on the 0.05 deg grid).
    Returns a long DataFrame: cell_id, date, value (NaN where the file has no data).
    """
    path = local_file(local_dir, year)
    handle = None
    if path is not None:
        log.info(f"  {year}: local {path.name}")
        ds = xr.open_dataset(path, engine="h5netcdf")
    else:
        import fsspec
        log.info(f"  {year}: streaming from CHC")
        fs = fsspec.filesystem("https")
        handle = _with_retries(lambda: fs.open(URL.format(year=year), block_size=block_size),
                               f"opening {year}", retries, wait)
        ds = _with_retries(lambda: xr.open_dataset(handle, engine="h5netcdf"),
                           f"metadata {year}", retries, wait)
    try:
        var = ds["temp"]
        chunks = var.encoding.get("chunksizes") or (ds.sizes["time"], 137, 379)
        lat, lon = ds["latitude"].values, ds["longitude"].values
        rows = np.abs(lat[None, :] - cells["lat"].values[:, None]).argmin(axis=1)
        cols = np.abs(lon[None, :] - cells["lon"].values[:, None]).argmin(axis=1)
        # cell centers sit on the file's grid points; a larger offset means a grid mismatch
        off = np.maximum(np.abs(lat[rows] - cells["lat"].values), np.abs(lon[cols] - cells["lon"].values))
        if off.max() > 0.001:
            raise ValueError(f"{year}: cell centers off the file grid by up to {off.max():.4f} deg")
        idx = cells.assign(row=rows, col=cols,
                           tile=[(int(r), int(c)) for r, c in zip(rows // chunks[1], cols // chunks[2])])

        frames = []
        start = time.time()
        for tile, g in idx.groupby("tile"):
            r0, r1, c0, c1 = g["row"].min(), g["row"].max() + 1, g["col"].min(), g["col"].max() + 1
            box = _with_retries(lambda: var[:, r0:r1, c0:c1].values, f"{year} tile {tile}", retries, wait)
            vals = box[:, g["row"].values - r0, g["col"].values - c0]  # (days, cells in tile)
            frames.append(pd.DataFrame(vals, columns=g["cell_id"].values))
        wide = pd.concat(frames, axis=1)
        wide.insert(0, "date", pd.to_datetime(ds["time"].values).normalize())
        log.info(f"  {year}: {len(idx)} cells in {idx['tile'].nunique()} tiles, {time.time() - start:.0f} s")
    finally:
        # close explicitly: leaving an h5netcdf file on an fsspec handle to interpreter shutdown
        # segfaulted in testing
        ds.close()
        if handle is not None:
            handle.close()
    out = wide.melt(id_vars="date", var_name="cell_id", value_name="value")
    out["value"] = out["value"].astype(float)
    return out[["cell_id", "date", "value"]]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                        datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--cells", type=Path, required=True, help="parquet or csv with a cell_id column")
    p.add_argument("--local-dir", type=Path, default=Path(__file__).resolve().parent / "chirts_era5")
    a = p.parse_args()
    ids = (pd.read_parquet(a.cells, columns=["cell_id"]) if a.cells.suffix == ".parquet"
           else pd.read_csv(a.cells, dtype={"cell_id": str}))["cell_id"].unique()
    cx, cy = np.array([s.split("_") for s in ids]).astype(int).T
    cells = pd.DataFrame({"cell_id": ids, "lon": (cx + 0.5) * 0.05, "lat": (cy + 0.5) * 0.05})
    df = extract_year(a.year, cells, local_dir=a.local_dir)
    print(df.describe(), "\nmissing:", int(df["value"].isna().sum()))
