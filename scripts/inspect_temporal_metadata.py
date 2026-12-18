from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1] if False else Path.cwd()
DATA_DIR = ROOT / "data" / "raw" / "lmd_all_years"
YEARS = ("MY34", "MY35", "MY36")
DAILY_PATTERN = "griddedcdod_{year}_v2-5.nc"
SUBDAILY_PATTERN = "griddedcdod_{year}_v2-5-1.nc"
TIME_VARIABLES = ("minMJD", "aveMJD", "maxMJD", "gridMJDanom")


def safe_values(values: np.ndarray, limit: int = 12) -> str:
    flat = np.asarray(values).ravel()
    if flat.size == 0:
        return "[]"
    return np.array2string(flat[:limit], precision=8, separator=", ")


def finite_stats(var: xr.DataArray) -> str:
    values = np.asarray(var.values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "no finite values"
    return (
        f"finite={finite.size:,}/{values.size:,}; "
        f"min={np.min(finite):.8f}; "
        f"median={np.median(finite):.8f}; "
        f"max={np.max(finite):.8f}; "
        f"P05={np.percentile(finite, 5):.8f}; "
        f"P95={np.percentile(finite, 95):.8f}"
    )


def print_variable(ds: xr.Dataset, name: str) -> None:
    if name not in ds.variables:
        print(f"\n{name}: NOT PRESENT")
        return

    var = ds[name]
    print(f"\nVARIABLE: {name}")
    print(f"  dimensions: {var.dims}")
    print(f"  shape: {var.shape}")
    print(f"  dtype: {var.dtype}")
    print("  ATTRIBUTES:")
    if var.attrs:
        for key, value in var.attrs.items():
            print(f"    {key}: {value}")
    else:
        print("    (none)")
    if np.issubdtype(var.dtype, np.number):
        print(f"  STATS: {finite_stats(var)}")
        print(f"  FIRST VALUES: {safe_values(var.values)}")


def inspect_file(path: Path, label: str) -> None:
    print("\n" + "=" * 88)
    print(f"{label}: {path.name}")
    print("=" * 88)

    if not path.exists():
        print("FILE NOT FOUND")
        return

    print(f"size_MB: {path.stat().st_size / (1024 * 1024):.2f}")

    with xr.open_dataset(path, decode_times=False) as ds:
        print("GLOBAL ATTRIBUTES:")
        for key in ("title", "version", "creation_date", "comment", "references"):
            if key in ds.attrs:
                print(f"  {key}: {ds.attrs[key]}")

        print("DIMENSIONS:")
        for key, value in ds.sizes.items():
            print(f"  {key}: {value}")

        for name in TIME_VARIABLES:
            print_variable(ds, name)

        if "cdodtw" in ds.variables:
            tw = np.asarray(ds["cdodtw"].values, dtype=float)
            valid = np.isfinite(tw) & (tw > 0)
            values, counts = np.unique(tw[valid], return_counts=True)
            total = int(counts.sum())
            print("\nCDODTW DISTRIBUTION:")
            print(f"  valid positive cells: {total:,}")
            for value, count in zip(values, counts):
                print(
                    f"  {value:.8g} sols: {int(count):,} "
                    f"({100.0 * count / total:.4f}%)"
                )

        if "Time" in ds.coords:
            print("\nTIME COORDINATE:")
            print(f"  attrs: {ds['Time'].attrs}")
            print(f"  first values: {safe_values(ds['Time'].values)}")

        for candidate in ("MUT", "mut", "local_time", "time_of_day", "time"):
            if candidate in ds.variables and candidate not in TIME_VARIABLES:
                print_variable(ds, candidate)


def main() -> int:
    print("DUSTWATCH MARS — EXACT TEMPORAL METADATA INSPECTOR")
    print(f"Working directory: {ROOT}")
    print(f"Data directory: {DATA_DIR}")
    print("Read-only: no source NetCDF files will be modified.")

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    for year in YEARS:
        daily = DATA_DIR / DAILY_PATTERN.format(year=year)
        subdaily = DATA_DIR / SUBDAILY_PATTERN.format(year=year)
        inspect_file(daily, f"{year} DAILY V2.5")
        inspect_file(subdaily, f"{year} SUB-DAILY V2.5.1")

    print("\n" + "=" * 88)
    print("INSPECTION COMPLETE")
    print("Copy the full output, especially each MJD variable's comment and units.")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
