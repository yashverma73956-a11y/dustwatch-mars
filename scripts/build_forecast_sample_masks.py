#!/usr/bin/env python3
"""Build freshness- and target-time-valid sample masks for DUSTWATCH MARS.

Reads existing MY24-MY33 causal daily NetCDF files and creates a separate
mask-only NetCDF per Martian year. It does not alter existing causal datasets
or raw source files, regrid, interpolate, fill gaps, or train a model.

For each forecast issue time and native-grid cell:
  fresh_input(age_cap) = input_valid AND 0 <= support_age <= age_cap
  future_target(h) = target_valid AND (target_nominal_time - target_TW/2)
                                      >= issue_time
  usable_pair(h, age_cap) = fresh_input(age_cap) AND future_target(h)

The 1-, 3-, and 5-sol input-age caps are sensitivity settings, not physical
constants. All three are retained so subsequent model evaluation can compare
them instead of silently selecting one.

Requirements: numpy, pandas, xarray, netCDF4.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "causal_daily"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "forecast_sample_masks"
DEFAULT_YEARS = list(range(24, 34))
AGE_CAPS = (1.0, 3.0, 5.0)
HORIZONS = (1, 3, 5)
TOL = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build sensitivity masks for fresh inputs and wholly-future target labels."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--years", nargs="+", type=int, default=DEFAULT_YEARS,
        help="Martian years, e.g. 25 27 34. Default: MY24-MY33."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing mask files. Default is to refuse overwriting."
    )
    return parser.parse_args()


def latitude_area_weights(lat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ascending latitude order and exact spherical latitude-band areas.

    Longitude cell widths are regular and constant for the LMD grids, so they
    cancel in normalized coverage percentages. Cell edges are inferred from
    adjacent coordinate centres and clipped to the poles.
    """
    lat = np.asarray(lat, dtype=np.float64)
    if lat.ndim != 1 or lat.size < 2 or not np.all(np.isfinite(lat)):
        raise ValueError("Latitude must be a finite 1-D coordinate with >=2 cells.")
    order = np.argsort(lat)
    values = lat[order]
    if np.any(np.diff(values) <= 0):
        raise ValueError("Latitude coordinate contains duplicate or non-increasing centres.")
    spacing = np.diff(values)
    if not np.allclose(spacing, np.median(spacing), atol=1e-5, rtol=0):
        raise ValueError("Latitude grid is not regular; refusing inferred cell bounds.")
    edges = np.empty(values.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (values[:-1] + values[1:])
    edges[0] = max(-90.0, values[0] - 0.5 * spacing[0])
    edges[-1] = min(90.0, values[-1] + 0.5 * spacing[-1])
    weights = np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1]))
    if np.any(weights <= 0):
        raise ValueError("Computed non-positive spherical latitude-band area.")
    return order, weights


def area_coverage(mask: np.ndarray, lat_weights: np.ndarray) -> float:
    """Spherical area-weighted coverage of one (lat, lon) mask, in percent."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[0] != lat_weights.size:
        raise ValueError("Mask must have shape (latitude, longitude).")
    total = float(np.sum(lat_weights) * mask.shape[1])
    observed = float(np.sum(mask * lat_weights[:, None]))
    if total <= 0:
        raise ValueError("Non-positive total grid area.")
    result = 100.0 * observed / total
    if not (-TOL <= result <= 100.0 + TOL):
        raise RuntimeError(f"Area coverage out of bounds: {result}")
    return float(np.clip(result, 0.0, 100.0))


def require_variable(ds: xr.Dataset, name: str, dims: Tuple[str, ...] | None = None) -> None:
    if name not in ds.variables:
        raise KeyError(f"Required variable is missing: {name}")
    if dims is not None and ds[name].dims != dims:
        raise ValueError(f"{name} dimensions {ds[name].dims}; expected {dims}.")


def process_year(year: int, source_path: Path, output_dir: Path, overwrite: bool) -> List[Dict[str, object]]:
    out_path = output_dir / f"MY{year:02d}_forecast_sample_masks.nc"
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {out_path}. Use --overwrite to replace this derived mask file."
        )

    print("\n" + "=" * 76)
    print(f"BUILDING FRESHNESS/TARGET MASKS — MY{year}")
    print("=" * 76)
    print(f"Input: {source_path.name}")

    with xr.open_dataset(source_path, decode_times=False) as ds:
        for name in ("input_valid_mask", "input_age_since_latest_support_sols"):
            require_variable(ds, name, ("issue_time", "latitude", "longitude"))
        for h in HORIZONS:
            require_variable(ds, f"target_valid_mask_h{h}", ("issue_time", "latitude", "longitude"))
            require_variable(ds, f"target_cdodtw_sols_h{h}", ("issue_time", "latitude", "longitude"))
            require_variable(ds, f"target_nominal_time_h{h}", ("issue_time",))
        for name in ("issue_time", "latitude", "longitude"):
            if name not in ds.coords:
                raise KeyError(f"Required coordinate missing: {name}")

        issue_time = np.asarray(ds["issue_time"].values, dtype=np.float64)
        lat = np.asarray(ds["latitude"].values, dtype=np.float64)
        lon = np.asarray(ds["longitude"].values, dtype=np.float64)
        input_valid = np.asarray(ds["input_valid_mask"].values, dtype=bool)
        input_age = np.asarray(ds["input_age_since_latest_support_sols"].values, dtype=np.float64)
        source_version = str(ds.attrs.get("source_dataset_version", "unknown"))
        source_file = str(ds.attrs.get("source_file", "unknown"))
        source_title = str(ds.attrs.get("source_global_title", ""))

        if issue_time.ndim != 1 or issue_time.size < 2 or np.any(~np.isfinite(issue_time)):
            raise ValueError(f"MY{year}: invalid issue_time coordinate.")
        if np.any(np.diff(issue_time) <= 0):
            raise ValueError(f"MY{year}: issue_time is not strictly increasing.")
        expected_shape = (issue_time.size, lat.size, lon.size)
        if input_valid.shape != expected_shape or input_age.shape != expected_shape:
            raise ValueError(f"MY{year}: input arrays do not match expected shape {expected_shape}.")

        lat_order, lat_weights = latitude_area_weights(lat)
        # Causal builder already sorts lat/lon ascending; this is a defensive check.
        if not np.array_equal(lat_order, np.arange(lat.size)):
            raise ValueError(f"MY{year}: latitude is not ascending in the causal file; refusing silent reordering.")
        if np.any(np.diff(lon) <= 0):
            raise ValueError(f"MY{year}: longitude is not strictly ascending.")
        lon_diff = np.diff(lon)
        if not np.allclose(lon_diff, np.median(lon_diff), atol=1e-5, rtol=0):
            raise ValueError(f"MY{year}: longitude grid is not regular.")
        if not np.isclose(np.median(lon_diff) * lon.size, 360.0, atol=1e-4):
            raise ValueError(f"MY{year}: longitude centres do not define a full global grid.")

        # Input age is only meaningful where the as-of input mask is true.
        if np.any(input_valid & ~np.isfinite(input_age)):
            raise ValueError(f"MY{year}: valid input cells have non-finite support ages.")
        if np.any(input_valid & (input_age < -TOL)):
            raise ValueError(f"MY{year}: negative input support age indicates future leakage.")

        input_fresh_masks: Dict[float, np.ndarray] = {}
        data_vars: Dict[str, tuple] = {}
        summary_rows: List[Dict[str, object]] = []

        # Freshness masks for all age caps; do not choose one cap here.
        for cap in AGE_CAPS:
            mask = input_valid & np.isfinite(input_age) & (input_age >= -TOL) & (input_age <= cap + TOL)
            input_fresh_masks[cap] = mask
            name = f"input_fresh_mask_max_age_{int(cap)}d"
            data_vars[name] = (("issue_time", "latitude", "longitude"), mask.astype(np.uint8))

        # Base input coverage summaries by cap.
        for cap, mask in input_fresh_masks.items():
            cov = np.array([area_coverage(m, lat_weights) for m in mask])
            summary_rows.append({
                "martian_year": f"MY{year}",
                "dataset_version": source_version,
                "source_file": source_file,
                "metric": "fresh_input_coverage",
                "horizon_sols": 0,
                "max_input_age_sols": cap,
                "mean_area_coverage_percent": float(np.mean(cov)),
                "median_area_coverage_percent": float(np.median(cov)),
                "p10_area_coverage_percent": float(np.percentile(cov, 10)),
                "p90_area_coverage_percent": float(np.percentile(cov, 90)),
                "issue_times_with_any_valid_cells": int(np.sum(mask.reshape(issue_time.size, -1).any(axis=1))),
                "valid_issue_cell_pairs": int(mask.sum()),
                "source_global_title": source_title,
            })

        # Future-only target masks and joint usable sample masks.
        for h in HORIZONS:
            target_valid = np.asarray(ds[f"target_valid_mask_h{h}"].values, dtype=bool)
            target_tw = np.asarray(ds[f"target_cdodtw_sols_h{h}"].values, dtype=np.float64)
            target_nominal = np.asarray(ds[f"target_nominal_time_h{h}"].values, dtype=np.float64)
            if target_valid.shape != expected_shape or target_tw.shape != expected_shape:
                raise ValueError(f"MY{year}: target h{h} arrays have unexpected dimensions.")
            if target_nominal.shape != issue_time.shape:
                raise ValueError(f"MY{year}: target nominal time h{h} has unexpected shape.")

            lead = target_nominal - issue_time
            if np.any(np.isfinite(lead) & (lead < h - 1e-4)):
                raise ValueError(f"MY{year}: target h{h} nominal lead is shorter than {h} sols.")
            if np.any(target_valid & (~np.isfinite(target_tw) | (target_tw <= 0))):
                raise ValueError(f"MY{year}: target valid mask includes invalid target temporal windows for h{h}.")

            # Conservative support start for a centred IWB target window.
            target_support_start = target_nominal[:, None, None] - 0.5 * target_tw
            wholly_future = target_valid & np.isfinite(target_support_start) & (
                target_support_start >= issue_time[:, None, None] - TOL
            )
            future_name = f"target_future_only_mask_h{h}"
            data_vars[future_name] = (("issue_time", "latitude", "longitude"), wholly_future.astype(np.uint8))

            future_cov = np.array([area_coverage(m, lat_weights) for m in wholly_future])
            target_cov = np.array([area_coverage(m, lat_weights) for m in target_valid])
            future_fraction_of_valid = (
                float(wholly_future.sum()) / float(target_valid.sum()) * 100.0
                if target_valid.sum() else np.nan
            )

            summary_rows.append({
                "martian_year": f"MY{year}",
                "dataset_version": source_version,
                "source_file": source_file,
                "metric": "future_only_target_coverage",
                "horizon_sols": h,
                "max_input_age_sols": np.nan,
                "mean_area_coverage_percent": float(np.mean(future_cov)),
                "median_area_coverage_percent": float(np.median(future_cov)),
                "p10_area_coverage_percent": float(np.percentile(future_cov, 10)),
                "p90_area_coverage_percent": float(np.percentile(future_cov, 90)),
                "issue_times_with_any_valid_cells": int(np.sum(wholly_future.reshape(issue_time.size, -1).any(axis=1))),
                "valid_issue_cell_pairs": int(wholly_future.sum()),
                "future_only_fraction_of_target_valid_percent": future_fraction_of_valid,
                "source_global_title": source_title,
            })

            # Intersection: fresh input at issue time AND future-only target label.
            for cap, input_mask in input_fresh_masks.items():
                usable = input_mask & wholly_future
                usable_name = f"usable_pair_mask_h{h}_input_age_{int(cap)}d"
                data_vars[usable_name] = (("issue_time", "latitude", "longitude"), usable.astype(np.uint8))
                usable_cov = np.array([area_coverage(m, lat_weights) for m in usable])
                summary_rows.append({
                    "martian_year": f"MY{year}",
                    "dataset_version": source_version,
                    "source_file": source_file,
                    "metric": "joint_fresh_input_and_future_target_coverage",
                    "horizon_sols": h,
                    "max_input_age_sols": cap,
                    "mean_area_coverage_percent": float(np.mean(usable_cov)),
                    "median_area_coverage_percent": float(np.median(usable_cov)),
                    "p10_area_coverage_percent": float(np.percentile(usable_cov, 10)),
                    "p90_area_coverage_percent": float(np.percentile(usable_cov, 90)),
                    "issue_times_with_any_valid_cells": int(np.sum(usable.reshape(issue_time.size, -1).any(axis=1))),
                    "valid_issue_cell_pairs": int(usable.sum()),
                    "future_only_fraction_of_target_valid_percent": future_fraction_of_valid,
                    "source_global_title": source_title,
                })

            # Store support-start lead diagnostics, not just a Boolean mask.
            data_vars[f"target_support_start_lead_sols_h{h}"] = (
                ("issue_time", "latitude", "longitude"),
                np.where(target_valid, target_support_start - issue_time[:, None, None], np.nan).astype(np.float32),
            )

        out_ds = xr.Dataset(
            data_vars=data_vars,
            coords={
                "issue_time": ("issue_time", issue_time),
                "latitude": ("latitude", lat),
                "longitude": ("longitude", lon),
            },
            attrs={
                "title": f"DUSTWATCH MARS forecast-sample validity masks for MY{year}",
                "source_causal_dataset": source_path.name,
                "source_file": source_file,
                "source_dataset_version": source_version,
                "input_freshness_caps_sols": "1,3,5 (sensitivity analysis; no single cap is declared scientifically canonical)",
                "input_freshness_definition": "0 <= issue_time - latest_input_support_end <= max_input_age_sols",
                "target_validity_definition": "target_nominal_time - target_cdodtw/2 >= issue_time, under centred IWB support assumption",
                "usable_pair_definition": "fresh input mask AND wholly-future target mask at the same issue time and native grid cell",
                "spatial_policy": "Native grid retained; no interpolation, regridding, gap filling, or source modification.",
                "scientific_caveat": "These are retrospective sample masks under the documented centred-IWB-window approximation, not proof of real-time spacecraft downlink availability.",
                "generated_by": Path(__file__).name,
            },
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    encoding: Dict[str, dict] = {}
    for name, var in out_ds.data_vars.items():
        if var.ndim == 3 and var.dtype.kind in "ui":
            encoding[name] = {
                "zlib": True, "complevel": 2, "shuffle": True,
                "dtype": "uint8", "chunksizes": (1, len(lat), len(lon)),
            }
        elif var.ndim == 3 and var.dtype.kind == "f":
            encoding[name] = {
                "zlib": True, "complevel": 3, "shuffle": True,
                "dtype": "float32", "chunksizes": (1, len(lat), len(lon)),
                "_FillValue": np.float32(np.nan),
            }
    try:
        out_ds.to_netcdf(out_path, engine="netcdf4", mode="w", encoding=encoding)
    finally:
        out_ds.close()

    # Read-back verification: dimensions, masks, subset constraints and coverages.
    with xr.open_dataset(out_path, engine="netcdf4") as check:
        expected_sizes = {"issue_time": issue_time.size, "latitude": lat.size, "longitude": lon.size}
        for dim_name, expected_size in expected_sizes.items():
            if check.sizes.get(dim_name) != expected_size:
                raise RuntimeError(
                    f"MY{year}: output dimension {dim_name} is {check.sizes.get(dim_name)}, expected {expected_size}."
                )
        for cap in AGE_CAPS:
            arr = check[f"input_fresh_mask_max_age_{int(cap)}d"].values.astype(bool)
            if np.any(arr & ~input_valid):
                raise RuntimeError(f"MY{year}: fresh input mask is not a subset of input_valid_mask.")
        for h in HORIZONS:
            fut = check[f"target_future_only_mask_h{h}"].values.astype(bool)
            for cap in AGE_CAPS:
                pair = check[f"usable_pair_mask_h{h}_input_age_{int(cap)}d"].values.astype(bool)
                inp = check[f"input_fresh_mask_max_age_{int(cap)}d"].values.astype(bool)
                if np.any(pair & ~inp) or np.any(pair & ~fut):
                    raise RuntimeError(f"MY{year}: joint mask is not a subset of both component masks.")
        for name, var in check.data_vars.items():
            if name.endswith("mask") or "_mask_" in name:
                values = np.asarray(var.values)
                if not np.isin(values, [0, 1]).all():
                    raise RuntimeError(f"MY{year}: non-binary values in mask {name}.")

    print(f"Output read-back validation: PASSED")
    print(f"Saved masks: {out_path}")
    return summary_rows


def main() -> int:
    args = parse_args()
    years = sorted(set(args.years))
    invalid = [y for y in years if y < 24 or y > 33]
    if invalid:
        print(f"ERROR: supported range is MY24-MY33; invalid: {invalid}", file=sys.stderr)
        return 2
    if not args.input_dir.exists():
        print(f"ERROR: causal dataset directory not found: {args.input_dir}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: List[Dict[str, object]] = []
    failures: List[str] = []

    print("=" * 76)
    print("DUSTWATCH MARS — FRESH INPUT / FUTURE TARGET SAMPLE MASK BUILDER")
    print("=" * 76)
    print(f"Input: {args.input_dir.resolve()}")
    print(f"Output: {args.output_dir.resolve()}")
    print(f"Years: {', '.join(f'MY{y}' for y in years)}")
    print("Input age caps: 1, 3, 5 sols (parallel sensitivity cohorts)")
    print("Target rule: target nominal time - target cdodtw/2 >= issue time")
    print("No source files are modified; native grid is preserved.")

    for year in years:
        src = args.input_dir / f"MY{year}_causal_daily.nc"
        if not src.exists():
            failures.append(f"MY{year}: causal file not found: {src}")
            print(f"ERROR: {failures[-1]}")
            continue
        try:
            all_rows.extend(process_year(year, src, args.output_dir, args.overwrite))
        except Exception as exc:
            failures.append(f"MY{year}: {type(exc).__name__}: {exc}")
            print(f"ERROR MY{year}: {type(exc).__name__}: {exc}", file=sys.stderr)

    if all_rows:
        summary_path = args.output_dir / "forecast_sample_mask_summary.csv"
        pd.DataFrame(all_rows).to_csv(summary_path, index=False)
        print("\nSUMMARY CSV:", summary_path.resolve())

    report = {
        "years_requested": [f"MY{y}" for y in years],
        "years_successfully_processed": sorted({r["martian_year"] for r in all_rows}),
        "failures": failures,
        "input_age_caps_sols": list(AGE_CAPS),
        "horizons_sols": list(HORIZONS),
        "method": "Fresh input AND target with centred IWB support entirely after issue time",
        "warning": "Freshness caps are sensitivity settings; model performance must decide whether they are useful.",
    }
    json_path = args.output_dir / "forecast_sample_mask_audit.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("AUDIT JSON:", json_path.resolve())
    print(f"\nSuccessfully processed: {len(report['years_successfully_processed'])}/{len(years)}")
    print(f"Failures: {len(failures)}")
    if failures:
        return 1
    print("STATUS: sample masks created and read-back validated.")
    print("No model training has been performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
