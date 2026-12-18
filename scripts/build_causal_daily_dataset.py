#!/usr/bin/env python3
"""Build leakage-aware daily forecast samples from LMD MY24-MY33 CDOD maps.

This is a *daily-product research baseline*, not a substitute for the missing
MY34-MY36 v2.5.1 sub-daily products. It preserves each year's native grid and
never interpolates, fills missing cells, or edits source NetCDF files.

Temporal rule
-------------
The LMD daily maps use a nominal Time coordinate (fractional sol; .5 is noon).
For the older MY24-MY33 products, cdodtw records the centred IWB window length.
Under that documented centred-window convention, a cell is treated as
conservatively available only after:

    support_end = Time[map] + cdodtw[map, cell] / 2

At each issue time, the script chooses the most recent valid map-cell whose
support_end is no later than the issue time. Future target maps are retained as
retrospective verification labels; their cdodtw is saved so users can quantify
label smoothing. This does NOT make the label an instantaneous truth.

Outputs
-------
data/processed/causal_daily/MYxx_causal_daily.nc
    Per-year, native-grid as-of input snapshots and +1/+3/+5-sol target maps.
data/processed/causal_daily/causal_daily_summary.csv
    Coverage and availability summary by year.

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
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "lmd_all_years"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "causal_daily"
DEFAULT_YEARS = list(range(24, 34))
HORIZONS = (1, 3, 5)
ALLOWED_WINDOWS = np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float32)
TIME_TOL = 1e-7

# Curated, year-level source provenance. Mixed-instrument products do not
# provide a per-grid-cell instrument label in the variables used here.
PROVENANCE: Dict[int, str] = {
    24: "TES; partial year, observations begin near Ls 105 degrees",
    25: "TES",
    26: "TES + THEMIS",
    27: "TES until approximately Ls 80 degrees; THEMIS thereafter",
    28: "THEMIS + MCS; MCS begins near Ls 111 degrees",
    29: "THEMIS + MCS",
    30: "THEMIS + MCS",
    31: "THEMIS + MCS",
    32: "THEMIS + MCS",
    33: "THEMIS + MCS; dataset version 2.1 weighting differs from v2.0",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build causal daily forecast samples from LMD MY24-MY33 maps."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=DEFAULT_YEARS,
        help="Martian years to process as integers, e.g. 24 25 28. Default: 24-33.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing per-year outputs. Without this flag, existing files are skipped.",
    )
    return parser.parse_args()


def locate_file(input_dir: Path, year: int) -> Path:
    matches = sorted(input_dir.glob(f"griddedcdod_MY{year}_v*.nc"))
    if not matches:
        raise FileNotFoundError(
            f"MY{year} file not found in {input_dir}. Expected griddedcdod_MY{year}_v*.nc"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple daily NetCDF files found for MY{year}: "
            + ", ".join(p.name for p in matches)
            + ". Keep one intended version in the input directory or resolve versions explicitly."
        )
    return matches[0]


def validate_time_axis(time_values: np.ndarray, year: int) -> float:
    t = np.asarray(time_values, dtype=np.float64)
    if t.ndim != 1 or t.size < 10:
        raise ValueError(f"MY{year}: Time coordinate must be a 1-D array with at least 10 entries.")
    if not np.all(np.isfinite(t)):
        raise ValueError(f"MY{year}: Time coordinate contains non-finite values.")
    diffs = np.diff(t)
    if np.any(diffs <= 0):
        raise ValueError(f"MY{year}: Time coordinate is not strictly increasing.")
    step = float(np.median(diffs))
    if not np.allclose(diffs, step, atol=1e-5, rtol=0):
        raise ValueError(f"MY{year}: Time coordinate is not uniformly spaced; refusing unsafe index-based horizon construction.")
    if not np.isclose(step, 1.0, atol=1e-5):
        raise ValueError(f"MY{year}: Expected one map per sol (1.0-sol spacing), found {step:.8f}.")
    return step


def valid_cell_mask(cdod: np.ndarray, count: np.ndarray, tw: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(cdod)
        & np.isfinite(count)
        & (count > 0)
        & np.isfinite(tw)
        & (tw > 0)
    )


def validate_windows(tw: np.ndarray, valid: np.ndarray, year: int) -> None:
    vals = np.asarray(tw[valid], dtype=np.float64)
    if vals.size == 0:
        raise ValueError(f"MY{year}: no valid cells with temporal-window metadata.")
    distances = np.min(np.abs(vals[:, None] - ALLOWED_WINDOWS[None, :]), axis=1)
    bad = vals[distances > 1e-4]
    if bad.size:
        examples = np.unique(np.round(bad[:20], 6))
        raise ValueError(
            f"MY{year}: found non-integer/unsupported cdodtw values in MY24-MY33 daily product: {examples}. "
            "This script intentionally does not apply the MY34-MY36 fractional daily-window interpretation."
        )


def latitude_area_weights(lat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return latitude sort order and spherical latitude-band weights.

    Longitude width is constant within each file and cancels in coverage ratios.
    We still validate a regular global longitude grid separately.
    """
    lat = np.asarray(lat, dtype=np.float64)
    order = np.argsort(lat)
    lat_sorted = lat[order]
    if lat_sorted.size < 2 or np.any(np.diff(lat_sorted) <= 0):
        raise ValueError("Latitude coordinate must contain unique, ordered grid centres.")
    mid = 0.5 * (lat_sorted[:-1] + lat_sorted[1:])
    edges = np.empty(lat_sorted.size + 1, dtype=np.float64)
    edges[1:-1] = mid
    edges[0] = max(-90.0, lat_sorted[0] - 0.5 * (lat_sorted[1] - lat_sorted[0]))
    edges[-1] = min(90.0, lat_sorted[-1] + 0.5 * (lat_sorted[-1] - lat_sorted[-2]))
    edges = np.clip(edges, -90.0, 90.0)
    weights = np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1]))
    if np.any(weights <= 0):
        raise ValueError("Computed non-positive spherical latitude-band area.")
    return order, weights.astype(np.float64)


def validate_longitude(longitude: np.ndarray, year: int) -> Tuple[np.ndarray, float]:
    lon = np.asarray(longitude, dtype=np.float64)
    if lon.ndim != 1 or lon.size < 2:
        raise ValueError(f"MY{year}: invalid longitude coordinate.")
    order = np.argsort(lon)
    sorted_lon = lon[order]
    diffs = np.diff(sorted_lon)
    spacing = float(np.median(diffs))
    if not np.allclose(diffs, spacing, atol=1e-5, rtol=0):
        raise ValueError(f"MY{year}: longitude grid is not regular.")
    if not np.isclose(spacing * lon.size, 360.0, atol=1e-4):
        raise ValueError(f"MY{year}: longitude grid does not cover a full 360 degrees.")
    return order, spacing


def area_coverage(mask: np.ndarray, lat_weights: np.ndarray) -> float:
    """Spherical area-weighted coverage (%); mask shape is (lat, lon)."""
    total = float(np.sum(lat_weights) * mask.shape[1])
    if total <= 0:
        return float("nan")
    observed = float(np.sum(mask * lat_weights[:, None]))
    return 100.0 * observed / total


def build_asof_snapshots(
    times: np.ndarray,
    cdod: np.ndarray,
    unc: np.ndarray,
    rel: np.ndarray,
    count: np.ndarray,
    tw: np.ndarray,
    valid: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Build per-cell latest-observation snapshots available at each issue time.

    For one-sol cadence and max IWB window 7 sols, only the four most recent
    map rows can become newly available at a given issue time. Older rows have
    already been considered and are retained in the current state.
    """
    nt, nlat, nlon = cdod.shape
    shape3 = (nt, nlat, nlon)

    out_cdod = np.full(shape3, np.nan, dtype=np.float32)
    out_unc = np.full(shape3, np.nan, dtype=np.float32)
    out_rel = np.full(shape3, np.nan, dtype=np.float32)
    out_count = np.full(shape3, np.nan, dtype=np.float32)
    out_tw = np.full(shape3, np.nan, dtype=np.float32)
    out_age_nominal = np.full(shape3, np.nan, dtype=np.float32)
    out_age_support = np.full(shape3, np.nan, dtype=np.float32)
    out_mask = np.zeros(shape3, dtype=np.uint8)

    state_cdod = np.full((nlat, nlon), np.nan, dtype=np.float32)
    state_unc = np.full((nlat, nlon), np.nan, dtype=np.float32)
    state_rel = np.full((nlat, nlon), np.nan, dtype=np.float32)
    state_count = np.full((nlat, nlon), np.nan, dtype=np.float32)
    state_tw = np.full((nlat, nlon), np.nan, dtype=np.float32)
    state_source_time = np.full((nlat, nlon), np.nan, dtype=np.float64)
    state_source_index = np.full((nlat, nlon), -1, dtype=np.int32)
    state_support_end = np.full((nlat, nlon), np.nan, dtype=np.float64)

    max_half_window = 3.5
    for issue_idx, issue_time in enumerate(times):
        # With 1-sol map cadence and max half-window 3.5 sols, rows older
        # than issue_idx-4 were already available at the previous issue time.
        first_candidate = max(0, issue_idx - 4)
        for src_idx in range(first_candidate, issue_idx):
            support_end = times[src_idx] + 0.5 * tw[src_idx]
            available = valid[src_idx] & (support_end <= issue_time + TIME_TOL)
            newer = available & (src_idx > state_source_index)
            if not np.any(newer):
                continue
            state_cdod[newer] = cdod[src_idx][newer]
            state_unc[newer] = unc[src_idx][newer]
            state_rel[newer] = rel[src_idx][newer]
            state_count[newer] = count[src_idx][newer]
            state_tw[newer] = tw[src_idx][newer]
            state_source_time[newer] = times[src_idx]
            state_source_index[newer] = src_idx
            state_support_end[newer] = support_end[newer]

        has_input = state_source_index >= 0
        out_cdod[issue_idx] = state_cdod
        out_unc[issue_idx] = state_unc
        out_rel[issue_idx] = state_rel
        out_count[issue_idx] = state_count
        out_tw[issue_idx] = state_tw
        out_mask[issue_idx] = has_input.astype(np.uint8)
        out_age_nominal[issue_idx][has_input] = (
            issue_time - state_source_time[has_input]
        ).astype(np.float32)
        out_age_support[issue_idx][has_input] = (
            issue_time - state_support_end[has_input]
        ).astype(np.float32)

    if np.any(out_age_support[np.isfinite(out_age_support)] < -1e-5):
        raise RuntimeError("Causality validation failed: an input support endpoint is after its issue time.")

    return {
        "input_cdod610_asof": out_cdod,
        "input_cdod610_uncertainty_asof": out_unc,
        "input_cdod_reliability_asof": out_rel,
        "input_cdod_observation_count_asof": out_count,
        "input_cdodtw_sols_asof": out_tw,
        "input_age_since_source_nominal_sols": out_age_nominal,
        "input_age_since_latest_support_sols": out_age_support,
        "input_valid_mask": out_mask,
    }


def build_target_arrays(
    cdod: np.ndarray,
    count: np.ndarray,
    tw: np.ndarray,
    unc: np.ndarray,
    valid: np.ndarray,
    ntime: int,
    horizons: Tuple[int, ...],
) -> Dict[str, np.ndarray]:
    nlat, nlon = cdod.shape[1:]
    out: Dict[str, np.ndarray] = {}
    for h in horizons:
        values = np.full((ntime, nlat, nlon), np.nan, dtype=np.float32)
        windows = np.full((ntime, nlat, nlon), np.nan, dtype=np.float32)
        uncertainties = np.full((ntime, nlat, nlon), np.nan, dtype=np.float32)
        masks = np.zeros((ntime, nlat, nlon), dtype=np.uint8)
        for i in range(ntime):
            j = i + h
            if j >= ntime:
                continue
            m = valid[j]
            values[i][m] = cdod[j][m]
            windows[i][m] = tw[j][m]
            uncertainties[i][m] = unc[j][m]
            masks[i] = m.astype(np.uint8)
        out[f"target_cdod610_h{h}"] = values
        out[f"target_cdod610_uncertainty_h{h}"] = uncertainties
        out[f"target_cdodtw_sols_h{h}"] = windows
        out[f"target_valid_mask_h{h}"] = masks
    return out


def summarize_year(
    year: int,
    times: np.ndarray,
    issue_soy: np.ndarray,
    issue_ls: np.ndarray,
    input_mask: np.ndarray,
    input_age: np.ndarray,
    target_arrays: Dict[str, np.ndarray],
    lat_weights: np.ndarray,
) -> Dict[str, object]:
    input_cov = np.array([area_coverage(m.astype(bool), lat_weights) for m in input_mask])
    ages = input_age[np.isfinite(input_age)]
    row: Dict[str, object] = {
        "martian_year": f"MY{year}",
        "source_instruments": PROVENANCE.get(year, "See source title; not curated"),
        "issue_count": int(len(times)),
        "issue_times_with_any_input": int(np.sum(input_mask.reshape(len(times), -1).any(axis=1))),
        "mean_input_area_coverage_percent": float(np.nanmean(input_cov)),
        "median_input_area_coverage_percent": float(np.nanmedian(input_cov)),
        "minimum_input_area_coverage_percent": float(np.nanmin(input_cov)),
        "maximum_input_area_coverage_percent": float(np.nanmax(input_cov)),
        "median_input_nominal_age_sols": float(np.nanmedian(ages)) if ages.size else np.nan,
        "median_input_support_age_sols": float(np.nanmedian(input_age)) if np.isfinite(input_age).any() else np.nan,
    }
    for h in HORIZONS:
        mask = target_arrays[f"target_valid_mask_h{h}"].astype(bool)
        target_cov = np.array([area_coverage(m, lat_weights) for m in mask])
        row[f"mean_target_h{h}_area_coverage_percent"] = float(np.nanmean(target_cov))
        row[f"issue_times_with_any_target_h{h}"] = int(np.sum(mask.reshape(len(times), -1).any(axis=1)))
    return row


def process_year(year: int, input_path: Path, output_dir: Path, overwrite: bool) -> Dict[str, object]:
    output_path = output_dir / f"MY{year}_causal_daily.nc"
    if output_path.exists() and not overwrite:
        print(f"SKIP MY{year}: output already exists ({output_path.name}); use --overwrite to rebuild.")
        # Do not silently fabricate a summary from an old file; read the stored audit attrs.
        with xr.open_dataset(output_path) as old:
            return {
                "martian_year": f"MY{year}",
                "status": "existing_output_skipped",
                "output_file": output_path.name,
                "mean_input_area_coverage_percent": old.attrs.get("mean_input_area_coverage_percent", np.nan),
            }

    print("\n" + "=" * 78)
    print(f"BUILDING CAUSAL DAILY DATASET — MY{year}")
    print("=" * 78)
    print(f"Source: {input_path.name}")

    with xr.open_dataset(input_path, decode_times=False) as ds:
        required = ["cdod610", "cdodnum", "cdodtw", "SOY", "Ls", "Time", "latitude", "longitude"]
        missing = [name for name in required if name not in ds.variables and name not in ds.coords]
        if missing:
            raise ValueError(f"MY{year}: missing required variables/coordinates: {missing}")

        for name in ("cdod610", "cdodnum", "cdodtw"):
            if ds[name].dims != ("Time", "latitude", "longitude"):
                raise ValueError(f"MY{year}: {name} dimensions {ds[name].dims} are not ('Time','latitude','longitude').")

        cdod = np.asarray(ds["cdod610"].values, dtype=np.float32)
        count = np.asarray(ds["cdodnum"].values, dtype=np.float32)
        tw = np.asarray(ds["cdodtw"].values, dtype=np.float32)
        unc = np.asarray(ds["cdod610unc"].values, dtype=np.float32) if "cdod610unc" in ds.variables else np.full_like(cdod, np.nan)
        rel = np.asarray(ds["cdodrel"].values, dtype=np.float32) if "cdodrel" in ds.variables else np.full_like(cdod, np.nan)
        times = np.asarray(ds["Time"].values, dtype=np.float64)
        soy = np.asarray(ds["SOY"].values, dtype=np.float64)
        ls = np.asarray(ds["Ls"].values, dtype=np.float64)
        lat = np.asarray(ds["latitude"].values, dtype=np.float64)
        lon = np.asarray(ds["longitude"].values, dtype=np.float64)
        title = str(ds.attrs.get("title", ""))
        version = str(ds.attrs.get("version", "unknown"))
        creation_date = str(ds.attrs.get("creation_date", "unknown"))
        cdod_units = str(ds["cdod610"].attrs.get("units", "unknown"))

    if cdod.ndim != 3:
        raise ValueError(f"MY{year}: cdod610 must be 3-D; got {cdod.shape}.")
    if cdod.shape != count.shape or cdod.shape != tw.shape:
        raise ValueError(f"MY{year}: CDOD/count/cdodtw shapes do not match.")
    if cdod.shape[0] != len(times) or len(times) != len(soy) or len(times) != len(ls):
        raise ValueError(f"MY{year}: temporal variable lengths do not match Time dimension.")

    time_step = validate_time_axis(times, year)
    lat_order, lat_weights = latitude_area_weights(lat)
    lon_order, lon_spacing = validate_longitude(lon, year)

    # Sort coordinates and all gridded arrays into ascending lat/lon order.
    lat = lat[lat_order]
    lon = lon[lon_order]
    cdod = cdod[:, lat_order, :][:, :, lon_order]
    count = count[:, lat_order, :][:, :, lon_order]
    tw = tw[:, lat_order, :][:, :, lon_order]
    unc = unc[:, lat_order, :][:, :, lon_order]
    rel = rel[:, lat_order, :][:, :, lon_order]

    valid = valid_cell_mask(cdod, count, tw)
    validate_windows(tw, valid, year)

    max_window = float(np.nanmax(tw[valid]))
    if not np.isclose(max_window, 7.0, atol=1e-4):
        raise ValueError(f"MY{year}: expected maximum IWB window of 7 sols, found {max_window}.")

    print(f"Version: {version} | Dimensions: {cdod.shape}")
    print(f"Native grid: {len(lat)} latitude x {len(lon)} longitude")
    print(f"Time coordinate: {times[0]:.3f} to {times[-1]:.3f} sols; step={time_step:.3f}")
    print(f"cdod610 units: {cdod_units}")
    print(f"Valid CDOD cells: {valid.sum():,} / {valid.size:,} ({100*valid.mean():.2f}%)")
    print(f"Valid cdodtw values: {np.unique(np.round(tw[valid], 6))}")
    print("Causality rule: source Time + cdodtw/2 <= issue Time")

    asof = build_asof_snapshots(times, cdod, unc, rel, count, tw, valid)
    targets = build_target_arrays(cdod, count, tw, unc, valid, len(times), HORIZONS)

    input_mask = asof["input_valid_mask"].astype(bool)
    input_age_support = asof["input_age_since_latest_support_sols"]
    # Validate masks and support endpoints at every issue time.
    for i, issue_time in enumerate(times):
        m = input_mask[i]
        if m.any():
            inferred_support_end = issue_time - input_age_support[i][m]
            if np.any(inferred_support_end > issue_time + 1e-5):
                raise RuntimeError(f"MY{year}: temporal leakage detected at issue index {i}.")

    data_vars = {}
    for name, arr in asof.items():
        data_vars[name] = (("issue_time", "latitude", "longitude"), arr)
    for name, arr in targets.items():
        data_vars[name] = (("issue_time", "latitude", "longitude"), arr)

    for h in HORIZONS:
        target_times = np.full(len(times), np.nan, dtype=np.float64)
        target_ls = np.full(len(times), np.nan, dtype=np.float64)
        for i in range(len(times)):
            j = i + h
            if j < len(times):
                target_times[i] = times[j]
                target_ls[i] = ls[j]
        data_vars[f"target_nominal_time_h{h}"] = (("issue_time",), target_times)
        data_vars[f"target_solar_longitude_h{h}"] = (("issue_time",), target_ls)

    ds_out = xr.Dataset(
        data_vars=data_vars,
        coords={
            "issue_time": ("issue_time", times),
            "issue_soy": ("issue_time", soy),
            "issue_solar_longitude": ("issue_time", ls),
            "latitude": ("latitude", lat),
            "longitude": ("longitude", lon),
        },
        attrs={
            "title": f"DUSTWATCH MARS causal daily research samples for MY{year}",
            "source_file": input_path.name,
            "source_dataset_version": version,
            "source_creation_date": creation_date,
            "source_instruments_year_level": PROVENANCE.get(year, "See source metadata"),
            "source_global_title": title,
            "primary_target_variable": "cdod610",
            "primary_target_units": cdod_units,
            "issue_time_definition": "The LMD Time coordinate (fractional sol; .5 corresponds to noon MUT according to source coordinate metadata).",
            "input_availability_rule": "Per cell, use the most recent valid map cell for which nominal Time + cdodtw/2 <= issue_time.",
            "temporal_assumption": "cdodtw is interpreted as a centred IWB window length for MY24-MY33; support end is conservatively estimated as nominal Time + cdodtw/2.",
            "forecast_targets": "Future daily CDOD map products at nominal issue_time + 1, +3, and +5 sols.",
            "label_caveat": "Targets are retrospective IWB map estimates and may be temporally smoothed. target_cdodtw_sols_h* is retained; targets are not instantaneous ground truth.",
            "spatial_processing": "Native source grid retained; no regridding, interpolation, gap filling, or spatial smoothing.",
            "missing_data_policy": "Missing source and target cells remain missing; explicit uint8 validity masks are included.",
            "instrument_caveat": "Instrument provenance is year-level only; this product does not identify the instrument contributing to each grid cell.",
            "generated_by": Path(__file__).name,
        },
    )

    # Coverage summary. Latitude weights are spherical; longitude widths are
    # uniform and cancel in the normalized area fraction.
    input_coverage = np.array([area_coverage(m, lat_weights) for m in input_mask])
    row: Dict[str, object] = {
        "martian_year": f"MY{year}",
        "source_file": input_path.name,
        "dataset_version": version,
        "source_instruments_year_level": PROVENANCE.get(year, "See source metadata"),
        "time_steps": int(len(times)),
        "native_latitude_count": int(len(lat)),
        "native_longitude_count": int(len(lon)),
        "longitude_spacing_deg": lon_spacing,
        "valid_source_grid_time_percent": 100.0 * float(valid.mean()),
        "mean_input_area_coverage_percent": float(np.nanmean(input_coverage)),
        "median_input_area_coverage_percent": float(np.nanmedian(input_coverage)),
        "minimum_input_area_coverage_percent": float(np.nanmin(input_coverage)),
        "maximum_input_area_coverage_percent": float(np.nanmax(input_coverage)),
        "median_input_nominal_age_sols": float(np.nanmedian(asof["input_age_since_source_nominal_sols"])),
        "median_input_support_age_sols": float(np.nanmedian(input_age_support)),
    }

    for h in HORIZONS:
        tmask = targets[f"target_valid_mask_h{h}"].astype(bool)
        target_cov = np.array([area_coverage(m, lat_weights) for m in tmask])
        row[f"mean_target_h{h}_area_coverage_percent"] = float(np.nanmean(target_cov))
        row[f"median_target_h{h}_area_coverage_percent"] = float(np.nanmedian(target_cov))
        row[f"issue_times_with_any_target_h{h}"] = int(np.sum(tmask.reshape(len(times), -1).any(axis=1)))

    # Store key summary values as NetCDF attributes for auditability.
    ds_out.attrs["mean_input_area_coverage_percent"] = row["mean_input_area_coverage_percent"]
    ds_out.attrs["median_input_area_coverage_percent"] = row["median_input_area_coverage_percent"]
    ds_out.attrs["median_input_support_age_sols"] = row["median_input_support_age_sols"]

    encoding = {}
    for name, var in ds_out.data_vars.items():
        if var.ndim == 3 and var.dtype.kind == "f":
            encoding[name] = {
                "zlib": True,
                "complevel": 4,
                "shuffle": True,
                "dtype": "float32",
                "chunksizes": (1, len(lat), len(lon)),
                "_FillValue": np.float32(np.nan),
            }
        elif var.ndim == 3 and var.dtype.kind in "iu":
            encoding[name] = {
                "zlib": True,
                "complevel": 2,
                "shuffle": True,
                "dtype": "uint8",
                "chunksizes": (1, len(lat), len(lon)),
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ds_out.to_netcdf(output_path, engine="netcdf4", mode="w", encoding=encoding)
    finally:
        ds_out.close()

    # Re-open the written file and verify essential dimensions, variables, and causality.
    with xr.open_dataset(output_path, engine="netcdf4") as check:
        expected_dims = {
            "issue_time": len(times),
            "latitude": len(lat),
            "longitude": len(lon),
        }
        for dim_name, expected_size in expected_dims.items():
            if check.sizes.get(dim_name) != expected_size:
                raise RuntimeError(
                    f"MY{year}: output dimension {dim_name} is {check.sizes.get(dim_name)}, expected {expected_size}."
                )
        essential = [
            "input_cdod610_asof",
            "input_valid_mask",
            "input_age_since_latest_support_sols",
            "target_cdod610_h1",
            "target_cdod610_h3",
            "target_cdod610_h5",
        ]
        missing_output = [name for name in essential if name not in check.variables]
        if missing_output:
            raise RuntimeError(f"MY{year}: output verification failed; missing variables: {missing_output}")
        check_age = check["input_age_since_latest_support_sols"].values
        finite_age = check_age[np.isfinite(check_age)]
        if finite_age.size and np.min(finite_age) < -1e-5:
            raise RuntimeError(f"MY{year}: output read-back found future-supported input values.")

    print(f"Output read-back validation: PASSED")
    print(f"Mean as-of input area coverage: {row['mean_input_area_coverage_percent']:.2f}%")
    print(f"Median age since latest input support endpoint: {row['median_input_support_age_sols']:.3f} sols")
    for h in HORIZONS:
        print(f"Mean target +{h}-sol area coverage: {row[f'mean_target_h{h}_area_coverage_percent']:.2f}%")
    print(f"Saved: {output_path}")
    return row


def main() -> int:
    args = parse_args()
    years = sorted(set(args.years))
    invalid_years = [y for y in years if y < 24 or y > 33]
    if invalid_years:
        print(f"ERROR: This first causal daily builder supports MY24-MY33 only. Invalid years: {invalid_years}", file=sys.stderr)
        return 2

    if not args.input_dir.exists():
        print(f"ERROR: Input directory not found: {args.input_dir}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("DUSTWATCH MARS — CAUSAL DAILY DATASET BUILDER")
    print("=" * 78)
    print(f"Input directory: {args.input_dir.resolve()}")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Martian years: {', '.join(f'MY{y}' for y in years)}")
    print("Horizon targets: +1, +3, +5 sols from issue Time")
    print("Spatial policy: native grids preserved; no regridding/interpolation")
    print("Temporal policy: per-cell support_end = Time + cdodtw/2")

    rows: List[Dict[str, object]] = []
    failures: List[str] = []

    for year in years:
        try:
            input_path = locate_file(args.input_dir, year)
            row = process_year(year, input_path, args.output_dir, args.overwrite)
            rows.append(row)
        except Exception as exc:
            failures.append(f"MY{year}: {type(exc).__name__}: {exc}")
            print(f"\nERROR MY{year}: {type(exc).__name__}: {exc}", file=sys.stderr)

    if rows:
        summary_path = args.output_dir / "causal_daily_summary.csv"
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        provenance_path = args.output_dir / "provenance_register.json"
        provenance_payload = {
            f"MY{y}": {
                "source_instruments_year_level": PROVENANCE.get(y, "See source metadata"),
                "temporal_policy": "Per-cell centred-window support end estimated as Time + cdodtw/2",
                "source_grid_preserved": True,
            }
            for y in years
        }
        provenance_path.write_text(json.dumps(provenance_payload, indent=2), encoding="utf-8")
        print("\n" + "=" * 78)
        print("CAUSAL DAILY DATASET BUILD SUMMARY")
        print("=" * 78)
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"\nSummary CSV: {summary_path}")
        print(f"Provenance JSON: {provenance_path}")

    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(" - " + failure)
        return 1

    print("\nSTATUS: requested years processed or existing outputs explicitly skipped.")
    print("IMPORTANT: these are leakage-controlled samples for the documented IWB support assumption,")
    print("not proof that the underlying orbital retrieval stream was operationally available in real time.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
