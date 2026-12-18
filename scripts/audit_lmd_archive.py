#!/usr/bin/env python3
"""DUSTWATCH MARS — Full LMD multi-year CDOD archive audit.

Audits the 13 observation-only NetCDF products MY24–MY36 without
interpolating, regridding, filtering, or modifying source files.

Outputs (under data/processed/archive_audit/):
  archive_inventory.csv       One row per Martian year/file.
  variable_inventory.csv      One row per variable per file.
  daily_coverage.csv          One row per sol per file.
  audit_findings.json         Machine-readable audit findings.
  audit_report.txt            Human-readable summary.

Coverage is computed from spherical latitude/longitude cell areas derived
from the coordinate centers. For each day, it is the area with finite
cdod610 and finite cdodnum > 0 divided by the represented grid-domain area.
It is NOT a claim that a cell has been directly observed continuously.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = PROJECT_ROOT / "data" / "raw" / "lmd_all_years"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "archive_audit"

EXPECTED_YEARS = list(range(24, 37))
FILE_PATTERN = re.compile(
    r"^griddedcdod_MY(?P<year>\d+)_v(?P<version>\d+-\d+)\.nc$",
    re.IGNORECASE,
)

CORE_VARIABLES = ("cdod610", "cdodnum", "SOY", "Ls")
OPTIONAL_QUALITY_VARIABLES = (
    "cdod610unc",
    "cdod610rmsd",
    "cdod610crmsd",
    "cdodrel",
    "cdodtw",
    "cdodtot",
    "cdodtotunc",
)

EXPECTED_CDOD_UNITS = {"Pa/Pa", "1"}
DIMENSION_ORDER = ("Time", "latitude", "longitude")


@dataclass
class GridGeometry:
    latitude_spacing_median_deg: float
    latitude_spacing_min_deg: float
    latitude_spacing_max_deg: float
    longitude_spacing_median_deg: float
    longitude_spacing_min_deg: float
    longitude_spacing_max_deg: float
    represented_domain_percent_of_sphere: float
    latitude_edges_reach_both_poles: bool
    longitude_grid_approximately_regular: bool
    cell_area_min_sr: float
    cell_area_max_sr: float
    total_grid_area_sr: float


def safe_float(value: Any) -> float | None:
    """Convert scalar values to JSON/CSV-safe floats."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def attr_text(attrs: dict[str, Any], key: str, default: str = "") -> str:
    value = attrs.get(key, default)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def coordinate_spacing(values: np.ndarray) -> tuple[float, float, float]:
    """Return median/min/max positive spacing for a 1-D coordinate."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Coordinate must be one-dimensional with >= 2 values")
    ordered = np.sort(values)
    diffs = np.diff(ordered)
    if not np.all(np.isfinite(diffs)) or np.any(diffs <= 0):
        raise ValueError("Coordinate contains duplicate or invalid centers")
    return float(np.median(diffs)), float(np.min(diffs)), float(np.max(diffs))


def spherical_cell_areas(
    latitude: np.ndarray,
    longitude: np.ndarray,
) -> tuple[np.ndarray, GridGeometry]:
    """Calculate rectilinear spherical cell areas from coordinate centers.

    Area on a unit sphere is dlon * (sin(lat_north)-sin(lat_south)).
    Coordinates may be ascending or descending. Longitude is treated as
    cyclic, as required for a global longitude grid.
    """
    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)

    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("Latitude and longitude must be 1-D coordinates")
    if lat.size < 2 or lon.size < 2:
        raise ValueError("At least two latitude and longitude centers are required")
    if not np.all(np.isfinite(lat)) or not np.all(np.isfinite(lon)):
        raise ValueError("Latitude/longitude contains non-finite values")
    if np.any((lat < -90.0) | (lat > 90.0)):
        raise ValueError("Latitude centers must be between -90 and 90 degrees")

    # Latitude bounds: midpoints between centers, extrapolated at outer edges,
    # then clipped to the physical poles. Map row weights back to source order.
    lat_order = np.argsort(lat)
    lat_sorted = lat[lat_order]
    lat_diffs = np.diff(lat_sorted)
    if np.any(lat_diffs <= 0):
        raise ValueError("Duplicate latitude centers detected")

    lat_edges = np.empty(lat_sorted.size + 1, dtype=float)
    lat_edges[1:-1] = 0.5 * (lat_sorted[:-1] + lat_sorted[1:])
    lat_edges[0] = lat_sorted[0] - 0.5 * lat_diffs[0]
    lat_edges[-1] = lat_sorted[-1] + 0.5 * lat_diffs[-1]
    lat_edges = np.clip(lat_edges, -90.0, 90.0)

    lat_band_area_sorted = (
        np.sin(np.deg2rad(lat_edges[1:]))
        - np.sin(np.deg2rad(lat_edges[:-1]))
    )
    if np.any(lat_band_area_sorted <= 0):
        raise ValueError("Latitude cell bounds produce non-positive areas")

    lat_band_area = np.empty_like(lat_band_area_sorted)
    lat_band_area[lat_order] = lat_band_area_sorted

    # Longitude bounds: use cyclic center-to-center gaps so that the first
    # and last longitude cells wrap across 0/360 degrees.
    lon_mod = np.mod(lon, 360.0)
    lon_order = np.argsort(lon_mod)
    lon_sorted = lon_mod[lon_order]
    if np.any(np.diff(lon_sorted) <= 1e-10):
        raise ValueError("Duplicate longitude centers modulo 360 degrees")

    cyclic_centers = np.concatenate((lon_sorted, [lon_sorted[0] + 360.0]))
    gaps = np.diff(cyclic_centers)
    if np.any(gaps <= 0):
        raise ValueError("Longitude cyclic gaps are not positive")

    previous_gaps = np.roll(gaps, 1)
    lon_width_sorted = 0.5 * (previous_gaps + gaps)
    if np.any(lon_width_sorted <= 0):
        raise ValueError("Longitude cell widths must be positive")

    lon_width = np.empty_like(lon_width_sorted)
    lon_width[lon_order] = lon_width_sorted

    # Steradians on the unit sphere; scale is unnecessary for percentages.
    areas = lat_band_area[:, None] * np.deg2rad(lon_width)[None, :]
    total_area = float(np.sum(areas))
    full_sphere = 4.0 * math.pi
    domain_percent = 100.0 * total_area / full_sphere

    lat_spacing = coordinate_spacing(lat)
    lon_spacing = (
        float(np.median(gaps)),
        float(np.min(gaps)),
        float(np.max(gaps)),
    )
    longitude_regular = bool(
        np.max(np.abs(gaps - np.median(gaps)))
        <= max(1e-6, 1e-3 * float(np.median(gaps)))
    )

    geometry = GridGeometry(
        latitude_spacing_median_deg=lat_spacing[0],
        latitude_spacing_min_deg=lat_spacing[1],
        latitude_spacing_max_deg=lat_spacing[2],
        longitude_spacing_median_deg=lon_spacing[0],
        longitude_spacing_min_deg=lon_spacing[1],
        longitude_spacing_max_deg=lon_spacing[2],
        represented_domain_percent_of_sphere=domain_percent,
        latitude_edges_reach_both_poles=bool(
            abs(lat_edges[0] + 90.0) < 1e-8
            and abs(lat_edges[-1] - 90.0) < 1e-8
        ),
        longitude_grid_approximately_regular=longitude_regular,
        cell_area_min_sr=float(np.min(areas)),
        cell_area_max_sr=float(np.max(areas)),
        total_grid_area_sr=total_area,
    )

    if not math.isfinite(domain_percent) or domain_percent <= 0 or domain_percent > 100.0001:
        raise ValueError(
            f"Represented grid-domain area is physically invalid: {domain_percent:.6f}%"
        )

    return areas, geometry


def identify_instruments(title: str) -> list[str]:
    text = title.lower()
    instruments: list[str] = []
    if "thermal emission spectrometer" in text or re.search(r"\btes\b", text):
        instruments.append("TES")
    if "thermal emission imaging system" in text or re.search(r"\bthemis\b", text):
        instruments.append("THEMIS")
    if "mars climate sounder" in text or re.search(r"\bmcs\b", text):
        instruments.append("MCS")
    return instruments


def describe_temporal_product(title: str, version: str, year: int) -> str:
    text = title.lower()
    if "diurnal average" in text or "diurnal averages" in text:
        return "Daily product explicitly described as diurnal average"
    if year >= 34 and version.startswith("2-5"):
        return "MY34+ v2.5 daily product; verify version-specific metadata"
    return "Daily observation-only product; inspect title/methodology for exact sampling"


def get_3d_values(ds: xr.Dataset, name: str) -> np.ndarray | None:
    if name not in ds.variables:
        return None
    da = ds[name]
    if set(DIMENSION_ORDER).issubset(set(da.dims)) and len(da.dims) == 3:
        return da.transpose(*DIMENSION_ORDER).values.astype(float)
    return None


def finite_stats(values: np.ndarray | None, mask: np.ndarray | None = None) -> dict[str, float | int | None]:
    if values is None:
        return {"n": 0, "median": None, "p90": None, "minimum": None, "maximum": None}
    arr = np.asarray(values, dtype=float)
    if mask is not None:
        arr = arr[np.asarray(mask, dtype=bool)]
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "median": None, "p90": None, "minimum": None, "maximum": None}
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "minimum": float(np.min(arr)),
        "maximum": float(np.max(arr)),
    }


def audit_one_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    match = FILE_PATTERN.match(path.name)
    if not match:
        raise ValueError(f"Filename does not match expected pattern: {path.name}")

    year = int(match.group("year"))
    filename_version = match.group("version")
    findings: list[str] = []
    daily_rows: list[dict[str, Any]] = []
    variable_rows: list[dict[str, Any]] = []

    with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as ds:
        missing_core = [name for name in CORE_VARIABLES if name not in ds.variables]
        for coordinate in ("latitude", "longitude"):
            if coordinate not in ds.variables:
                missing_core.append(coordinate)
        if missing_core:
            raise ValueError(f"Missing required variables/coordinates: {missing_core}")

        for dim in DIMENSION_ORDER:
            if dim not in ds.sizes:
                raise ValueError(f"Required dimension missing: {dim}")

        lat = ds["latitude"].values.astype(float)
        lon = ds["longitude"].values.astype(float)
        soy = ds["SOY"].values.astype(float)
        solar_longitude = ds["Ls"].values.astype(float)

        time_count = int(ds.sizes["Time"])
        nlat = int(ds.sizes["latitude"])
        nlon = int(ds.sizes["longitude"])

        if lat.size != nlat or lon.size != nlon:
            raise ValueError("Coordinate lengths do not match dimension sizes")
        if soy.ndim != 1 or soy.size != time_count:
            raise ValueError("SOY must be one-dimensional with length Time")
        if solar_longitude.ndim != 1 or solar_longitude.size != time_count:
            raise ValueError("Ls must be one-dimensional with length Time")

        area, geom = spherical_cell_areas(lat, lon)
        represented_area = float(area.sum())
        domain_fraction = geom.represented_domain_percent_of_sphere

        cdod = get_3d_values(ds, "cdod610")
        count = get_3d_values(ds, "cdodnum")
        if cdod is None or count is None:
            raise ValueError("cdod610 and cdodnum must have (Time, latitude, longitude) dimensions")
        if cdod.shape != (time_count, nlat, nlon) or count.shape != cdod.shape:
            raise ValueError("Core data array shapes do not match dataset dimensions")

        # Primary observation mask: finite CDOD and finite positive observation count.
        # No reliability/uncertainty cut-off is imposed by this descriptive audit.
        valid = np.isfinite(cdod) & np.isfinite(count) & (count > 0)
        valid_grid_time_percent = 100.0 * float(valid.sum()) / float(valid.size)

        daily_area = np.sum(valid * area[None, :, :], axis=(1, 2))
        daily_coverage = 100.0 * daily_area / represented_area
        if not np.all(np.isfinite(daily_coverage)):
            raise ValueError("Daily coverage contains non-finite values")
        if np.any(daily_coverage < -1e-8) or np.any(daily_coverage > 100.0 + 1e-8):
            raise ValueError("Daily coverage outside [0, 100]%; area calculation failed")
        daily_coverage = np.clip(daily_coverage, 0.0, 100.0)

        mean_daily_coverage = float(np.mean(daily_coverage))
        median_daily_coverage = float(np.median(daily_coverage))
        weighted_overall_coverage = 100.0 * float(daily_area.sum()) / (time_count * represented_area)
        if abs(mean_daily_coverage - weighted_overall_coverage) > 1e-8:
            raise AssertionError("Mean daily coverage and pooled coverage disagree")

        # Auxiliary quality variables are summarized only; never used to filter.
        arrays = {name: get_3d_values(ds, name) for name in OPTIONAL_QUALITY_VARIABLES}
        unc = arrays.get("cdod610unc")
        rel = arrays.get("cdodrel")
        tw = arrays.get("cdodtw")

        unc_mask = valid & np.isfinite(unc) if unc is not None else None
        rel_mask = valid & np.isfinite(rel) if rel is not None else None
        count_mask = valid & np.isfinite(count)
        tw_mask = valid & np.isfinite(tw) if tw is not None else None

        cdod_stats = finite_stats(cdod, valid)
        unc_stats = finite_stats(unc, unc_mask)
        rel_stats = finite_stats(rel, rel_mask)
        count_stats = finite_stats(count, count_mask)
        tw_stats = finite_stats(tw, tw_mask)

        negative_cdod = int(np.sum(valid & (cdod < 0)))
        negative_unc = int(np.sum(valid & np.isfinite(unc) & (unc < 0))) if unc is not None else 0
        negative_count = int(np.sum(np.isfinite(count) & (count < 0)))
        negative_tw = int(np.sum(valid & np.isfinite(tw) & (tw < 0))) if tw is not None else 0
        reliability_outside = int(
            np.sum(valid & np.isfinite(rel) & ((rel < 0) | (rel > 1)))
        ) if rel is not None else 0

        title = attr_text(ds.attrs, "title")
        dataset_version = attr_text(ds.attrs, "version", filename_version)
        creation_date = attr_text(ds.attrs, "creation_date")
        instruments = identify_instruments(title)
        temporal_note = describe_temporal_product(title, dataset_version, year)

        cdod_units = attr_text(ds["cdod610"].attrs, "units")
        if cdod_units not in EXPECTED_CDOD_UNITS:
            findings.append(f"Unexpected cdod610 units: {cdod_units!r}")

        if len(instruments) == 0:
            findings.append("Instrument(s) not identified from global title; manual provenance review required")
        if not geom.longitude_grid_approximately_regular:
            findings.append("Longitude spacing is not approximately regular; inspect grid geometry")
        if not geom.latitude_edges_reach_both_poles or abs(domain_fraction - 100.0) > 0.1:
            findings.append("Coordinate-derived grid domain is not a complete sphere; coverage is relative to represented domain")
        if np.sum(daily_coverage == 0) > 0:
            findings.append(f"{int(np.sum(daily_coverage == 0))} sols have zero valid spatial coverage")
        if reliability_outside:
            findings.append(f"{reliability_outside} valid cells have reliability outside [0, 1]")
        if negative_cdod or negative_unc or negative_count or negative_tw:
            findings.append("Negative values detected in one or more scientific/quality variables; review source semantics")

        soy_finite = np.isfinite(soy)
        ls_finite = np.isfinite(solar_longitude)
        if not np.all(soy_finite):
            findings.append(f"SOY has {int((~soy_finite).sum())} non-finite entries")
        if not np.all(ls_finite):
            findings.append(f"Ls has {int((~ls_finite).sum())} non-finite entries")
        if np.unique(soy[soy_finite]).size != int(soy_finite.sum()):
            findings.append("SOY contains duplicate values")
        if np.any((solar_longitude[ls_finite] < 0) | (solar_longitude[ls_finite] >= 360)):
            findings.append("Ls contains values outside [0, 360)")

        # Inventory every variable, including extra MY35/MY36 time metadata.
        for name, var in ds.variables.items():
            variable_rows.append({
                "martian_year": f"MY{year}",
                "filename": path.name,
                "variable": name,
                "dimensions": ",".join(var.dims),
                "shape": "x".join(str(x) for x in var.shape),
                "dtype": str(var.dtype),
                "units": attr_text(var.attrs, "units"),
                "long_name": attr_text(var.attrs, "long_name"),
            })

        # Daily output allows later review of gaps and event periods.
        for t in range(time_count):
            day_valid = valid[t]
            day_vals = cdod[t][day_valid]
            area_weighted_mean = None
            if day_valid.any():
                day_weights = area[day_valid]
                area_weighted_mean = float(np.sum(cdod[t][day_valid] * day_weights) / np.sum(day_weights))

            daily_rows.append({
                "martian_year": f"MY{year}",
                "filename": path.name,
                "sol_of_year": safe_float(soy[t]),
                "solar_longitude_deg": safe_float(solar_longitude[t]),
                "valid_grid_cells": int(day_valid.sum()),
                "total_grid_cells": int(nlat * nlon),
                "area_weighted_coverage_percent": float(daily_coverage[t]),
                "area_weighted_mean_cdod610": area_weighted_mean,
                "median_cdod610_valid_cells": float(np.median(day_vals)) if day_vals.size else None,
            })

        inventory = {
            "martian_year": f"MY{year}",
            "year_number": year,
            "filename": path.name,
            "filename_version": filename_version,
            "dataset_version": dataset_version,
            "creation_date": creation_date,
            "file_size_mib": path.stat().st_size / (1024 * 1024),
            "time_steps": time_count,
            "latitude_count": nlat,
            "longitude_count": nlon,
            "latitude_spacing_median_deg": geom.latitude_spacing_median_deg,
            "latitude_spacing_min_deg": geom.latitude_spacing_min_deg,
            "latitude_spacing_max_deg": geom.latitude_spacing_max_deg,
            "longitude_spacing_median_deg": geom.longitude_spacing_median_deg,
            "longitude_spacing_min_deg": geom.longitude_spacing_min_deg,
            "longitude_spacing_max_deg": geom.longitude_spacing_max_deg,
            "represented_domain_percent_of_sphere": domain_fraction,
            "valid_grid_time_percent": valid_grid_time_percent,
            "mean_area_weighted_daily_coverage_percent": mean_daily_coverage,
            "median_daily_area_weighted_coverage_percent": median_daily_coverage,
            "minimum_daily_coverage_percent": float(np.min(daily_coverage)),
            "maximum_daily_coverage_percent": float(np.max(daily_coverage)),
            "zero_coverage_sols": int(np.sum(daily_coverage == 0)),
            "cdod610_units": cdod_units,
            "cdod610_median": cdod_stats["median"],
            "cdod610_p90": cdod_stats["p90"],
            "cdod610_minimum": cdod_stats["minimum"],
            "cdod610_maximum": cdod_stats["maximum"],
            "cdod610unc_median": unc_stats["median"],
            "cdod610unc_p90": unc_stats["p90"],
            "cdodrel_median": rel_stats["median"],
            "cdodnum_median": count_stats["median"],
            "cdodtw_median_sols": tw_stats["median"],
            "negative_cdod_valid_cells": negative_cdod,
            "negative_uncertainty_cells": negative_unc,
            "negative_observation_count_cells": negative_count,
            "negative_time_window_cells": negative_tw,
            "reliability_outside_0_1_cells": reliability_outside,
            "instruments_identified_from_title": ",".join(instruments),
            "temporal_product_note": temporal_note,
            "global_title": title,
            "audit_findings_count": len(findings),
        }

        return inventory, variable_rows, daily_rows, findings


def main() -> int:
    print("=" * 78)
    print("DUSTWATCH MARS — COMPLETE LMD ARCHIVE AUDIT")
    print("=" * 78)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Archive directory: {ARCHIVE_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("Coverage: spherical cell area from coordinate-derived latitude/longitude bounds")
    print("Validity: finite cdod610 AND finite cdodnum > 0")
    print("Policy: audit only; no interpolation, regridding, quality filtering or source edits")

    if not ARCHIVE_DIR.exists():
        print(f"\nERROR: Archive directory does not exist: {ARCHIVE_DIR}")
        return 2

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(ARCHIVE_DIR.glob("griddedcdod_MY*_v*-*.nc"))

    discovered: dict[int, list[Path]] = {}
    for path in files:
        match = FILE_PATTERN.match(path.name)
        if match:
            discovered.setdefault(int(match.group("year")), []).append(path)

    missing_years = [year for year in EXPECTED_YEARS if year not in discovered]
    duplicate_years = {year: paths for year, paths in discovered.items() if len(paths) > 1}
    unexpected_years = [year for year in discovered if year not in EXPECTED_YEARS]

    print(f"\nNetCDF files discovered: {len(files)}")
    print(f"Martian years discovered: {len(discovered)}")
    print(f"Expected coverage: MY{EXPECTED_YEARS[0]}–MY{EXPECTED_YEARS[-1]}")
    if missing_years:
        print("MISSING YEARS:", ", ".join(f"MY{x}" for x in missing_years))
    if duplicate_years:
        print("DUPLICATE YEARS:", ", ".join(f"MY{x}" for x in duplicate_years))
    if unexpected_years:
        print("UNEXPECTED YEARS:", ", ".join(f"MY{x}" for x in unexpected_years))

    inventory_rows: list[dict[str, Any]] = []
    variable_rows: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for year in sorted(discovered):
        for path in discovered[year]:
            print("\n" + "=" * 78)
            print(f"AUDITING {path.name}")
            print("=" * 78)
            try:
                inv, vars_for_file, daily_for_file, findings = audit_one_file(path)
                inventory_rows.append(inv)
                variable_rows.extend(vars_for_file)
                daily_rows.extend(daily_for_file)

                print(f"Version: {inv['dataset_version']} | Instrument(s): {inv['instruments_identified_from_title'] or 'not identified'}")
                print(f"Grid: {inv['latitude_count']} x {inv['longitude_count']} | Time steps: {inv['time_steps']}")
                print(
                    "Grid-domain fraction: "
                    f"{inv['represented_domain_percent_of_sphere']:.4f}% of full sphere"
                )
                print(
                    "Mean area-weighted daily coverage: "
                    f"{inv['mean_area_weighted_daily_coverage_percent']:.3f}%"
                )
                print(
                    "Daily coverage min/median/max: "
                    f"{inv['minimum_daily_coverage_percent']:.3f}% / "
                    f"{inv['median_daily_area_weighted_coverage_percent']:.3f}% / "
                    f"{inv['maximum_daily_coverage_percent']:.3f}%"
                )
                print(
                    "Valid grid-time cells: "
                    f"{inv['valid_grid_time_percent']:.3f}%"
                )
                print(
                    "CDOD610 median/P90: "
                    f"{inv['cdod610_median']:.6g} / {inv['cdod610_p90']:.6g} Pa/Pa"
                )
                print(
                    "Uncertainty median/P90: "
                    f"{inv['cdod610unc_median'] if inv['cdod610unc_median'] is not None else 'n/a'} / "
                    f"{inv['cdod610unc_p90'] if inv['cdod610unc_p90'] is not None else 'n/a'}"
                )
                print(f"Temporal product: {inv['temporal_product_note']}")
                print(f"Variables inventoried: {len(vars_for_file)}")

                if findings:
                    print("FINDINGS:")
                    for finding in findings:
                        print(f"  - {finding}")
                else:
                    print("Findings: no automated warnings")

                for finding in findings:
                    all_findings.append({
                        "martian_year": f"MY{year}",
                        "filename": path.name,
                        "finding": finding,
                    })

            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"AUDIT FAILED: {error}")
                failures.append({"filename": path.name, "error": error})
                all_findings.append({
                    "martian_year": f"MY{year}",
                    "filename": path.name,
                    "finding": f"AUDIT FAILURE: {error}",
                })
                traceback.print_exc()

    # Save outputs even if some files failed; failures are explicitly reported.
    inventory_path = OUTPUT_DIR / "archive_inventory.csv"
    variables_path = OUTPUT_DIR / "variable_inventory.csv"
    daily_path = OUTPUT_DIR / "daily_coverage.csv"
    findings_path = OUTPUT_DIR / "audit_findings.json"
    report_path = OUTPUT_DIR / "audit_report.txt"

    pd.DataFrame(inventory_rows).to_csv(inventory_path, index=False)
    pd.DataFrame(variable_rows).to_csv(variables_path, index=False)
    pd.DataFrame(daily_rows).to_csv(daily_path, index=False)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "archive_directory": str(ARCHIVE_DIR),
        "expected_years": [f"MY{x}" for x in EXPECTED_YEARS],
        "discovered_years": [f"MY{x}" for x in sorted(discovered)],
        "missing_years": [f"MY{x}" for x in missing_years],
        "duplicate_years": [f"MY{x}" for x in sorted(duplicate_years)],
        "unexpected_years": [f"MY{x}" for x in sorted(unexpected_years)],
        "files_discovered": len(files),
        "files_audited_successfully": len(inventory_rows),
        "files_failed": failures,
        "findings": all_findings,
        "coverage_definition": (
            "Per-sol spherical cell area with finite cdod610 and finite cdodnum > 0, "
            "divided by the sum of the represented grid-cell areas."
        ),
        "limitations": [
            "Coordinate-derived bounds are inferred from coordinate centers, not read from explicit cell-bound variables.",
            "Coverage is relative to each file's represented grid domain.",
            "A valid gridded value is not a raw point observation; it is the archive's gridded product.",
            "Cross-instrument and cross-version comparability is not established by this audit.",
            "No interpolation, regridding, filtering, storm labeling or forecasting is performed.",
        ],
    }
    findings_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "DUSTWATCH MARS — COMPLETE LMD ARCHIVE AUDIT",
        "=" * 78,
        f"Generated (UTC): {payload['generated_utc']}",
        f"Files discovered: {len(files)}",
        f"Files audited successfully: {len(inventory_rows)}",
        f"Files failed: {len(failures)}",
        f"Missing expected years: {', '.join(payload['missing_years']) or 'None'}",
        "",
        "YEAR SUMMARY",
        "-" * 78,
    ]
    if inventory_rows:
        inv_df = pd.DataFrame(inventory_rows)
        cols = [
            "martian_year", "dataset_version", "time_steps",
            "latitude_count", "longitude_count",
            "valid_grid_time_percent",
            "mean_area_weighted_daily_coverage_percent",
            "median_daily_area_weighted_coverage_percent",
            "cdod610unc_median", "cdodrel_median",
            "instruments_identified_from_title",
        ]
        lines.append(inv_df[cols].to_string(index=False))
    lines += ["", "AUDIT FAILURES", "-" * 78]
    if failures:
        lines.extend(f"{x['filename']}: {x['error']}" for x in failures)
    else:
        lines.append("None")
    lines += ["", "SCIENTIFIC LIMITATIONS", "-" * 78]
    lines.extend(f"- {item}" for item in payload["limitations"])
    lines += ["", "OUTPUT FILES", "-" * 78]
    lines.extend(str(p) for p in (inventory_path, variables_path, daily_path, findings_path, report_path))
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print("ARCHIVE AUDIT FINISHED")
    print("=" * 78)
    print(f"Successfully audited: {len(inventory_rows)} / {len(files)} files")
    print(f"Audit failures: {len(failures)}")
    print(f"Missing expected Martian years: {len(missing_years)}")
    print("\nOUTPUT FILES")
    for path in (inventory_path, variables_path, daily_path, findings_path, report_path):
        print(f"  {path}")

    if failures or missing_years or duplicate_years:
        print("\nSTATUS: INCOMPLETE — inspect audit_report.txt and audit_findings.json")
        return 1

    if len(inventory_rows) != len(EXPECTED_YEARS):
        print("\nSTATUS: INCOMPLETE — not all expected years were audited")
        return 1

    print("\nSTATUS: ALL EXPECTED MARTIAN YEARS AUDITED")
    print("NOTE: Successful file audit does not establish cross-year homogeneity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
