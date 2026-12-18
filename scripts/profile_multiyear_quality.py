#!/usr/bin/env python
"""DUSTWATCH MARS — multi-year CDOD data-quality profiler.

Purpose
-------
Audit the observation-only, daily, irregularly gridded LMD CDOD NetCDF
products for MY25, MY28 and MY34. This script does not interpolate missing
values, impose quality thresholds, harmonize grids, or train a model.

Primary variable
----------------
cdod610: 9.3 um absorption column dust optical depth normalized to 610 Pa.

Coverage methodology
--------------------
Coverage is calculated from spherical grid-cell areas derived from the
provided latitude and longitude center coordinates. The latitude bounds are
midpoints between adjacent centers (outer bounds extrapolated by half a grid
spacing and clipped to +/-90 degrees). Longitude widths are calculated using
periodic/circular neighbor spacing. A daily coverage value is the fraction of
the represented grid-domain area with a valid CDOD observation on that sol.
The overall area-weighted coverage is the arithmetic mean of daily coverage
because each time step represents one sol.

Validity mask
-------------
A CDOD grid cell is considered observed when cdod610 is finite and cdodnum
is finite and greater than zero. Negative CDOD values, if any, are retained
and separately reported; they are not silently removed. No reliability or
uncertainty threshold is applied.

Outputs
-------
data/processed/multiyear_quality_summary.csv
    One row per Martian year.
data/processed/multiyear_seasonal_quality.csv
    10-degree Ls-bin diagnostics for each Martian year.
data/processed/multiyear_daily_quality.csv
    One row per sol and Martian year.
data/processed/multiyear_area_weight_audit.csv
    Grid-domain and cell-area diagnostics.

Requirements
------------
xarray, netCDF4, numpy, pandas

Run from the DUSTWATCH MARS project root:
    python .\\scripts\\profile_multiyear_quality.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

DATASETS: dict[str, str] = {
    "MY25": "griddedcdod_MY25_v2-0.nc",
    "MY28": "griddedcdod_MY28_v2-0.nc",
    "MY34": "griddedcdod_MY34_v2-5.nc",
}

CDOD_VARIABLE = "cdod610"
UNCERTAINTY_VARIABLE = "cdod610unc"
COUNT_VARIABLE = "cdodnum"
RELIABILITY_VARIABLE = "cdodrel"
TIME_WINDOW_VARIABLE = "cdodtw"
TIME_VARIABLE = "SOY"
SEASON_VARIABLE = "Ls"
LATITUDE_COORDINATE = "latitude"
LONGITUDE_COORDINATE = "longitude"

LS_BIN_WIDTH_DEGREES = 10.0
COVERAGE_TOLERANCE_PERCENT = 1e-8


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def finite_values(values: np.ndarray) -> np.ndarray:
    """Return finite values as a 1-D float array."""
    array = np.asarray(values, dtype=np.float64).ravel()
    return array[np.isfinite(array)]


def describe(values: np.ndarray, prefix: str) -> dict[str, float | int]:
    """Return count and robust descriptive statistics for finite values."""
    data = finite_values(values)
    if data.size == 0:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_min": np.nan,
            f"{prefix}_p10": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_p90": np.nan,
            f"{prefix}_p99": np.nan,
            f"{prefix}_max": np.nan,
        }

    q = np.percentile(data, [10, 50, 90, 99])
    return {
        f"{prefix}_count": int(data.size),
        f"{prefix}_min": float(np.min(data)),
        f"{prefix}_p10": float(q[0]),
        f"{prefix}_median": float(q[1]),
        f"{prefix}_p90": float(q[2]),
        f"{prefix}_p99": float(q[3]),
        f"{prefix}_max": float(np.max(data)),
    }


def require_variable(ds: xr.Dataset, name: str, filename: str) -> None:
    """Raise a clear error if a required variable/coordinate is absent."""
    if name not in ds.variables and name not in ds.coords:
        available = sorted(set(ds.variables) | set(ds.coords))
        raise KeyError(
            f"{filename}: required variable/coordinate '{name}' is missing. "
            f"Available names: {available}"
        )


# ---------------------------------------------------------------------------
# Spherical grid-cell area weights
# ---------------------------------------------------------------------------

def latitude_band_weights(latitude_degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact spherical latitude-band area factors.

    The weight for a latitude band is sin(north_edge) - sin(south_edge).
    The output is returned in the original coordinate order.
    """
    lat = np.asarray(latitude_degrees, dtype=np.float64)
    if lat.ndim != 1 or lat.size < 2:
        raise ValueError("Latitude coordinate must be 1-D with at least 2 points.")
    if not np.all(np.isfinite(lat)):
        raise ValueError("Latitude coordinate contains non-finite values.")
    if np.any(np.abs(lat) > 90.0):
        raise ValueError("Latitude coordinate contains values outside [-90, 90].")

    order = np.argsort(lat)
    sorted_lat = lat[order]
    gaps = np.diff(sorted_lat)
    if np.any(gaps <= 0.0):
        raise ValueError("Latitude coordinate contains duplicate values.")

    edges = np.empty(sorted_lat.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (sorted_lat[:-1] + sorted_lat[1:])
    edges[0] = sorted_lat[0] - 0.5 * gaps[0]
    edges[-1] = sorted_lat[-1] + 0.5 * gaps[-1]
    edges = np.clip(edges, -90.0, 90.0)

    band_weights_sorted = (
        np.sin(np.deg2rad(edges[1:]))
        - np.sin(np.deg2rad(edges[:-1]))
    )
    if np.any(band_weights_sorted <= 0.0):
        raise ValueError("Could not derive positive latitude-band areas.")

    weights = np.empty_like(band_weights_sorted)
    weights[order] = band_weights_sorted
    return weights, edges


def longitude_cell_widths(longitude_degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute periodic longitude-cell widths in degrees.

    Cell edges are halfway between adjacent longitude centers, including
    the wraparound between the final and first center. This supports regular
    global grids and non-uniform global longitude centers.
    """
    lon = np.asarray(longitude_degrees, dtype=np.float64)
    if lon.ndim != 1 or lon.size < 2:
        raise ValueError("Longitude coordinate must be 1-D with at least 2 points.")
    if not np.all(np.isfinite(lon)):
        raise ValueError("Longitude coordinate contains non-finite values.")

    lon_360 = np.mod(lon, 360.0)
    order = np.argsort(lon_360)
    sorted_lon = lon_360[order]

    circular_gaps = np.diff(np.concatenate([sorted_lon, [sorted_lon[0] + 360.0]]))
    if np.any(circular_gaps <= 1e-10):
        raise ValueError("Longitude coordinate contains duplicate points modulo 360 degrees.")

    previous_gap = np.roll(circular_gaps, 1)
    widths_sorted = 0.5 * (previous_gap + circular_gaps)

    widths = np.empty_like(widths_sorted)
    widths[order] = widths_sorted

    if not np.isclose(np.sum(widths), 360.0, atol=1e-7):
        raise ValueError(
            f"Longitude cell widths sum to {np.sum(widths):.12f}, not 360 degrees."
        )

    return widths, circular_gaps


def spherical_cell_area_weights(
    latitude_degrees: np.ndarray,
    longitude_degrees: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build relative spherical area weights for every lat/lon grid cell."""
    lat_band, lat_edges = latitude_band_weights(latitude_degrees)
    lon_width_deg, lon_gaps = longitude_cell_widths(longitude_degrees)

    area = (
        lat_band[:, np.newaxis]
        * np.deg2rad(lon_width_deg)[np.newaxis, :]
    )

    total_area = float(np.sum(area))
    if not np.isfinite(total_area) or total_area <= 0.0:
        raise ValueError("Derived grid-domain area is invalid.")

    # The full sphere has area 4*pi for a unit-radius sphere.
    domain_fraction = total_area / (4.0 * np.pi)

    diagnostics = {
        "latitude_edge_min_deg": float(lat_edges[0]),
        "latitude_edge_max_deg": float(lat_edges[-1]),
        "longitude_width_sum_deg": float(np.sum(lon_width_deg)),
        "longitude_gap_min_deg": float(np.min(lon_gaps)),
        "longitude_gap_median_deg": float(np.median(lon_gaps)),
        "longitude_gap_max_deg": float(np.max(lon_gaps)),
        "grid_domain_fraction_of_sphere": float(domain_fraction),
        "grid_domain_percent_of_sphere": float(domain_fraction * 100.0),
        "total_relative_area": total_area,
    }

    # These products are intended to be global longitude/latitude grids.
    # Flag unexpected geometry rather than silently trusting the area model.
    geometry_warnings: list[str] = []
    if not np.isclose(domain_fraction, 1.0, rtol=0.0, atol=0.03):
        geometry_warnings.append(
            "Inferred latitude bounds do not cover approximately the full sphere; "
            "coverage is relative to the represented grid domain."
        )
    median_gap = float(np.median(lon_gaps))
    maximum_gap = float(np.max(lon_gaps))
    if median_gap > 0.0 and maximum_gap > 1.5 * median_gap:
        geometry_warnings.append(
            "Longitude centers contain an unusually large circular gap; "
            "inspect the coordinate grid before interpreting coverage."
        )
    diagnostics["global_grid_warning"] = " ".join(geometry_warnings)

    return area, diagnostics


# ---------------------------------------------------------------------------
# Dataset processing
# ---------------------------------------------------------------------------

def process_dataset(year: str, filename: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Read and profile one Martian-year dataset."""
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Required dataset for {year} was not found: {path}\n"
            "Do not proceed with a silently incomplete multi-year audit."
        )

    print("\n" + "=" * 78)
    print(f"DATASET: {year} | {filename}")
    print("=" * 78)
    print(f"File size: {path.stat().st_size / (1024 * 1024):.2f} MiB")

    with xr.open_dataset(path, decode_times=False) as ds:
        required_names = [
            CDOD_VARIABLE,
            UNCERTAINTY_VARIABLE,
            COUNT_VARIABLE,
            RELIABILITY_VARIABLE,
            TIME_WINDOW_VARIABLE,
            TIME_VARIABLE,
            SEASON_VARIABLE,
            LATITUDE_COORDINATE,
            LONGITUDE_COORDINATE,
        ]
        for name in required_names:
            require_variable(ds, name, filename)

        cdod_da = ds[CDOD_VARIABLE]
        expected_dims = {"Time", "latitude", "longitude"}
        if set(cdod_da.dims) != expected_dims:
            raise ValueError(
                f"{filename}: {CDOD_VARIABLE} dimensions are {cdod_da.dims}; "
                f"expected the set {expected_dims}."
            )

        # Normalize dimension order before converting to NumPy.
        cdod = np.asarray(
            ds[CDOD_VARIABLE].transpose("Time", "latitude", "longitude").values,
            dtype=np.float64,
        )
        uncertainty = np.asarray(
            ds[UNCERTAINTY_VARIABLE].transpose("Time", "latitude", "longitude").values,
            dtype=np.float64,
        )
        observation_count = np.asarray(
            ds[COUNT_VARIABLE].transpose("Time", "latitude", "longitude").values,
            dtype=np.float64,
        )
        reliability = np.asarray(
            ds[RELIABILITY_VARIABLE].transpose("Time", "latitude", "longitude").values,
            dtype=np.float64,
        )
        time_window = np.asarray(
            ds[TIME_WINDOW_VARIABLE].transpose("Time", "latitude", "longitude").values,
            dtype=np.float64,
        )

        soy = np.asarray(ds[TIME_VARIABLE].values, dtype=np.float64)
        solar_longitude = np.asarray(ds[SEASON_VARIABLE].values, dtype=np.float64)
        latitude = np.asarray(ds[LATITUDE_COORDINATE].values, dtype=np.float64)
        longitude = np.asarray(ds[LONGITUDE_COORDINATE].values, dtype=np.float64)

        nt, nlat, nlon = cdod.shape
        expected_shape = (nt, nlat, nlon)

        for variable_name, array in [
            (UNCERTAINTY_VARIABLE, uncertainty),
            (COUNT_VARIABLE, observation_count),
            (RELIABILITY_VARIABLE, reliability),
            (TIME_WINDOW_VARIABLE, time_window),
        ]:
            if array.shape != expected_shape:
                raise ValueError(
                    f"{filename}: {variable_name} shape {array.shape} does not "
                    f"match {CDOD_VARIABLE} shape {expected_shape}."
                )

        if soy.shape != (nt,) or solar_longitude.shape != (nt,):
            raise ValueError(
                f"{filename}: SOY/Ls coordinate lengths do not match Time={nt}."
            )
        if latitude.shape != (nlat,) or longitude.shape != (nlon,):
            raise ValueError(
                f"{filename}: latitude/longitude lengths do not match the CDOD grid."
            )

        cdod_units = ds[CDOD_VARIABLE].attrs.get("units", "not specified")
        if str(cdod_units).strip().lower() not in {"pa/pa", "1", "dimensionless"}:
            print(
                f"WARNING: {CDOD_VARIABLE} units are reported as '{cdod_units}'. "
                "Verify the units before combining this dataset with other years."
            )

        area_weights, area_info = spherical_cell_area_weights(latitude, longitude)
        total_grid_area = float(area_weights.sum())

        # Explicit observation mask: retain negative CDOD values if finite.
        valid_cdod = (
            np.isfinite(cdod)
            & np.isfinite(observation_count)
            & (observation_count > 0.0)
        )

        total_grid_time_cells = int(valid_cdod.size)
        valid_grid_time_cells = int(valid_cdod.sum())
        missing_grid_time_cells = total_grid_time_cells - valid_grid_time_cells

        valid_grid_time_percent = (
            100.0 * valid_grid_time_cells / total_grid_time_cells
            if total_grid_time_cells else np.nan
        )

        # Correct area-weighted coverage: each spatial cell is weighted once
        # per time step. There is no extra multiplication by nlon.
        daily_area_coverage = (
            np.sum(valid_cdod * area_weights[np.newaxis, :, :], axis=(1, 2))
            / total_grid_area
        ) * 100.0

        if np.any(daily_area_coverage < -COVERAGE_TOLERANCE_PERCENT) or np.any(
            daily_area_coverage > 100.0 + COVERAGE_TOLERANCE_PERCENT
        ):
            raise AssertionError(
                f"{year}: daily area coverage outside [0, 100]%. "
                "This indicates an area-weighting or mask bug."
            )

        mean_area_weighted_coverage = float(np.mean(daily_area_coverage))
        min_daily_coverage = float(np.min(daily_area_coverage))
        median_daily_coverage = float(np.median(daily_area_coverage))
        max_daily_coverage = float(np.max(daily_area_coverage))

        # Variable-specific diagnostics are calculated over valid CDOD cells.
        valid_uncertainty = valid_cdod & np.isfinite(uncertainty)
        valid_reliability = valid_cdod & np.isfinite(reliability)
        valid_count = valid_cdod & np.isfinite(observation_count)
        valid_window = valid_cdod & np.isfinite(time_window)

        cdod_valid_values = cdod[valid_cdod]
        uncertainty_values = uncertainty[valid_uncertainty]
        reliability_values = reliability[valid_reliability]
        count_values = observation_count[valid_count]
        window_values = time_window[valid_window]

        negative_cdod_mask = valid_cdod & (cdod < 0.0)
        negative_uncertainty_mask = valid_uncertainty & (uncertainty < 0.0)
        negative_count_mask = np.isfinite(observation_count) & (observation_count < 0.0)
        negative_window_mask = np.isfinite(time_window) & (time_window < 0.0)

        # Reliability is reported empirically. We do not silently impose a
        # [0, 1] filter because this script is an audit, not a QC policy.
        reliability_outside_unit_interval = (
            valid_reliability
            & ((reliability < 0.0) | (reliability > 1.0))
        )

        summary: dict[str, Any] = {
            "martian_year": year,
            "filename": filename,
            "dataset_version": str(ds.attrs.get("version", "unknown")),
            "creation_date": str(ds.attrs.get("creation_date", "unknown")),
            "dataset_title": str(ds.attrs.get("title", "")),
            "instrument_context": str(ds.attrs.get("title", "")),
            "file_size_mib": float(path.stat().st_size / (1024 * 1024)),
            "time_steps": int(nt),
            "latitude_count": int(nlat),
            "longitude_count": int(nlon),
            "grid_cell_count_per_sol": int(nlat * nlon),
            "cdod610_units": str(cdod_units),
            "valid_grid_time_cells": valid_grid_time_cells,
            "missing_or_invalid_grid_time_cells": missing_grid_time_cells,
            "total_grid_time_cells": total_grid_time_cells,
            "valid_grid_time_percent": float(valid_grid_time_percent),
            "mean_area_weighted_coverage_percent": mean_area_weighted_coverage,
            "min_daily_area_coverage_percent": min_daily_coverage,
            "median_daily_area_coverage_percent": median_daily_coverage,
            "max_daily_area_coverage_percent": max_daily_coverage,
            "negative_cdod_count": int(negative_cdod_mask.sum()),
            "negative_cdod_percent_of_valid": float(
                100.0 * negative_cdod_mask.sum() / valid_grid_time_cells
            ) if valid_grid_time_cells else np.nan,
            "valid_cdod_without_finite_uncertainty_count": int(
                (valid_cdod & ~np.isfinite(uncertainty)).sum()
            ),
            "negative_uncertainty_count": int(negative_uncertainty_mask.sum()),
            "negative_observation_count_count": int(negative_count_mask.sum()),
            "negative_time_window_count": int(negative_window_mask.sum()),
            "reliability_outside_0_1_count_diagnostic": int(
                reliability_outside_unit_interval.sum()
            ),
            "SOY_first": float(soy[0]),
            "SOY_last": float(soy[-1]),
            "Ls_first_deg": float(solar_longitude[0]),
            "Ls_last_deg": float(solar_longitude[-1]),
            **area_info,
            **describe(cdod_valid_values, "cdod610"),
            **describe(uncertainty_values, "cdod610_uncertainty"),
            **describe(reliability_values, "cdod_reliability"),
            **describe(count_values, "observation_count"),
            **describe(window_values, "observation_time_window_sols"),
        }

        # --------------------------- Daily diagnostics ----------------------
        daily_rows: list[dict[str, Any]] = []
        for t in range(nt):
            day_mask = valid_cdod[t]
            day_values = cdod[t][day_mask]
            day_area_observed = float(
                np.sum(area_weights * day_mask)
            )
            day_mean = (
                float(np.sum(np.where(day_mask, cdod[t], 0.0) * area_weights)
                      / day_area_observed)
                if day_area_observed > 0.0 else np.nan
            )

            day_unc = uncertainty[t][day_mask & np.isfinite(uncertainty[t])]
            day_rel = reliability[t][day_mask & np.isfinite(reliability[t])]
            day_count = observation_count[t][
                day_mask & np.isfinite(observation_count[t])
            ]
            day_window = time_window[t][
                day_mask & np.isfinite(time_window[t])
            ]

            daily_rows.append({
                "martian_year": year,
                "sol": float(soy[t]),
                "solar_longitude_deg": float(np.mod(solar_longitude[t], 360.0)),
                "valid_grid_cells": int(day_mask.sum()),
                "total_grid_cells": int(nlat * nlon),
                "valid_grid_cell_percent": float(100.0 * day_mask.mean()),
                "area_weighted_coverage_percent": float(daily_area_coverage[t]),
                "observed_area_weighted_mean_cdod610": day_mean,
                "median_cdod610": float(np.median(day_values)) if day_values.size else np.nan,
                "p90_cdod610": float(np.percentile(day_values, 90)) if day_values.size else np.nan,
                "median_cdod610_uncertainty": float(np.median(day_unc)) if day_unc.size else np.nan,
                "p90_cdod610_uncertainty": float(np.percentile(day_unc, 90)) if day_unc.size else np.nan,
                "median_reliability": float(np.median(day_rel)) if day_rel.size else np.nan,
                "median_observation_count": float(np.median(day_count)) if day_count.size else np.nan,
                "median_observation_time_window_sols": float(np.median(day_window)) if day_window.size else np.nan,
                "negative_cdod_count": int((day_mask & (cdod[t] < 0.0)).sum()),
            })

        # -------------------------- Seasonal diagnostics -------------------
        seasonal_rows: list[dict[str, Any]] = []
        ls_mod = np.mod(solar_longitude, 360.0)
        ls_bins = np.floor(ls_mod / LS_BIN_WIDTH_DEGREES).astype(int)
        number_of_bins = int(round(360.0 / LS_BIN_WIDTH_DEGREES))

        for bin_index in range(number_of_bins):
            time_indices = np.where(ls_bins == bin_index)[0]
            if time_indices.size == 0:
                continue

            season_mask = valid_cdod[time_indices]
            season_cdod = cdod[time_indices]
            season_unc = uncertainty[time_indices]
            season_rel = reliability[time_indices]
            season_counts = observation_count[time_indices]
            season_windows = time_window[time_indices]

            possible_area_time = float(time_indices.size * total_grid_area)
            observed_area_time = float(
                np.sum(season_mask * area_weights[np.newaxis, :, :])
            )
            seasonal_coverage = (
                100.0 * observed_area_time / possible_area_time
                if possible_area_time > 0.0 else np.nan
            )

            observed_values = season_cdod[season_mask]
            uncertainty_mask = season_mask & np.isfinite(season_unc)
            reliability_mask = season_mask & np.isfinite(season_rel)
            count_mask = season_mask & np.isfinite(season_counts)
            window_mask = season_mask & np.isfinite(season_windows)

            # Valid-observation area-weighted seasonal mean. Missing cells are
            # excluded from the numerator and denominator, not set to zero.
            seasonal_denominator = observed_area_time
            seasonal_numerator = float(
                np.sum(
                    np.where(season_mask, season_cdod, 0.0)
                    * area_weights[np.newaxis, :, :]
                )
            )
            seasonal_mean = (
                seasonal_numerator / seasonal_denominator
                if seasonal_denominator > 0.0 else np.nan
            )

            seasonal_rows.append({
                "martian_year": year,
                "Ls_bin_start_deg": float(bin_index * LS_BIN_WIDTH_DEGREES),
                "Ls_bin_end_deg": float((bin_index + 1) * LS_BIN_WIDTH_DEGREES),
                "number_of_sols": int(time_indices.size),
                "area_weighted_coverage_percent": float(seasonal_coverage),
                "valid_grid_time_cells": int(season_mask.sum()),
                "observed_area_weighted_mean_cdod610": float(seasonal_mean),
                "median_cdod610": float(np.median(observed_values)) if observed_values.size else np.nan,
                "p90_cdod610": float(np.percentile(observed_values, 90)) if observed_values.size else np.nan,
                "median_uncertainty": float(np.median(season_unc[uncertainty_mask])) if uncertainty_mask.any() else np.nan,
                "p90_uncertainty": float(np.percentile(season_unc[uncertainty_mask], 90)) if uncertainty_mask.any() else np.nan,
                "median_reliability": float(np.median(season_rel[reliability_mask])) if reliability_mask.any() else np.nan,
                "median_observation_count": float(np.median(season_counts[count_mask])) if count_mask.any() else np.nan,
                "median_time_window_sols": float(np.median(season_windows[window_mask])) if window_mask.any() else np.nan,
            })

        # ----------------------------- Console report ----------------------
        print("\nSOURCE METADATA")
        print(f"Version: {summary['dataset_version']}")
        print(f"Creation date: {summary['creation_date']}")
        print(f"CDOD variable units: {cdod_units}")
        print(f"Dimensions: Time={nt}, latitude={nlat}, longitude={nlon}")
        print(
            "Grid-domain fraction of full sphere: "
            f"{area_info['grid_domain_percent_of_sphere']:.4f}%"
        )
        if area_info["global_grid_warning"]:
            print("WARNING:", area_info["global_grid_warning"])

        print("\nDATA COVERAGE — CORRECTED SPHERICAL AREA WEIGHTS")
        print(f"Valid grid-time cells: {valid_grid_time_percent:.3f}%")
        print(f"Mean area-weighted daily coverage: {mean_area_weighted_coverage:.3f}%")
        print(f"Daily coverage min / median / max: "
              f"{min_daily_coverage:.3f}% / {median_daily_coverage:.3f}% / "
              f"{max_daily_coverage:.3f}%")
        print("Coverage bounds check: PASSED (all daily values in [0, 100]%).")

        print("\nPRIMARY DATA QUALITY")
        print(f"CDOD610 median: {summary['cdod610_median']:.6f}")
        print(f"CDOD610 P90: {summary['cdod610_p90']:.6f}")
        print(f"Uncertainty median: {summary['cdod610_uncertainty_median']:.6f}")
        print(f"Uncertainty P90: {summary['cdod610_uncertainty_p90']:.6f}")
        print(f"Reliability median: {summary['cdod_reliability_median']:.6f}")
        print(f"Observation-count median: {summary['observation_count_median']:.3f}")
        print(f"Time-window median (sols): {summary['observation_time_window_sols_median']:.3f}")

        print("\nANOMALY COUNTS — REPORTED, NOT FILTERED")
        print(f"Negative CDOD values: {summary['negative_cdod_count']}")
        print(f"Negative uncertainty values: {summary['negative_uncertainty_count']}")
        print(f"Negative observation counts: {summary['negative_observation_count_count']}")
        print(f"Negative time windows: {summary['negative_time_window_count']}")
        print(
            "Reliability outside [0, 1] (diagnostic only): "
            f"{summary['reliability_outside_0_1_count_diagnostic']}"
        )

        print("\nDAILY COVERAGE CHECK — FIRST FIVE SOLS")
        for row in daily_rows[:5]:
            print(
                f"Sol {row['sol']:7.1f} | Ls {row['solar_longitude_deg']:7.2f}° | "
                f"area coverage {row['area_weighted_coverage_percent']:6.2f}%"
            )

        area_audit = {
            "martian_year": year,
            "filename": filename,
            "latitude_count": nlat,
            "longitude_count": nlon,
            "latitude_edge_min_deg": area_info["latitude_edge_min_deg"],
            "latitude_edge_max_deg": area_info["latitude_edge_max_deg"],
            "longitude_width_sum_deg": area_info["longitude_width_sum_deg"],
            "longitude_gap_min_deg": area_info["longitude_gap_min_deg"],
            "longitude_gap_median_deg": area_info["longitude_gap_median_deg"],
            "longitude_gap_max_deg": area_info["longitude_gap_max_deg"],
            "grid_domain_fraction_of_sphere": area_info["grid_domain_fraction_of_sphere"],
            "grid_domain_percent_of_sphere": area_info["grid_domain_percent_of_sphere"],
            "total_relative_area": area_info["total_relative_area"],
            "mean_area_weighted_coverage_percent": mean_area_weighted_coverage,
            "global_grid_warning": area_info["global_grid_warning"],
        }

    return summary, seasonal_rows, daily_rows, area_audit


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 78)
    print("DUSTWATCH MARS — MULTIYEAR QUALITY PROFILER (REPLACEMENT)")
    print("=" * 78)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Input directory: {DATA_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("Coverage method: spherical grid-cell area from coordinate-derived bounds")
    print("Quality policy: descriptive audit only; no thresholds or interpolation")

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {DATA_DIR}")

    missing_files = [
        filename for filename in DATASETS.values()
        if not (DATA_DIR / filename).is_file()
    ]
    if missing_files:
        missing_text = "\n".join(f"  - {name}" for name in missing_files)
        raise FileNotFoundError(
            "The multi-year audit requires all configured NetCDF files. "
            "Missing files:\n" + missing_text
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    seasonal_rows_all: list[dict[str, Any]] = []
    daily_rows_all: list[dict[str, Any]] = []
    area_audit_rows: list[dict[str, Any]] = []

    for year, filename in DATASETS.items():
        try:
            summary, seasonal_rows, daily_rows, area_audit = process_dataset(
                year, filename
            )
        except Exception as exc:
            print("\nFATAL DATASET ERROR")
            print(f"Martian year: {year}")
            print(f"File: {filename}")
            print(f"Reason: {type(exc).__name__}: {exc}")
            raise

        summaries.append(summary)
        seasonal_rows_all.extend(seasonal_rows)
        daily_rows_all.extend(daily_rows)
        area_audit_rows.append(area_audit)

    summary_df = pd.DataFrame(summaries)
    seasonal_df = pd.DataFrame(seasonal_rows_all)
    daily_df = pd.DataFrame(daily_rows_all)
    area_audit_df = pd.DataFrame(area_audit_rows)

    output_files = {
        "summary": OUTPUT_DIR / "multiyear_quality_summary.csv",
        "seasonal": OUTPUT_DIR / "multiyear_seasonal_quality.csv",
        "daily": OUTPUT_DIR / "multiyear_daily_quality.csv",
        "area_audit": OUTPUT_DIR / "multiyear_area_weight_audit.csv",
    }

    summary_df.to_csv(output_files["summary"], index=False)
    seasonal_df.to_csv(output_files["seasonal"], index=False)
    daily_df.to_csv(output_files["daily"], index=False)
    area_audit_df.to_csv(output_files["area_audit"], index=False)

    print("\n" + "=" * 78)
    print("MULTIYEAR QUALITY AUDIT COMPLETED")
    print("=" * 78)
    display_columns = [
        "martian_year",
        "dataset_version",
        "time_steps",
        "valid_grid_time_percent",
        "mean_area_weighted_coverage_percent",
        "median_daily_area_coverage_percent",
        "cdod610_uncertainty_median",
        "cdod610_uncertainty_p90",
        "cdod_reliability_median",
    ]
    print(summary_df[display_columns].to_string(index=False))

    print("\nOUTPUT FILES")
    for label, path in output_files.items():
        print(f"{label:>12}: {path}")

    print("\nSCIENTIFIC LIMITATIONS — READ BEFORE MODEL TRAINING")
    print("1. These are observation-only maps with incomplete spatial coverage.")
    print("2. Area coverage is relative to each file's represented grid domain.")
    print("3. Similar cdod610 units do not eliminate cross-instrument or version biases.")
    print("4. MY34 v2.5 is a daily product formed from the diurnal average of four maps;")
    print("   older annual products are daily maps. Temporal processing is not identical.")
    print("5. Uncertainty/reliability are summarized, not used as filters or weights here.")
    print("6. No interpolation, regridding, storm classification, or forecasting occurs.")
    print("7. Negative CDOD values, if present, are retained in the valid-data mask and reported.")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        raise SystemExit(130)
