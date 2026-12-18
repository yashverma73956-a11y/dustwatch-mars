#!/usr/bin/env python3
"""Audit seasonal coverage of DUSTWATCH MARS forecast samples.

This script audits the already-generated causal daily datasets and forecast
sample masks. It does not modify either input dataset.

Default experiment:
  Martian years: MY24-MY33
  Horizons: +3 and +5 sols
  Maximum input support age: 3 sols
  Seasonal bins: 30-degree solar-longitude bins, assigned using issue-time Ls

Area weighting uses exact spherical latitude-band areas derived from the
provided cell-centre latitudes. The longitude grid is checked for uniform
spacing around the full 360-degree globe; because it is uniform, its common
cell-width factor cancels in normalized area fractions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

SCRIPT_VERSION = "1.0.1"
DEFAULT_YEARS = list(range(24, 34))
DEFAULT_HORIZONS = (3, 5)
DEFAULT_MAX_INPUT_AGE = 3
DEFAULT_LS_BIN_WIDTH = 30.0
FLOAT_TOL = 1e-5


@dataclass
class YearAudit:
    year: str
    causal_path: Path
    mask_path: Path
    dataset_version: str
    instruments: str
    source_file: str
    issue_time: np.ndarray
    issue_ls: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    area_weights: np.ndarray
    masks: dict[int, np.ndarray]
    area_coverage: dict[int, np.ndarray]
    valid_cells: dict[int, np.ndarray]


def _plain_array(variable: Any, dtype: Any | None = None) -> np.ndarray:
    """Read a netCDF variable while converting masked values to NaN/zero."""
    values = variable[:]
    if np.ma.isMaskedArray(values):
        fill = 0 if dtype is not None and np.issubdtype(np.dtype(dtype), np.integer) else np.nan
        values = np.ma.filled(values, fill)
    array = np.asarray(values)
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    return array


def _require_variable(ds: Dataset, name: str, file_path: Path) -> Any:
    if name not in ds.variables:
        raise ValueError(f"Required variable '{name}' is missing from {file_path}")
    return ds.variables[name]


def _spherical_area_weights(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Return normalized cell-area weights for a regular global lat/lon grid."""
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)

    if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
        raise ValueError("Latitude and longitude must be 1-D coordinates with at least 2 cells.")
    if not np.all(np.isfinite(lat)) or not np.all(np.isfinite(lon)):
        raise ValueError("Latitude/longitude coordinates contain non-finite values.")
    if np.any(lat < -90.0 - 1e-8) or np.any(lat > 90.0 + 1e-8):
        raise ValueError("Latitude coordinate falls outside [-90, 90] degrees.")

    order = np.argsort(lat)
    sorted_lat = lat[order]
    dlat = np.diff(sorted_lat)
    if np.any(dlat <= 0):
        raise ValueError("Latitude coordinate contains duplicate or non-monotonic centres.")
    if not np.allclose(dlat, np.median(dlat), rtol=0, atol=1e-6):
        raise ValueError("Latitude grid is not regularly spaced; explicit cell bounds are required.")

    lat_edges = np.empty(sorted_lat.size + 1, dtype=np.float64)
    lat_edges[1:-1] = 0.5 * (sorted_lat[:-1] + sorted_lat[1:])
    lat_edges[0] = max(-90.0, sorted_lat[0] - 0.5 * dlat[0])
    lat_edges[-1] = min(90.0, sorted_lat[-1] + 0.5 * dlat[-1])

    if not np.isclose(lat_edges[0], -90.0, atol=1e-4) or not np.isclose(lat_edges[-1], 90.0, atol=1e-4):
        raise ValueError(
            "Latitude grid does not span the full pole-to-pole domain under centre-derived bounds; "
            "refusing to assume missing polar bands have zero area."
        )

    band_area_sorted = np.sin(np.deg2rad(lat_edges[1:])) - np.sin(np.deg2rad(lat_edges[:-1]))
    if np.any(band_area_sorted <= 0):
        raise ValueError("Derived latitude-band areas are not all positive.")
    band_area = np.empty_like(band_area_sorted)
    band_area[order] = band_area_sorted

    # Validate a regular, global longitude grid (longitude cells are equal-area
    # within each latitude band, so the common width cancels after normalization).
    lon_mod = np.mod(lon, 360.0)
    lon_sorted = np.sort(lon_mod)
    wrapped_dlon = np.diff(np.concatenate([lon_sorted, [lon_sorted[0] + 360.0]]))
    if np.any(wrapped_dlon <= 0):
        raise ValueError("Longitude coordinate contains duplicate centres.")
    if not np.allclose(wrapped_dlon, np.median(wrapped_dlon), rtol=0, atol=1e-5):
        raise ValueError("Longitude grid is not globally uniform; explicit longitude bounds are required.")
    if not np.isclose(float(wrapped_dlon.sum()), 360.0, atol=1e-5):
        raise ValueError("Longitude coordinate does not cover exactly 360 degrees.")

    row_weights = band_area / band_area.sum()
    weights = np.repeat(row_weights[:, None] / lon.size, lon.size, axis=1)
    if not np.isclose(float(weights.sum()), 1.0, atol=1e-12):
        raise AssertionError("Normalized spherical cell-area weights do not sum to one.")
    return weights


def _validate_mask_contract(
    year: str,
    horizon: int,
    causal: Dataset,
    masks_ds: Dataset,
    mask: np.ndarray,
    max_input_age: float,
    causal_path: Path,
    mask_path: Path,
) -> None:
    """Recompute the core mask definition from source fields and verify it."""
    input_valid = _plain_array(_require_variable(causal, "input_valid_mask", causal_path), np.uint8)
    target_valid = _plain_array(
        _require_variable(causal, f"target_valid_mask_h{horizon}", causal_path), np.uint8
    )
    input_age = _plain_array(
        _require_variable(causal, "input_age_since_latest_support_sols", causal_path), np.float64
    )
    target_tw = _plain_array(
        _require_variable(causal, f"target_cdodtw_sols_h{horizon}", causal_path), np.float64
    )
    target_nominal = _plain_array(
        _require_variable(causal, f"target_nominal_time_h{horizon}", causal_path), np.float64
    )
    issue_time = _plain_array(_require_variable(causal, "issue_time", causal_path), np.float64)

    input_values = _plain_array(_require_variable(causal, "input_cdod610_asof", causal_path), np.float64)
    target_values = _plain_array(
        _require_variable(causal, f"target_cdod610_h{horizon}", causal_path), np.float64
    )

    input_fresh_name = f"input_fresh_mask_max_age_{int(max_input_age)}d"
    target_future_name = f"target_future_only_mask_h{horizon}"
    usable_name = f"usable_pair_mask_h{horizon}_input_age_{int(max_input_age)}d"
    input_fresh = _plain_array(_require_variable(masks_ds, input_fresh_name, mask_path), np.uint8)
    target_future = _plain_array(_require_variable(masks_ds, target_future_name, mask_path), np.uint8)

    if not np.isin(mask, (0, 1)).all():
        raise ValueError(f"{year} h{horizon}: usable-pair mask contains values other than 0/1.")
    if not np.isin(input_fresh, (0, 1)).all() or not np.isin(target_future, (0, 1)).all():
        raise ValueError(f"{year} h{horizon}: input/target component mask is not binary.")

    expected_joint = ((input_fresh == 1) & (target_future == 1)).astype(np.uint8)
    if not np.array_equal(mask, expected_joint):
        raise ValueError(
            f"{year} h{horizon}: {usable_name} does not equal input-fresh AND target-future masks."
        )

    expected_input_fresh = (
        (input_valid == 1)
        & np.isfinite(input_age)
        & (input_age >= -FLOAT_TOL)
        & (input_age <= max_input_age + FLOAT_TOL)
        & np.isfinite(input_values)
    )
    if not np.array_equal(input_fresh.astype(bool), expected_input_fresh):
        mismatch = int(np.count_nonzero(input_fresh.astype(bool) != expected_input_fresh))
        raise ValueError(
            f"{year} h{horizon}: input freshness mask disagrees with causal input-age fields "
            f"at {mismatch:,} cells. Inspect build_forecast_sample_masks.py semantics."
        )

    target_support_start_lead = target_nominal[:, None, None] - 0.5 * target_tw - issue_time[:, None, None]
    expected_target_future = (
        (target_valid == 1)
        & np.isfinite(target_tw)
        & np.isfinite(target_values)
        & np.isfinite(target_support_start_lead)
        & (target_support_start_lead >= -FLOAT_TOL)
    )
    if not np.array_equal(target_future.astype(bool), expected_target_future):
        mismatch = int(np.count_nonzero(target_future.astype(bool) != expected_target_future))
        raise ValueError(
            f"{year} h{horizon}: target future-only mask disagrees with target support calculation "
            f"at {mismatch:,} cells. Check target mask generation assumptions."
        )

    if np.any((mask == 1) & ((input_valid != 1) | (target_valid != 1))):
        raise ValueError(f"{year} h{horizon}: usable mask includes an invalid input or target cell.")

    # The final issue times may not have a target map available at the requested
    # horizon. The causal builder represents those out-of-range target times as
    # NaN. np.allclose() returns False in the presence of NaN even when every
    # finite target lead is exactly correct; validate finite leads explicitly.
    if target_nominal.shape != issue_time.shape:
        raise ValueError(
            f"{year} h{horizon}: target_nominal_time has shape {target_nominal.shape}, "
            f"expected {issue_time.shape}."
        )

    lead = target_nominal - issue_time
    finite_lead = np.isfinite(lead)
    rows_with_valid_target = np.any(target_valid == 1, axis=(1, 2))

    if np.any(rows_with_valid_target & ~finite_lead):
        bad_rows = int(np.count_nonzero(rows_with_valid_target & ~finite_lead))
        raise ValueError(
            f"{year} h{horizon}: {bad_rows} issue-time rows contain valid target cells "
            "but have no finite nominal target time."
        )

    if not np.any(finite_lead):
        raise ValueError(
            f"{year} h{horizon}: no finite nominal target leads are available to validate."
        )

    finite_leads = lead[finite_lead]
    max_error = float(np.max(np.abs(finite_leads - float(horizon))))
    if max_error > 1e-5:
        raise ValueError(
            f"{year} h{horizon}: nominal target lead is not exactly {horizon} sols; "
            f"maximum finite-value deviation={max_error:.6g}."
        )


def _read_year(year_number: int, root: Path, max_input_age: int, horizons: tuple[int, ...]) -> YearAudit:
    year = f"MY{year_number}"
    causal_path = root / "data" / "processed" / "causal_daily" / f"{year}_causal_daily.nc"
    mask_path = root / "data" / "processed" / "forecast_sample_masks" / f"{year}_forecast_sample_masks.nc"

    for required in (causal_path, mask_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required input file not found: {required}")

    with Dataset(causal_path, "r") as causal, Dataset(mask_path, "r") as masks_ds:
        issue_time = _plain_array(_require_variable(causal, "issue_time", causal_path), np.float64)
        issue_ls = _plain_array(_require_variable(causal, "issue_solar_longitude", causal_path), np.float64)
        latitude = _plain_array(_require_variable(causal, "latitude", causal_path), np.float64)
        longitude = _plain_array(_require_variable(causal, "longitude", causal_path), np.float64)

        expected_shape = (issue_time.size, latitude.size, longitude.size)
        for label, ds in (("causal", causal), ("mask", masks_ds)):
            for dim_name, expected_size in (
                ("issue_time", issue_time.size),
                ("latitude", latitude.size),
                ("longitude", longitude.size),
            ):
                if dim_name not in ds.dimensions or len(ds.dimensions[dim_name]) != expected_size:
                    raise ValueError(
                        f"{year}: {label} file dimension {dim_name!r} does not match {expected_size}."
                    )

        mask_issue = _plain_array(_require_variable(masks_ds, "issue_time", mask_path), np.float64)
        mask_lat = _plain_array(_require_variable(masks_ds, "latitude", mask_path), np.float64)
        mask_lon = _plain_array(_require_variable(masks_ds, "longitude", mask_path), np.float64)
        for label, left, right in (
            ("issue_time", issue_time, mask_issue),
            ("latitude", latitude, mask_lat),
            ("longitude", longitude, mask_lon),
        ):
            if left.shape != right.shape or not np.allclose(left, right, rtol=0, atol=1e-8):
                raise ValueError(f"{year}: causal and mask {label} coordinates do not match.")

        if issue_ls.shape != issue_time.shape or not np.all(np.isfinite(issue_ls)):
            raise ValueError(f"{year}: issue_solar_longitude is missing or non-finite.")
        if np.any(issue_ls < -1e-6) or np.any(issue_ls > 360.0 + 1e-6):
            raise ValueError(f"{year}: issue_solar_longitude contains values outside [0, 360].")

        area_weights = _spherical_area_weights(latitude, longitude)
        area_coverage: dict[int, np.ndarray] = {}
        valid_cells: dict[int, np.ndarray] = {}
        usable_masks: dict[int, np.ndarray] = {}

        version = str(getattr(causal, "source_dataset_version", "unknown"))
        instruments = str(getattr(causal, "source_instruments_year_level", "unknown"))
        source_file = str(getattr(causal, "source_file", "unknown"))

        for horizon in horizons:
            mask_name = f"usable_pair_mask_h{horizon}_input_age_{max_input_age}d"
            mask = _plain_array(_require_variable(masks_ds, mask_name, mask_path), np.uint8)
            if mask.shape != expected_shape:
                raise ValueError(f"{year} h{horizon}: {mask_name} shape {mask.shape} != {expected_shape}.")
            _validate_mask_contract(
                year, horizon, causal, masks_ds, mask, float(max_input_age), causal_path, mask_path
            )
            usable = mask.astype(bool, copy=False)
            coverage = np.einsum("tij,ij->t", usable, area_weights, optimize=True) * 100.0
            counts = usable.reshape(usable.shape[0], -1).sum(axis=1).astype(np.int64)
            area_coverage[horizon] = coverage.astype(np.float64)
            valid_cells[horizon] = counts
            usable_masks[horizon] = mask

        return YearAudit(
            year=year,
            causal_path=causal_path,
            mask_path=mask_path,
            dataset_version=version,
            instruments=instruments,
            source_file=source_file,
            issue_time=issue_time,
            issue_ls=np.mod(issue_ls, 360.0),
            latitude=latitude,
            longitude=longitude,
            area_weights=area_weights,
            masks=usable_masks,
            area_coverage=area_coverage,
            valid_cells=valid_cells,
        )


def _safe_stats(values: np.ndarray) -> tuple[float, float, float, float]:
    if values.size == 0:
        return (math.nan, math.nan, math.nan, math.nan)
    return (
        float(np.mean(values)),
        float(np.median(values)),
        float(np.percentile(values, 10)),
        float(np.percentile(values, 90)),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            clean = {}
            for key in fieldnames:
                value = row.get(key)
                if isinstance(value, (np.integer,)):
                    value = int(value)
                elif isinstance(value, (np.floating,)):
                    value = float(value)
                clean[key] = value
            writer.writerow(clean)


def _build_outputs(
    audits: list[YearAudit],
    horizons: tuple[int, ...],
    max_input_age: int,
    bin_width: float,
    output_dir: Path,
) -> dict[str, Any]:
    n_bins = int(round(360.0 / bin_width))
    if not np.isclose(n_bins * bin_width, 360.0, atol=1e-8):
        raise ValueError("Solar-longitude bin width must divide 360 degrees exactly.")

    per_issue_rows: list[dict[str, Any]] = []
    by_year_bin_rows: list[dict[str, Any]] = []
    annual_rows: list[dict[str, Any]] = []
    pooled_rows: list[dict[str, Any]] = []

    for audit in audits:
        bins = np.floor(audit.issue_ls / bin_width).astype(int)
        bins = np.clip(bins, 0, n_bins - 1)
        for horizon in horizons:
            coverage = audit.area_coverage[horizon]
            valid_cells = audit.valid_cells[horizon]
            mask = audit.masks[horizon]
            for idx in range(audit.issue_time.size):
                bin_idx = int(bins[idx])
                per_issue_rows.append({
                    "martian_year": audit.year,
                    "dataset_version": audit.dataset_version,
                    "source_instruments_year_level": audit.instruments,
                    "horizon_sols": horizon,
                    "max_input_age_sols": max_input_age,
                    "issue_index": idx,
                    "issue_time_sols": float(audit.issue_time[idx]),
                    "issue_solar_longitude_deg": float(audit.issue_ls[idx]),
                    "ls_bin_lower_deg": float(bin_idx * bin_width),
                    "ls_bin_upper_deg": float((bin_idx + 1) * bin_width),
                    "area_coverage_percent": float(coverage[idx]),
                    "valid_grid_cells": int(valid_cells[idx]),
                    "has_any_valid_cells": int(valid_cells[idx] > 0),
                })

            annual_mean, annual_median, annual_p10, annual_p90 = _safe_stats(coverage)
            annual_rows.append({
                "martian_year": audit.year,
                "dataset_version": audit.dataset_version,
                "source_instruments_year_level": audit.instruments,
                "horizon_sols": horizon,
                "max_input_age_sols": max_input_age,
                "total_issue_times": int(coverage.size),
                "issue_times_with_any_valid_cells": int(np.count_nonzero(valid_cells > 0)),
                "zero_coverage_issue_times": int(np.count_nonzero(valid_cells == 0)),
                "mean_area_coverage_percent": annual_mean,
                "median_area_coverage_percent": annual_median,
                "p10_area_coverage_percent": annual_p10,
                "p90_area_coverage_percent": annual_p90,
                "valid_issue_cell_pairs": int(mask.sum(dtype=np.int64)),
            })

            for bin_idx in range(n_bins):
                selected = bins == bin_idx
                values = coverage[selected]
                cells = valid_cells[selected]
                mean_cov, median_cov, p10_cov, p90_cov = _safe_stats(values)
                by_year_bin_rows.append({
                    "martian_year": audit.year,
                    "dataset_version": audit.dataset_version,
                    "source_instruments_year_level": audit.instruments,
                    "horizon_sols": horizon,
                    "max_input_age_sols": max_input_age,
                    "ls_bin_lower_deg": float(bin_idx * bin_width),
                    "ls_bin_upper_deg": float((bin_idx + 1) * bin_width),
                    "issue_times_in_bin": int(np.count_nonzero(selected)),
                    "issue_times_with_any_valid_cells": int(np.count_nonzero(cells > 0)),
                    "zero_coverage_issue_times": int(np.count_nonzero(cells == 0)),
                    "mean_area_coverage_percent": mean_cov,
                    "median_area_coverage_percent": median_cov,
                    "p10_area_coverage_percent": p10_cov,
                    "p90_area_coverage_percent": p90_cov,
                    "valid_issue_cell_pairs": int(mask[selected].sum(dtype=np.int64)),
                })

    # Equal-weight across Martian years for each seasonal bin. This avoids a
    # larger grid or a year with more issue times dominating the cross-year
    # climatological comparison. Empty year/bin combinations are excluded.
    for horizon in horizons:
        for bin_idx in range(n_bins):
            vals = np.asarray([
                row["mean_area_coverage_percent"]
                for row in by_year_bin_rows
                if row["horizon_sols"] == horizon
                and row["ls_bin_lower_deg"] == float(bin_idx * bin_width)
                and row["issue_times_in_bin"] > 0
            ], dtype=np.float64)
            n_years = int(vals.size)
            pooled_rows.append({
                "horizon_sols": horizon,
                "max_input_age_sols": max_input_age,
                "ls_bin_lower_deg": float(bin_idx * bin_width),
                "ls_bin_upper_deg": float((bin_idx + 1) * bin_width),
                "years_with_issue_times": n_years,
                "equal_year_mean_area_coverage_percent": float(np.mean(vals)) if n_years else math.nan,
                "lowest_year_mean_area_coverage_percent": float(np.min(vals)) if n_years else math.nan,
                "highest_year_mean_area_coverage_percent": float(np.max(vals)) if n_years else math.nan,
                "std_across_year_mean_area_coverage_percentage_points": float(np.std(vals, ddof=0)) if n_years else math.nan,
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "seasonal_coverage_by_issue_time.csv",
        per_issue_rows,
        ["martian_year", "dataset_version", "source_instruments_year_level", "horizon_sols",
         "max_input_age_sols", "issue_index", "issue_time_sols", "issue_solar_longitude_deg",
         "ls_bin_lower_deg", "ls_bin_upper_deg", "area_coverage_percent", "valid_grid_cells",
         "has_any_valid_cells"],
    )
    _write_csv(
        output_dir / "seasonal_coverage_by_year_ls_bin.csv",
        by_year_bin_rows,
        ["martian_year", "dataset_version", "source_instruments_year_level", "horizon_sols",
         "max_input_age_sols", "ls_bin_lower_deg", "ls_bin_upper_deg", "issue_times_in_bin",
         "issue_times_with_any_valid_cells", "zero_coverage_issue_times", "mean_area_coverage_percent",
         "median_area_coverage_percent", "p10_area_coverage_percent", "p90_area_coverage_percent",
         "valid_issue_cell_pairs"],
    )
    _write_csv(
        output_dir / "seasonal_coverage_annual_summary.csv",
        annual_rows,
        ["martian_year", "dataset_version", "source_instruments_year_level", "horizon_sols",
         "max_input_age_sols", "total_issue_times", "issue_times_with_any_valid_cells",
         "zero_coverage_issue_times", "mean_area_coverage_percent", "median_area_coverage_percent",
         "p10_area_coverage_percent", "p90_area_coverage_percent", "valid_issue_cell_pairs"],
    )
    _write_csv(
        output_dir / "seasonal_coverage_equal_year_seasonal_summary.csv",
        pooled_rows,
        ["horizon_sols", "max_input_age_sols", "ls_bin_lower_deg", "ls_bin_upper_deg",
         "years_with_issue_times", "equal_year_mean_area_coverage_percent",
         "lowest_year_mean_area_coverage_percent", "highest_year_mean_area_coverage_percent",
         "std_across_year_mean_area_coverage_percentage_points"],
    )

    # Plot annual seasonal coverage as a year-by-Ls heatmap and as per-year lines.
    year_labels = [audit.year for audit in audits]
    ls_labels = [f"{int(i * bin_width)}–{int((i + 1) * bin_width)}°" for i in range(n_bins)]
    for horizon in horizons:
        matrix = np.full((len(audits), n_bins), np.nan, dtype=np.float64)
        for yi, year in enumerate(year_labels):
            for row in by_year_bin_rows:
                if row["martian_year"] == year and row["horizon_sols"] == horizon:
                    bi = int(round(row["ls_bin_lower_deg"] / bin_width))
                    if row["issue_times_in_bin"] > 0:
                        matrix[yi, bi] = row["mean_area_coverage_percent"]

        fig, ax = plt.subplots(figsize=(14, 7))
        im = ax.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=100)
        ax.set_title(
            f"DUSTWATCH MARS: seasonal usable-sample coverage (+{horizon} sols, input age ≤{max_input_age} sols)"
        )
        ax.set_xlabel("Issue-time solar longitude bin")
        ax.set_ylabel("Martian year")
        ax.set_xticks(np.arange(n_bins))
        ax.set_xticklabels(ls_labels, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(year_labels)))
        ax.set_yticklabels(year_labels)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Mean area coverage (%)")
        ax.text(
            0.0, -0.24,
            "Each cell is the mean of issue-time area coverage values in that year/Ls bin; "
            "empty bins are blank. Spherical latitude-band area weights; native grids retained.",
            transform=ax.transAxes, fontsize=8, va="top"
        )
        fig.tight_layout()
        fig.savefig(output_dir / f"seasonal_coverage_heatmap_h{horizon}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(14, 7))
        x = np.arange(n_bins)
        for yi, year in enumerate(year_labels):
            ax.plot(x, matrix[yi], marker="o", linewidth=1.4, markersize=3, label=year)
        ax.set_title(
            f"DUSTWATCH MARS: seasonal coverage by Martian year (+{horizon} sols)"
        )
        ax.set_xlabel("Issue-time solar longitude bin")
        ax.set_ylabel("Mean area coverage (%)")
        ax.set_ylim(0, 100)
        ax.set_xticks(x)
        ax.set_xticklabels(ls_labels, rotation=45, ha="right")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.42))
        fig.tight_layout()
        fig.savefig(output_dir / f"seasonal_coverage_by_year_h{horizon}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Cross-year equal-weighted seasonal comparison.
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(n_bins)
    for horizon in horizons:
        rows = [r for r in pooled_rows if r["horizon_sols"] == horizon]
        means = np.asarray([r["equal_year_mean_area_coverage_percent"] for r in rows], dtype=float)
        ax.plot(x, means, marker="o", linewidth=2, label=f"+{horizon} sols")
    ax.set_title("DUSTWATCH MARS: equal-year seasonal coverage summary")
    ax.set_xlabel("Issue-time solar longitude bin")
    ax.set_ylabel("Equal-year mean area coverage (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels(ls_labels, rotation=45, ha="right")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "seasonal_coverage_equal_year_summary.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    manifest = {
        "project": "DUSTWATCH MARS",
        "script": "audit_seasonal_coverage.py",
        "script_version": SCRIPT_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "martian_years": year_labels,
        "forecast_horizons_sols": list(horizons),
        "maximum_input_age_sols": max_input_age,
        "solar_longitude_bin_width_degrees": bin_width,
        "seasonal_bin_assignment": "issue_solar_longitude; bins are [lower, upper), with 360 degrees wrapped to 0 degrees",
        "sample_mask_definition": "usable_pair_mask = input_fresh_mask AND target_future_only_mask, verified against causal source fields",
        "input_freshness_definition": "0 <= input_age_since_latest_support_sols <= maximum_input_age_sols",
        "target_future_definition": "target_nominal_time - target_cdodtw_sols/2 >= issue_time under the centred-IWB-window assumption",
        "area_weighting": "exact spherical latitude-band area from midpoint-derived cell bounds; uniform global longitude spacing validated",
        "cross_year_summary": "equal-weight mean across Martian years for each Ls bin; empty year/bin combinations excluded",
        "native_grid_policy": "no regridding, interpolation, gap filling, or spatial smoothing",
        "input_files": [
            {
                "martian_year": audit.year,
                "causal_dataset": str(audit.causal_path.as_posix()),
                "forecast_mask_dataset": str(audit.mask_path.as_posix()),
                "dataset_version": audit.dataset_version,
                "source_file": audit.source_file,
                "instruments_year_level": audit.instruments,
                "grid_shape": [int(audit.latitude.size), int(audit.longitude.size)],
            }
            for audit in audits
        ],
        "scientific_limitations": [
            "The temporal support calculation assumes centred IWB windows; it is not proof of real-time spacecraft downlink availability.",
            "The target maps are retrospective IWB products and are not instantaneous ground truth.",
            "Instrument provenance is year-level; per-grid-cell instrument contribution is not identified here.",
            "Area coverage describes spatial availability, not statistical independence of samples or forecast skill.",
        ],
    }
    with (output_dir / "seasonal_coverage_audit_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    return {
        "per_issue_rows": len(per_issue_rows),
        "year_bin_rows": len(by_year_bin_rows),
        "annual_rows": len(annual_rows),
        "pooled_rows": len(pooled_rows),
        "annual_summary": annual_rows,
        "pooled_summary": pooled_rows,
        "manifest": manifest,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit seasonal area coverage of DUSTWATCH MARS forecast sample masks."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root (default: current directory).")
    parser.add_argument(
        "--years", type=str, default="24-33",
        help="Inclusive MY range, e.g. 24-33 (default: 24-33).",
    )
    parser.add_argument("--max-input-age", type=int, default=3, choices=(1, 3, 5))
    parser.add_argument("--horizons", type=str, default="3,5", help="Comma-separated horizons; default 3,5.")
    parser.add_argument("--bin-width", type=float, default=DEFAULT_LS_BIN_WIDTH)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("reports") / "seasonal_coverage",
        help="Output directory relative to project root unless absolute.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {root}")

    try:
        start_year, end_year = (int(part) for part in args.years.split("-", maxsplit=1))
    except Exception as exc:
        raise ValueError("--years must look like 24-33.") from exc
    if start_year < 1 or end_year < start_year:
        raise ValueError("Invalid Martian-year range.")
    years = list(range(start_year, end_year + 1))

    try:
        horizons = tuple(sorted({int(part.strip()) for part in args.horizons.split(",") if part.strip()}))
    except ValueError as exc:
        raise ValueError("--horizons must be comma-separated integers, e.g. 3,5.") from exc
    if not horizons or any(h not in (1, 3, 5) for h in horizons):
        raise ValueError("Supported forecast horizons are 1, 3 and 5 sols.")
    if args.bin_width <= 0 or args.bin_width > 360:
        raise ValueError("--bin-width must be greater than 0 and at most 360 degrees.")

    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    print("DUSTWATCH MARS — Seasonal Coverage Audit")
    print(f"Project root       : {root}")
    print(f"Martian years      : {', '.join(f'MY{y}' for y in years)}")
    print(f"Forecast horizons  : {', '.join(f'+{h}' for h in horizons)} sols")
    print(f"Maximum input age  : {args.max_input_age} sols")
    print(f"Ls bin width       : {args.bin_width:g} degrees")
    print(f"Output directory   : {output_dir}")
    print("\nLoading and independently checking input/mask contracts...")

    audits: list[YearAudit] = []
    for year_number in years:
        audit = _read_year(year_number, root, args.max_input_age, horizons)
        audits.append(audit)
        print(
            f"  {audit.year}: OK | grid={audit.latitude.size}x{audit.longitude.size} | "
            f"version={audit.dataset_version} | instruments={audit.instruments}"
        )

    results = _build_outputs(
        audits=audits,
        horizons=horizons,
        max_input_age=args.max_input_age,
        bin_width=args.bin_width,
        output_dir=output_dir,
    )

    print("\nANNUAL AREA-COVERAGE SUMMARY")
    print("Year   Horizon  Mean %   P10 %    P90 %    Zero-coverage issue times")
    for row in results["annual_summary"]:
        print(
            f"{row['martian_year']:<6} +{row['horizon_sols']:<7} "
            f"{row['mean_area_coverage_percent']:>7.2f} "
            f"{row['p10_area_coverage_percent']:>7.2f} "
            f"{row['p90_area_coverage_percent']:>7.2f} "
            f"{row['zero_coverage_issue_times']:>8}/{row['total_issue_times']}"
        )

    print("\nEQUAL-YEAR SEASONAL COVERAGE")
    print("Horizon  Ls bin       Years  Mean %   Lowest %  Highest %")
    for row in results["pooled_summary"]:
        lo = row["ls_bin_lower_deg"]
        hi = row["ls_bin_upper_deg"]
        mean = row["equal_year_mean_area_coverage_percent"]
        low = row["lowest_year_mean_area_coverage_percent"]
        high = row["highest_year_mean_area_coverage_percent"]
        if math.isnan(mean):
            print(f"+{row['horizon_sols']:<7} {lo:>3.0f}-{hi:<3.0f}   {row['years_with_issue_times']:>3}     no issue times")
        else:
            print(
                f"+{row['horizon_sols']:<7} {lo:>3.0f}-{hi:<3.0f}   "
                f"{row['years_with_issue_times']:>3}   {mean:>7.2f}  {low:>8.2f}  {high:>9.2f}"
            )

    print("\nOUTPUTS")
    for name in (
        "seasonal_coverage_by_issue_time.csv",
        "seasonal_coverage_by_year_ls_bin.csv",
        "seasonal_coverage_annual_summary.csv",
        "seasonal_coverage_equal_year_seasonal_summary.csv",
        "seasonal_coverage_heatmap_h3.png",
        "seasonal_coverage_heatmap_h5.png",
        "seasonal_coverage_by_year_h3.png",
        "seasonal_coverage_by_year_h5.png",
        "seasonal_coverage_equal_year_summary.png",
        "seasonal_coverage_audit_manifest.json",
    ):
        path = output_dir / name
        if path.exists():
            print(f"  {path}")

    print("\nAUDIT PASSED. No input NetCDF files were modified.")
    print("Note: coverage is data availability, not forecast skill or independent sample count.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
