#!/usr/bin/env python3
"""Create a leakage-resistant, year-blocked experiment manifest for DUSTWATCH MARS.

This script reads the causal daily NetCDF datasets and forecast sample masks.
It does not alter either input dataset. It writes a split manifest and an
independent per-year sample inventory for the proposed experiment design.

Primary split (chronological):
  Training:   MY25-MY29
  Validation: MY30
  Test:       MY31-MY33
  Excluded:   MY24 (partial seasonal record)

Sensitivity split:
  Same validation/test years, but omit MY27 from training because its usable
  spatial coverage is much lower than the other years.

The split is a proposed design to freeze before model development. The test
years must not be used for model selection or hyperparameter tuning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

SCRIPT_VERSION = "1.0.0"
YEARS = [f"MY{year}" for year in range(24, 34)]
HORIZONS = (3, 5)
MAX_INPUT_AGE_SOLS = 3
PRIMARY_TRAIN = ["MY25", "MY26", "MY27", "MY28", "MY29"]
VALIDATION = ["MY30"]
TEST = ["MY31", "MY32", "MY33"]
EXCLUDED = {"MY24": "Partial-year record; source observations begin near Ls 105 degrees."}


def plain(var: Any, dtype: Any | None = None) -> np.ndarray:
    values = var[:]
    if np.ma.isMaskedArray(values):
        fill = 0 if dtype is not None and np.issubdtype(np.dtype(dtype), np.integer) else np.nan
        values = np.ma.filled(values, fill)
    arr = np.asarray(values)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def require_var(ds: Dataset, name: str, path: Path) -> Any:
    if name not in ds.variables:
        raise ValueError(f"Required variable '{name}' is missing from {path}")
    return ds.variables[name]


def attr_text(ds: Dataset, name: str, default: str = "") -> str:
    value = getattr(ds, name, default)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def spherical_area_weights(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Normalized spherical cell-area weights for a regular global lat/lon grid."""
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
        raise ValueError("Latitude/longitude must be one-dimensional coordinates with at least 2 cells.")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Latitude/longitude contains non-finite values.")
    if np.any(lat < -90.0 - 1e-8) or np.any(lat > 90.0 + 1e-8):
        raise ValueError("Latitude coordinate falls outside [-90, 90].")

    order = np.argsort(lat)
    sorted_lat = lat[order]
    dlat = np.diff(sorted_lat)
    if np.any(dlat <= 0) or not np.allclose(dlat, np.median(dlat), rtol=0, atol=1e-6):
        raise ValueError("Latitude centres are not unique and regularly spaced.")

    edges = np.empty(sorted_lat.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (sorted_lat[:-1] + sorted_lat[1:])
    edges[0] = max(-90.0, sorted_lat[0] - 0.5 * dlat[0])
    edges[-1] = min(90.0, sorted_lat[-1] + 0.5 * dlat[-1])
    if not np.isclose(edges[0], -90.0, atol=1e-4) or not np.isclose(edges[-1], 90.0, atol=1e-4):
        raise ValueError("Latitude grid does not span pole-to-pole under centre-derived bounds.")

    area_sorted = np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1]))
    if np.any(area_sorted <= 0):
        raise ValueError("Derived spherical latitude-band areas are not positive.")
    row_area = np.empty_like(area_sorted)
    row_area[order] = area_sorted

    lon_mod = np.mod(lon, 360.0)
    lon_sorted = np.sort(lon_mod)
    dlon = np.diff(np.concatenate([lon_sorted, [lon_sorted[0] + 360.0]]))
    if np.any(dlon <= 0) or not np.allclose(dlon, np.median(dlon), rtol=0, atol=1e-5):
        raise ValueError("Longitude grid is not globally uniform.")
    if not np.isclose(float(dlon.sum()), 360.0, atol=1e-5):
        raise ValueError("Longitude coordinates do not span exactly 360 degrees.")

    row_weights = row_area / row_area.sum()
    weights = np.repeat(row_weights[:, None] / lon.size, lon.size, axis=1)
    if not np.isclose(float(weights.sum()), 1.0, atol=1e-12):
        raise AssertionError("Normalized cell-area weights do not sum to one.")
    return weights


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def audit_year(root: Path, year: str, max_input_age: int, horizons: tuple[int, ...], hash_inputs: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    causal_path = root / "data" / "processed" / "causal_daily" / f"{year}_causal_daily.nc"
    mask_path = root / "data" / "processed" / "forecast_sample_masks" / f"{year}_forecast_sample_masks.nc"
    if not causal_path.is_file():
        raise FileNotFoundError(f"Missing causal dataset: {causal_path}")
    if not mask_path.is_file():
        raise FileNotFoundError(f"Missing forecast mask dataset: {mask_path}")

    rows: list[dict[str, Any]] = []
    with Dataset(causal_path, "r") as causal, Dataset(mask_path, "r") as masks:
        issue = plain(require_var(causal, "issue_time", causal_path), np.float64)
        lat = plain(require_var(causal, "latitude", causal_path), np.float64)
        lon = plain(require_var(causal, "longitude", causal_path), np.float64)
        mask_issue = plain(require_var(masks, "issue_time", mask_path), np.float64)
        mask_lat = plain(require_var(masks, "latitude", mask_path), np.float64)
        mask_lon = plain(require_var(masks, "longitude", mask_path), np.float64)

        if issue.ndim != 1 or not np.isfinite(issue).all() or np.any(np.diff(issue) <= 0):
            raise ValueError(f"{year}: issue_time must be finite, one-dimensional and strictly increasing.")
        if not np.allclose(issue, mask_issue, rtol=0, atol=1e-8):
            raise ValueError(f"{year}: causal and mask issue_time coordinates differ.")
        if not np.allclose(lat, mask_lat, rtol=0, atol=1e-8) or not np.allclose(lon, mask_lon, rtol=0, atol=1e-8):
            raise ValueError(f"{year}: causal and mask spatial coordinates differ.")

        expected_shape = (issue.size, lat.size, lon.size)
        area_weights = spherical_area_weights(lat, lon)
        version = attr_text(causal, "source_dataset_version", "unknown")
        instruments = attr_text(causal, "source_instruments_year_level", "unknown")
        source_file = attr_text(causal, "source_file", "unknown")
        source_title = attr_text(causal, "source_global_title", "")

        for horizon in horizons:
            mask_name = f"usable_pair_mask_h{horizon}_input_age_{max_input_age}d"
            mask = plain(require_var(masks, mask_name, mask_path), np.uint8)
            if mask.shape != expected_shape:
                raise ValueError(f"{year} h{horizon}: mask shape {mask.shape} != expected {expected_shape}.")
            if not np.isin(mask, (0, 1)).all():
                raise ValueError(f"{year} h{horizon}: joint mask is not binary.")

            # Re-check the component masks and their intersection, rather than
            # trusting only the precomputed joint mask.
            input_fresh_name = f"input_fresh_mask_max_age_{max_input_age}d"
            target_future_name = f"target_future_only_mask_h{horizon}"
            input_fresh = plain(require_var(masks, input_fresh_name, mask_path), np.uint8)
            target_future = plain(require_var(masks, target_future_name, mask_path), np.uint8)
            if input_fresh.shape != expected_shape or target_future.shape != expected_shape:
                raise ValueError(f"{year} h{horizon}: component mask has an unexpected shape.")
            if not np.isin(input_fresh, (0, 1)).all() or not np.isin(target_future, (0, 1)).all():
                raise ValueError(f"{year} h{horizon}: component mask contains values other than 0/1.")
            if not np.array_equal(mask, ((input_fresh == 1) & (target_future == 1)).astype(np.uint8)):
                raise ValueError(f"{year} h{horizon}: joint mask is not input-fresh AND target-future.")

            per_issue = np.sum(mask * area_weights[None, :, :], axis=(1, 2)) * 100.0
            valid_pairs = int(np.count_nonzero(mask))
            rows.append({
                "martian_year": year,
                "dataset_version": version,
                "instruments_year_level": instruments,
                "horizon_sols": horizon,
                "max_input_age_sols": max_input_age,
                "issue_time_count": int(issue.size),
                "issue_times_with_any_valid_cells": int(np.count_nonzero(np.any(mask == 1, axis=(1, 2)))),
                "zero_coverage_issue_times": int(np.count_nonzero(~np.any(mask == 1, axis=(1, 2)))),
                "valid_issue_cell_pairs": valid_pairs,
                "mean_area_coverage_percent": float(np.mean(per_issue)),
                "median_area_coverage_percent": float(np.median(per_issue)),
                "p10_area_coverage_percent": float(np.percentile(per_issue, 10)),
                "p90_area_coverage_percent": float(np.percentile(per_issue, 90)),
                "minimum_area_coverage_percent": float(np.min(per_issue)),
                "maximum_area_coverage_percent": float(np.max(per_issue)),
            })

        year_record: dict[str, Any] = {
            "martian_year": year,
            "source_file": source_file,
            "dataset_version": version,
            "instruments_year_level": instruments,
            "source_global_title": source_title,
            "issue_time_count": int(issue.size),
            "latitude_count": int(lat.size),
            "longitude_count": int(lon.size),
            "grid_shape": [int(lat.size), int(lon.size)],
            "latitude_min_deg": float(np.min(lat)),
            "latitude_max_deg": float(np.max(lat)),
            "longitude_min_deg": float(np.min(lon)),
            "longitude_max_deg": float(np.max(lon)),
            "causal_file": str(causal_path.relative_to(root)).replace("\\", "/"),
            "mask_file": str(mask_path.relative_to(root)).replace("\\", "/"),
            "causal_file_bytes": int(causal_path.stat().st_size),
            "mask_file_bytes": int(mask_path.stat().st_size),
        }
    if hash_inputs:
        year_record["causal_file_sha256"] = sha256_file(causal_path)
        year_record["mask_file_sha256"] = sha256_file(mask_path)
    return year_record, rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_split_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for year in YEARS:
        if year in EXCLUDED:
            role = "excluded_primary"
            reason = EXCLUDED[year]
        elif year in PRIMARY_TRAIN:
            role = "train_primary"
            reason = "Chronologically precedes validation and test years."
        elif year in VALIDATION:
            role = "validation_primary"
            reason = "Used for model selection and hyperparameter tuning; not training."
        elif year in TEST:
            role = "locked_test_primary"
            reason = "Final chronological holdout; do not use for model selection."
        else:
            raise AssertionError(f"Year {year} has no split assignment.")

        sensitivity_role = role
        sensitivity_reason = reason
        if year == "MY27":
            sensitivity_role = "excluded_sensitivity"
            sensitivity_reason = "Sensitivity analysis excludes MY27 due to low usable spatial coverage."

        rows.append({
            "martian_year": year,
            "primary_role": role,
            "primary_reason": reason,
            "sensitivity_role_without_MY27": sensitivity_role,
            "sensitivity_reason_without_MY27": sensitivity_reason,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--max-input-age", type=int, default=MAX_INPUT_AGE_SOLS)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    parser.add_argument("--hash-inputs", action="store_true", help="Also calculate SHA-256 hashes of all input NetCDF files.")
    args = parser.parse_args()

    root = args.project_root.resolve()
    horizons = tuple(sorted(set(args.horizons)))
    if args.max_input_age not in (1, 3, 5):
        parser.error("--max-input-age must be one of 1, 3 or 5 to match the generated mask variables.")
    if not horizons or any(h not in (1, 3, 5) for h in horizons):
        parser.error("--horizons must contain one or more of 1, 3, 5.")

    output_dir = root / "reports" / "experiment_design"
    output_dir.mkdir(parents=True, exist_ok=True)
    print("DUSTWATCH MARS — Experiment Split Manifest")
    print(f"Project root       : {root}")
    print(f"Input age cap      : {args.max_input_age} sols")
    print(f"Forecast horizons  : {', '.join('+' + str(h) for h in horizons)} sols")
    print(f"Primary training   : {', '.join(PRIMARY_TRAIN)}")
    print(f"Validation         : {', '.join(VALIDATION)}")
    print(f"Locked test        : {', '.join(TEST)}")
    print(f"Excluded           : {', '.join(EXCLUDED)}")
    print(f"Output directory   : {output_dir}")
    print("\nAuditing split inputs and constructing per-year sample inventory...")

    year_records: dict[str, dict[str, Any]] = {}
    inventory: list[dict[str, Any]] = []
    for year in YEARS:
        record, rows = audit_year(root, year, args.max_input_age, horizons, args.hash_inputs)
        year_records[year] = record
        inventory.extend(rows)
        print(
            f"  {year}: OK | grid={record['latitude_count']}x{record['longitude_count']} "
            f"| version={record['dataset_version']} | instruments={record['instruments_year_level']}"
        )

    split_rows = build_split_rows()
    write_csv(output_dir / "martian_year_split.csv", split_rows)
    write_csv(output_dir / "split_sample_inventory.csv", inventory)

    # Confirm the chosen primary partitions contain data for every requested horizon.
    for split_name, split_years in (("training", PRIMARY_TRAIN), ("validation", VALIDATION), ("test", TEST)):
        for horizon in horizons:
            selected = [r for r in inventory if r["martian_year"] in split_years and r["horizon_sols"] == horizon]
            if len(selected) != len(split_years):
                raise AssertionError(f"{split_name} h{horizon}: expected {len(split_years)} year rows, found {len(selected)}.")
            if not any(r["valid_issue_cell_pairs"] > 0 for r in selected):
                raise ValueError(f"{split_name} h{horizon}: no valid issue-cell pairs found.")

    manifest = {
        "project": "DUSTWATCH MARS",
        "manifest_version": SCRIPT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root_at_generation": str(root),
        "target_variable": "cdod610",
        "target_units": "Pa/Pa",
        "forecast_horizons_sols": list(horizons),
        "maximum_input_age_sols": args.max_input_age,
        "primary_split": {
            "strategy": "chronological Martian-year block holdout",
            "train_years": PRIMARY_TRAIN,
            "validation_years": VALIDATION,
            "locked_test_years": TEST,
            "excluded_years": EXCLUDED,
            "test_policy": "Do not use locked test years for model selection, feature selection or hyperparameter tuning.",
        },
        "sensitivity_split_excluding_MY27": {
            "train_years": [y for y in PRIMARY_TRAIN if y != "MY27"],
            "validation_years": VALIDATION,
            "locked_test_years": TEST,
            "purpose": "Measure whether low-coverage MY27 training data materially affects conclusions.",
        },
        "years": year_records,
        "sample_inventory": inventory,
        "methodology_notes": [
            "Splits are assigned by complete Martian year; no issue times from a year are divided across partitions.",
            "The usable sample mask is the intersection of the input-freshness mask and the wholly-future target mask at the same issue time and native grid cell.",
            "Area coverage is computed with spherical latitude-band cell-area weights and averaged over all issue times, including zero-coverage times.",
            "Native grids are retained. Raw valid issue-cell pair counts are not directly comparable across years with different grid resolutions.",
            "Adjacent issue times and neighbouring grid cells are correlated; valid issue-cell pair counts are not independent sample counts.",
            "MY24 is excluded from the primary split because it is a partial seasonal record.",
            "MY27 remains in primary training but is low-coverage; a sensitivity split excludes it.",
            "MY33 uses dataset version 2.1, while preceding years use version 2.0; report this version difference in test interpretation.",
            "Instrument provenance is year-level only, not per grid cell.",
            "Temporal validity follows the centred IWB-window support approximation documented in the causal dataset; it does not prove real-time downlink availability.",
            "Coverage is data availability, not forecast skill.",
        ],
        "input_files_hashed": bool(args.hash_inputs),
    }
    manifest_path = output_dir / "experiment_split_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("\nPRIMARY SPLIT INVENTORY")
    print(f"{'Split':<12} {'Years':<28} {'Horizon':>8} {'Mean area coverage by year':>29} {'Valid pairs':>16}")
    for split_name, split_years in (("Train", PRIMARY_TRAIN), ("Validation", VALIDATION), ("Test", TEST)):
        for horizon in horizons:
            selected = [r for r in inventory if r["martian_year"] in split_years and r["horizon_sols"] == horizon]
            mean_by_year = float(np.mean([r["mean_area_coverage_percent"] for r in selected]))
            total_pairs = int(sum(r["valid_issue_cell_pairs"] for r in selected))
            years_text = ",".join(split_years)
            print(f"{split_name:<12} {years_text:<28} +{horizon:>7} {mean_by_year:>28.2f}% {total_pairs:>16,}")

    print("\nOUTPUTS")
    print(f"  {output_dir / 'martian_year_split.csv'}")
    print(f"  {output_dir / 'split_sample_inventory.csv'}")
    print(f"  {manifest_path}")
    print("\nMANIFEST CREATED. Input NetCDF files were not modified.")
    print("Reminder: the test partition is locked and must remain unused during model development.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
