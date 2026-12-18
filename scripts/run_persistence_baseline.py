#!/usr/bin/env python3
"""Run a leakage-checked persistence baseline on the DUSTWATCH MARS validation year.

Persistence forecast:
    prediction(issue_time, cell, horizon) = latest causally available input_cdod610_asof

The script intentionally evaluates validation year MY30 only. It does not open
or read the locked test years MY31-MY33. It reads, but never modifies, the
causal daily dataset, forecast-sample masks, and experiment split manifest.

Metrics are reported both as pooled grid-time scores and as issue-time-equal
summaries. Spatial area weights use spherical latitude-band areas derived from
the native latitude coordinate. The native grid is not regridded.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_VERSION = "1.0.0"
VALIDATION_YEAR = "MY30"
EXPECTED_TRAIN_YEARS = ["MY25", "MY26", "MY27", "MY28", "MY29"]
EXPECTED_VALIDATION_YEARS = [VALIDATION_YEAR]
EXPECTED_TEST_YEARS = ["MY31", "MY32", "MY33"]
HORIZONS = (3, 5)
MAX_INPUT_AGE_SOLS = 3
EPSILON = 1e-8


def read_array(ds: Dataset, name: str, *, dtype: Any = np.float64) -> np.ndarray:
    if name not in ds.variables:
        raise ValueError(f"Required variable '{name}' is missing.")
    values = ds.variables[name][:]
    if np.ma.isMaskedArray(values):
        fill_value = 0 if np.issubdtype(np.dtype(dtype), np.integer) else np.nan
        values = np.ma.filled(values, fill_value)
    return np.asarray(values, dtype=dtype)


def attr_text(ds: Dataset, name: str, default: str = "") -> str:
    value = getattr(ds, name, default)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def spherical_area_weights(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Return normalized spherical cell-area weights for a global regular grid."""
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
        raise ValueError("Latitude and longitude must be 1-D coordinates with at least two cells each.")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Spatial coordinates contain non-finite values.")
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
        raise ValueError("Latitude coordinate does not define a pole-to-pole grid under centre-derived bounds.")
    band_area = np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1]))
    if np.any(band_area <= 0):
        raise ValueError("Derived spherical latitude-band areas are not positive.")
    row_area = np.empty_like(band_area)
    row_area[order] = band_area

    lon_mod = np.mod(lon, 360.0)
    lon_sorted = np.sort(lon_mod)
    dlon = np.diff(np.concatenate([lon_sorted, [lon_sorted[0] + 360.0]]))
    if np.any(dlon <= 0) or not np.allclose(dlon, np.median(dlon), rtol=0, atol=1e-5):
        raise ValueError("Longitude coordinate is not unique and globally uniform.")
    if not np.isclose(float(dlon.sum()), 360.0, atol=1e-5):
        raise ValueError("Longitude coordinate does not span 360 degrees.")

    row_weights = row_area / row_area.sum()
    weights = np.repeat(row_weights[:, None] / lon.size, lon.size, axis=1)
    if not np.isclose(float(weights.sum()), 1.0, atol=1e-12):
        raise AssertionError("Normalized spherical cell-area weights do not sum to one.")
    return weights


def smape_percent(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    denom = np.abs(y_true) + np.abs(y_pred)
    result = np.zeros_like(denom, dtype=np.float64)
    np.divide(2.0 * np.abs(y_pred - y_true) * 100.0, denom, out=result, where=denom > EPSILON)
    return result


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    denominator = float(np.sum(weights))
    if denominator <= 0:
        return float("nan")
    return float(np.sum(values * weights) / denominator)


def metric_bundle(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    error = y_pred - y_true
    abs_error = np.abs(error)
    return {
        "mae": weighted_mean(abs_error, weights),
        "rmse": math.sqrt(weighted_mean(error * error, weights)),
        "smape_percent": weighted_mean(smape_percent(y_true, y_pred), weights),
        "bias_pred_minus_obs": weighted_mean(error, weights),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def validate_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Experiment manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    split = manifest.get("primary_split", {})
    if split.get("train_years") != EXPECTED_TRAIN_YEARS:
        raise ValueError("Manifest training years do not match the approved MY25-MY29 split.")
    if split.get("validation_years") != EXPECTED_VALIDATION_YEARS:
        raise ValueError("Manifest validation year is not exactly MY30.")
    if split.get("locked_test_years") != EXPECTED_TEST_YEARS:
        raise ValueError("Manifest locked test years do not match MY31-MY33.")
    if int(manifest.get("maximum_input_age_sols", -1)) != MAX_INPUT_AGE_SOLS:
        raise ValueError("Manifest input-age cap is not three sols.")
    if set(manifest.get("forecast_horizons_sols", [])) != set(HORIZONS):
        raise ValueError("Manifest horizons do not match +3 and +5 sols.")
    return manifest


def run_validation_year(root: Path, output_dir: Path, manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise RuntimeError("netCDF4 is required. Install it in the active virtual environment with: python -m pip install netCDF4") from exc

    year = VALIDATION_YEAR
    causal_path = root / "data" / "processed" / "causal_daily" / f"{year}_causal_daily.nc"
    mask_path = root / "data" / "processed" / "forecast_sample_masks" / f"{year}_forecast_sample_masks.nc"
    if not causal_path.is_file():
        raise FileNotFoundError(f"Missing causal validation dataset: {causal_path}")
    if not mask_path.is_file():
        raise FileNotFoundError(f"Missing validation sample-mask dataset: {mask_path}")

    summary_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []

    with Dataset(causal_path, "r") as causal, Dataset(mask_path, "r") as masks:
        issue_time = read_array(causal, "issue_time")
        issue_soy = read_array(causal, "issue_soy")
        issue_ls = read_array(causal, "issue_solar_longitude")
        latitude = read_array(causal, "latitude")
        longitude = read_array(causal, "longitude")
        mask_issue = read_array(masks, "issue_time")
        mask_latitude = read_array(masks, "latitude")
        mask_longitude = read_array(masks, "longitude")

        if issue_time.ndim != 1 or not np.isfinite(issue_time).all() or np.any(np.diff(issue_time) <= 0):
            raise ValueError("Validation issue_time must be finite and strictly increasing.")
        if not np.allclose(issue_time, mask_issue, rtol=0, atol=1e-8):
            raise ValueError("Causal and mask issue_time coordinates differ.")
        if not np.allclose(latitude, mask_latitude, rtol=0, atol=1e-8):
            raise ValueError("Causal and mask latitude coordinates differ.")
        if not np.allclose(longitude, mask_longitude, rtol=0, atol=1e-8):
            raise ValueError("Causal and mask longitude coordinates differ.")
        if issue_soy.shape != issue_time.shape or issue_ls.shape != issue_time.shape:
            raise ValueError("Issue-time metadata variables have inconsistent shapes.")
        expected_shape = (issue_time.size, latitude.size, longitude.size)
        area_weights = spherical_area_weights(latitude, longitude)

        input_cdod = read_array(causal, "input_cdod610_asof")
        input_valid = read_array(causal, "input_valid_mask", dtype=np.uint8)
        input_age = read_array(causal, "input_age_since_latest_support_sols")
        if input_cdod.shape != expected_shape or input_valid.shape != expected_shape or input_age.shape != expected_shape:
            raise ValueError("Input arrays do not match (issue_time, latitude, longitude).")
        if not np.isin(input_valid, (0, 1)).all():
            raise ValueError("input_valid_mask is not binary.")

        if "sample_inventory" not in manifest:
            raise ValueError("Manifest does not contain its sample inventory.")
        inv = [r for r in manifest["sample_inventory"] if r["martian_year"] == year]
        if len(inv) != len(HORIZONS):
            raise ValueError("Manifest does not contain exactly two MY30 horizon inventory rows.")

        source_version = attr_text(causal, "source_dataset_version", "unknown")
        source_instruments = attr_text(causal, "source_instruments_year_level", "unknown")

        for horizon in HORIZONS:
            target_name = f"target_cdod610_h{horizon}"
            target_unc_name = f"target_cdod610_uncertainty_h{horizon}"
            target_tw_name = f"target_cdodtw_sols_h{horizon}"
            target_valid_name = f"target_valid_mask_h{horizon}"
            nominal_name = f"target_nominal_time_h{horizon}"
            target_ls_name = f"target_solar_longitude_h{horizon}"

            target = read_array(causal, target_name)
            target_unc = read_array(causal, target_unc_name)
            target_tw = read_array(causal, target_tw_name)
            target_valid = read_array(causal, target_valid_name, dtype=np.uint8)
            target_nominal = read_array(causal, nominal_name)
            target_ls = read_array(causal, target_ls_name)

            joint_name = f"usable_pair_mask_h{horizon}_input_age_{MAX_INPUT_AGE_SOLS}d"
            fresh_name = f"input_fresh_mask_max_age_{MAX_INPUT_AGE_SOLS}d"
            future_name = f"target_future_only_mask_h{horizon}"
            support_lead_name = f"target_support_start_lead_sols_h{horizon}"
            joint = read_array(masks, joint_name, dtype=np.uint8)
            fresh = read_array(masks, fresh_name, dtype=np.uint8)
            future = read_array(masks, future_name, dtype=np.uint8)
            support_start_lead = read_array(masks, support_lead_name)

            for variable_name, array in ((target_name, target), (target_unc_name, target_unc),
                                         (target_tw_name, target_tw), (target_valid_name, target_valid),
                                         (joint_name, joint), (fresh_name, fresh), (future_name, future),
                                         (support_lead_name, support_start_lead)):
                if array.shape != expected_shape:
                    raise ValueError(f"{year} h{horizon}: {variable_name} shape {array.shape} != expected {expected_shape}.")
            if target_nominal.shape != issue_time.shape or target_ls.shape != issue_time.shape:
                raise ValueError(f"{year} h{horizon}: target time coordinates have incorrect shapes.")
            for name, arr in ((target_valid_name, target_valid), (joint_name, joint),
                              (fresh_name, fresh), (future_name, future)):
                if not np.isin(arr, (0, 1)).all():
                    raise ValueError(f"{year} h{horizon}: {name} is not binary.")

            valid_target_times = np.any(target_valid == 1, axis=(1, 2))
            finite_nominal = np.isfinite(target_nominal)
            if np.any(valid_target_times & ~finite_nominal):
                raise ValueError(f"{year} h{horizon}: valid target cells exist on rows without a finite target nominal time.")
            lead = target_nominal - issue_time
            finite_lead = np.isfinite(lead)
            if not finite_lead.any() or not np.allclose(lead[finite_lead], float(horizon), rtol=0, atol=1e-5):
                max_error = float(np.max(np.abs(lead[finite_lead] - horizon))) if finite_lead.any() else float("nan")
                raise ValueError(f"{year} h{horizon}: target nominal lead is not {horizon} sols (maximum finite-value deviation={max_error:.6g}).")

            recomputed_fresh = (
                (input_valid == 1)
                & np.isfinite(input_cdod)
                & np.isfinite(input_age)
                & (input_age >= -1e-6)
                & (input_age <= MAX_INPUT_AGE_SOLS + 1e-6)
            ).astype(np.uint8)
            if not np.array_equal(fresh, recomputed_fresh):
                raise ValueError(f"{year} h{horizon}: input freshness mask does not match input validity and support-age rules.")

            recomputed_future = (
                (target_valid == 1)
                & np.isfinite(target)
                & np.isfinite(target_tw)
                & np.isfinite(support_start_lead)
                & (support_start_lead >= -1e-5)
            ).astype(np.uint8)
            if not np.array_equal(future, recomputed_future):
                raise ValueError(f"{year} h{horizon}: future-only target mask does not match target support-start rule.")
            if not np.array_equal(joint, ((fresh == 1) & (future == 1)).astype(np.uint8)):
                raise ValueError(f"{year} h{horizon}: joint mask is not the intersection of input-fresh and future-only masks.")

            selected = joint == 1
            if not selected.any():
                raise ValueError(f"{year} h{horizon}: validation has no usable samples.")
            if not np.isfinite(input_cdod[selected]).all() or not np.isfinite(target[selected]).all():
                raise ValueError(f"{year} h{horizon}: selected samples contain non-finite prediction or target values.")
            if np.any(input_cdod[selected] < -1e-6) or np.any(target[selected] < -1e-6):
                raise ValueError(f"{year} h{horizon}: valid CDOD values contain negative values.")
            if np.any(input_age[selected] < -1e-6) or np.any(input_age[selected] > MAX_INPUT_AGE_SOLS + 1e-6):
                raise ValueError(f"{year} h{horizon}: selected input ages violate the freshness cap.")
            if np.any(support_start_lead[selected] < -1e-5):
                raise ValueError(f"{year} h{horizon}: selected target support overlaps the forecast issue time.")

            # One-dimensional cell-area weights broadcast across issue times.
            flat_cell_weights = area_weights.ravel()
            per_issue_weighted_metrics: list[dict[str, float]] = []
            per_issue_unweighted_metrics: list[dict[str, float]] = []
            pooled_true: list[np.ndarray] = []
            pooled_pred: list[np.ndarray] = []
            pooled_weights: list[np.ndarray] = []
            total_valid_cells = 0
            total_area_time = 0.0

            for i in range(issue_time.size):
                valid = selected[i].ravel()
                count = int(np.count_nonzero(valid))
                coverage_fraction = float(np.sum(flat_cell_weights[valid]))
                total_valid_cells += count
                total_area_time += coverage_fraction
                if count == 0:
                    issue_rows.append({
                        "martian_year": year,
                        "horizon_sols": horizon,
                        "issue_index": i,
                        "issue_time_sols": float(issue_time[i]),
                        "issue_soy": float(issue_soy[i]) if np.isfinite(issue_soy[i]) else "",
                        "issue_solar_longitude_deg": float(issue_ls[i]) if np.isfinite(issue_ls[i]) else "",
                        "target_solar_longitude_deg": float(target_ls[i]) if np.isfinite(target_ls[i]) else "",
                        "valid_cells": 0,
                        "area_coverage_percent": 0.0,
                        "area_weighted_mae": "",
                        "area_weighted_rmse": "",
                        "area_weighted_smape_percent": "",
                        "area_weighted_bias": "",
                    })
                    continue

                y = target[i].ravel()[valid].astype(np.float64, copy=False)
                p = input_cdod[i].ravel()[valid].astype(np.float64, copy=False)
                w = flat_cell_weights[valid]
                weighted_metrics = metric_bundle(y, p, w)
                unweighted_metrics = metric_bundle(y, p, np.ones_like(w))
                per_issue_weighted_metrics.append(weighted_metrics)
                per_issue_unweighted_metrics.append(unweighted_metrics)
                pooled_true.append(y)
                pooled_pred.append(p)
                pooled_weights.append(w)
                issue_rows.append({
                    "martian_year": year,
                    "horizon_sols": horizon,
                    "issue_index": i,
                    "issue_time_sols": float(issue_time[i]),
                    "issue_soy": float(issue_soy[i]) if np.isfinite(issue_soy[i]) else "",
                    "issue_solar_longitude_deg": float(issue_ls[i]) if np.isfinite(issue_ls[i]) else "",
                    "target_solar_longitude_deg": float(target_ls[i]) if np.isfinite(target_ls[i]) else "",
                    "valid_cells": count,
                    "area_coverage_percent": coverage_fraction * 100.0,
                    "area_weighted_mae": weighted_metrics["mae"],
                    "area_weighted_rmse": weighted_metrics["rmse"],
                    "area_weighted_smape_percent": weighted_metrics["smape_percent"],
                    "area_weighted_bias": weighted_metrics["bias_pred_minus_obs"],
                })

            if not pooled_true:
                raise ValueError(f"{year} h{horizon}: no issue time contains any usable sample.")
            y_all = np.concatenate(pooled_true)
            p_all = np.concatenate(pooled_pred)
            w_all = np.concatenate(pooled_weights)
            pooled_area_metrics = metric_bundle(y_all, p_all, w_all)
            pooled_unweighted_metrics = metric_bundle(y_all, p_all, np.ones_like(w_all))

            def mean_metric(name: str, collection: list[dict[str, float]]) -> float:
                vals = np.asarray([item[name] for item in collection], dtype=np.float64)
                return float(np.mean(vals)) if vals.size else float("nan")

            def median_metric(name: str, collection: list[dict[str, float]]) -> float:
                vals = np.asarray([item[name] for item in collection], dtype=np.float64)
                return float(np.median(vals)) if vals.size else float("nan")

            inventory_row = next(r for r in inv if int(r["horizon_sols"]) == horizon)
            expected_pairs = int(inventory_row["valid_issue_cell_pairs"])
            if expected_pairs != int(np.count_nonzero(selected)):
                raise ValueError(
                    f"{year} h{horizon}: manifest reports {expected_pairs:,} valid pairs, "
                    f"but the selected mask contains {int(np.count_nonzero(selected)):,}."
                )

            summary_rows.append({
                "martian_year": year,
                "split": "validation",
                "forecast_horizon_sols": horizon,
                "max_input_age_sols": MAX_INPUT_AGE_SOLS,
                "baseline": "persistence_latest_causal_input",
                "prediction_definition": "input_cdod610_asof at the same native grid cell",
                "target_variable": "cdod610",
                "target_units": "Pa/Pa",
                "dataset_version": source_version,
                "instruments_year_level": source_instruments,
                "issue_times_total": int(issue_time.size),
                "issue_times_with_samples": int(len(per_issue_weighted_metrics)),
                "zero_sample_issue_times": int(issue_time.size - len(per_issue_weighted_metrics)),
                "valid_issue_cell_pairs": int(np.count_nonzero(selected)),
                "mean_issue_time_area_coverage_percent": float(total_area_time / issue_time.size * 100.0),
                "pooled_area_weighted_mae": pooled_area_metrics["mae"],
                "pooled_area_weighted_rmse": pooled_area_metrics["rmse"],
                "pooled_area_weighted_smape_percent": pooled_area_metrics["smape_percent"],
                "pooled_area_weighted_bias": pooled_area_metrics["bias_pred_minus_obs"],
                "mean_issue_time_area_weighted_mae": mean_metric("mae", per_issue_weighted_metrics),
                "mean_issue_time_area_weighted_rmse": mean_metric("rmse", per_issue_weighted_metrics),
                "mean_issue_time_area_weighted_smape_percent": mean_metric("smape_percent", per_issue_weighted_metrics),
                "median_issue_time_area_weighted_mae": median_metric("mae", per_issue_weighted_metrics),
                "median_issue_time_area_weighted_rmse": median_metric("rmse", per_issue_weighted_metrics),
                "median_issue_time_area_weighted_smape_percent": median_metric("smape_percent", per_issue_weighted_metrics),
                "pooled_unweighted_mae": pooled_unweighted_metrics["mae"],
                "pooled_unweighted_rmse": pooled_unweighted_metrics["rmse"],
                "pooled_unweighted_smape_percent": pooled_unweighted_metrics["smape_percent"],
                "pooled_unweighted_bias": pooled_unweighted_metrics["bias_pred_minus_obs"],
                "mean_issue_time_unweighted_mae": mean_metric("mae", per_issue_unweighted_metrics),
                "mean_issue_time_unweighted_rmse": mean_metric("rmse", per_issue_unweighted_metrics),
                "mean_issue_time_unweighted_smape_percent": mean_metric("smape_percent", per_issue_unweighted_metrics),
            })

    return summary_rows, issue_rows


def self_test() -> None:
    """Small deterministic checks for weighting and metric calculations."""
    lat = np.array([-45.0, 45.0])
    lon = np.array([0.0, 90.0, 180.0, 270.0])
    weights = spherical_area_weights(lat, lon)
    if not np.isclose(weights.sum(), 1.0):
        raise AssertionError("Area weights fail normalization test.")
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 1.0, 5.0])
    w = np.array([1.0, 1.0, 2.0])
    metrics = metric_bundle(y, p, w)
    expected_mae = (0.0 * 1.0 + 1.0 * 1.0 + 2.0 * 2.0) / 4.0
    if not np.isclose(metrics["mae"], expected_mae):
        raise AssertionError("Weighted MAE test failed.")
    if not np.isclose(metrics["bias_pred_minus_obs"], (0.0 - 1.0 + 2.0 * 2.0) / 4.0):
        raise AssertionError("Weighted bias test failed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--self-test", action="store_true", help="Run local metric/weighting tests without reading project data.")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        print("Persistence baseline self-tests passed.")
        return 0

    root = args.project_root.resolve()
    manifest_path = root / "reports" / "experiment_design" / "experiment_split_manifest.json"
    output_dir = root / "reports" / "baselines" / "persistence_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("DUSTWATCH MARS — Persistence Baseline")
    print(f"Project root       : {root}")
    print(f"Validation year    : {VALIDATION_YEAR}")
    print("Locked test years  : MY31, MY32, MY33 (not opened)")
    print(f"Forecast horizons  : {', '.join('+' + str(h) for h in HORIZONS)} sols")
    print(f"Maximum input age  : {MAX_INPUT_AGE_SOLS} sols")
    print("Prediction         : latest causally available CDOD at same grid cell")
    print(f"Output directory   : {output_dir}")
    print("\nValidating split manifest...")
    manifest = validate_manifest(manifest_path)
    print("  Manifest OK | MY30 validation | MY31-MY33 remain locked")

    print("\nLoading MY30 validation data and checking temporal/mask contracts...")
    summary_rows, issue_rows = run_validation_year(root, output_dir, manifest)
    summary_path = output_dir / "persistence_validation_summary.csv"
    issue_path = output_dir / "persistence_validation_by_issue_time.csv"
    manifest_out_path = output_dir / "persistence_validation_manifest.json"
    write_csv(summary_path, summary_rows)
    write_csv(issue_path, issue_rows)

    result_manifest = {
        "project": "DUSTWATCH MARS",
        "script_version": SCRIPT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": "persistence_latest_causal_input",
        "validation_years": [VALIDATION_YEAR],
        "locked_test_years_opened": False,
        "locked_test_years": EXPECTED_TEST_YEARS,
        "training_years_used_for_fitting": [],
        "forecast_horizons_sols": list(HORIZONS),
        "maximum_input_age_sols": MAX_INPUT_AGE_SOLS,
        "area_weighting": "spherical latitude-band cell-area weights on each native grid",
        "pooled_metrics_note": "Pooled grid-time metrics weight each valid cell-time pair by its spherical cell area; issue-time-equal metrics average each issue time's spatial metric equally.",
        "temporal_validity_note": "Uses precomputed input-fresh AND future-only target masks and independently verifies their component rules under the centred IWB support approximation.",
        "target_note": "Retrospective IWB CDOD map estimates are not instantaneous ground truth and do not establish real-time downlink availability.",
        "source_dataset_version": summary_rows[0]["dataset_version"],
        "source_instruments_year_level": summary_rows[0]["instruments_year_level"],
        "input_manifest": str(manifest_path.relative_to(root)).replace("\\", "/"),
        "output_files": [
            str(summary_path.relative_to(root)).replace("\\", "/"),
            str(issue_path.relative_to(root)).replace("\\", "/"),
        ],
    }
    with manifest_out_path.open("w", encoding="utf-8") as handle:
        json.dump(result_manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("\nVALIDATION RESULTS")
    for row in summary_rows:
        print(
            f"  +{row['forecast_horizon_sols']} sols | "
            f"valid pairs={row['valid_issue_cell_pairs']:,} | "
            f"area-weighted MAE={row['pooled_area_weighted_mae']:.6f} | "
            f"RMSE={row['pooled_area_weighted_rmse']:.6f} | "
            f"sMAPE={row['pooled_area_weighted_smape_percent']:.2f}% | "
            f"mean issue-time MAE={row['mean_issue_time_area_weighted_mae']:.6f}"
        )
    print("\nOUTPUTS")
    print(f"  {summary_path}")
    print(f"  {issue_path}")
    print(f"  {manifest_out_path}")
    print("\nBASELINE COMPLETE. Only validation year MY30 was opened; locked test data were not accessed.")
    print("Interpret these as baseline skill estimates against retrospective IWB targets, not operational forecast skill.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
