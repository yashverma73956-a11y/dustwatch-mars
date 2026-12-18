#!/usr/bin/env python3
"""Train leakage-controlled XGBoost CDOD forecasts for DUSTWATCH MARS.

Training: MY25-MY29 only. Validation: MY30 only. Locked test: MY31-MY33
are never opened by this script.

The model is trained separately for +3 and +5 sols. Input rows are restricted
to the precomputed joint mask (fresh causal input AND wholly-future target)
with a maximum 3-sol input support age. Native grids are retained. Training
samples are deterministically subsampled per issue time, weighted by spherical
cell area with inverse sampling-probability correction, then normalized so
each training Martian year contributes equal total sample weight.

Features include current as-of CDOD, retrieval-quality metadata, causal
previous-issue CDOD and change, location, issue Ls and known target Ls.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_VERSION = "1.0.3"
TRAIN_YEARS = ["MY25", "MY26", "MY27", "MY28", "MY29"]
VALIDATION_YEAR = "MY30"
LOCKED_TEST_YEARS = ["MY31", "MY32", "MY33"]
HORIZONS = (3, 5)
MAX_INPUT_AGE_SOLS = 3.0
DEFAULT_MAX_SAMPLES_PER_ISSUE = 300
DEFAULT_ESTIMATORS = 350
DEFAULT_MAX_DEPTH = 7
DEFAULT_THREADS = min(8, max(1, (os.cpu_count() or 4) - 1))
RANDOM_SEED = 20261219
EPS = 1e-8

FEATURE_NAMES = [
    "input_cdod610",
    "input_uncertainty",
    "input_reliability",
    "log1p_observation_count",
    "input_cdodtw_sols",
    "input_age_since_support_sols",
    "input_age_since_nominal_sols",
    "lag1_input_cdod610",
    "lag1_delta_cdod610_per_sol",
    "lag1_input_age_since_support_sols",
    "lag1_available",
    "latitude_deg",
    "sin_latitude",
    "sin_longitude",
    "cos_longitude",
    "sin_issue_ls",
    "cos_issue_ls",
    "sin_target_ls",
    "cos_target_ls",
]


def read_var(ds: Any, name: str, dtype: Any = np.float32) -> np.ndarray:
    if name not in ds.variables:
        raise ValueError(f"Required NetCDF variable is missing: {name}")
    values = ds.variables[name][:]
    if np.ma.isMaskedArray(values):
        fill = 0 if np.issubdtype(np.dtype(dtype), np.integer) else np.nan
        values = np.ma.filled(values, fill)
    return np.asarray(values, dtype=dtype)


def attr_text(ds: Any, name: str, default: str = "") -> str:
    value = getattr(ds, name, default)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_experiment_manifest(manifest: dict[str, Any]) -> None:
    split = manifest.get("primary_split", {})
    if split.get("train_years") != TRAIN_YEARS:
        raise ValueError("Experiment manifest training years must be MY25-MY29.")
    if split.get("validation_years") != [VALIDATION_YEAR]:
        raise ValueError("Experiment manifest validation year must be MY30.")
    if split.get("locked_test_years") != LOCKED_TEST_YEARS:
        raise ValueError("Experiment manifest locked test years must be MY31-MY33.")
    if float(manifest.get("maximum_input_age_sols", -1)) != MAX_INPUT_AGE_SOLS:
        raise ValueError("Experiment manifest maximum input age must be 3 sols.")
    if set(manifest.get("forecast_horizons_sols", [])) != set(HORIZONS):
        raise ValueError("Experiment manifest horizons must be +3 and +5 sols.")


def spherical_cell_weights(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
        raise ValueError("Latitude and longitude must be 1-D arrays with at least two cells.")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Spatial coordinates contain non-finite values.")
    if np.any((lat < -90.0) | (lat > 90.0)):
        raise ValueError("Latitude is outside [-90, 90].")
    order = np.argsort(lat)
    sorted_lat = lat[order]
    dlat = np.diff(sorted_lat)
    if np.any(dlat <= 0) or not np.allclose(dlat, np.median(dlat), rtol=0, atol=1e-6):
        raise ValueError("Latitude grid must be unique and regular.")
    edges = np.empty(lat.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (sorted_lat[:-1] + sorted_lat[1:])
    edges[0] = max(-90.0, sorted_lat[0] - 0.5 * dlat[0])
    edges[-1] = min(90.0, sorted_lat[-1] + 0.5 * dlat[-1])
    if not np.isclose(edges[0], -90.0, atol=1e-4) or not np.isclose(edges[-1], 90.0, atol=1e-4):
        raise ValueError("Latitude grid must span pole-to-pole for global area weighting.")
    band_area = np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1]))
    ordered_weights = band_area / band_area.sum()
    lat_weights = np.empty_like(ordered_weights)
    lat_weights[order] = ordered_weights

    lon_mod = np.mod(lon, 360.0)
    lon_sorted = np.sort(lon_mod)
    dlon = np.diff(np.concatenate([lon_sorted, [lon_sorted[0] + 360.0]]))
    if np.any(dlon <= 0) or not np.allclose(dlon, np.median(dlon), rtol=0, atol=1e-5):
        raise ValueError("Longitude grid must be unique and globally regular.")
    if not np.isclose(dlon.sum(), 360.0, atol=1e-5):
        raise ValueError("Longitude grid must span 360 degrees.")
    weights = np.repeat((lat_weights / lon.size)[:, None], lon.size, axis=1)
    weights /= weights.sum()
    return weights.ravel()


def read_year_arrays(root: Path, year: str, horizon: int) -> dict[str, Any]:
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise RuntimeError("netCDF4 is required. Install with: python -m pip install netCDF4") from exc

    causal_path = root / "data" / "processed" / "causal_daily" / f"{year}_causal_daily.nc"
    mask_path = root / "data" / "processed" / "forecast_sample_masks" / f"{year}_forecast_sample_masks.nc"
    if not causal_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(f"Missing causal dataset or forecast masks for {year}.")

    with Dataset(causal_path, "r") as causal, Dataset(mask_path, "r") as masks:
        issue_time = read_var(causal, "issue_time", np.float64)
        issue_ls = read_var(causal, "issue_solar_longitude", np.float64)
        target_time = read_var(causal, f"target_nominal_time_h{horizon}", np.float64)
        target_ls = read_var(causal, f"target_solar_longitude_h{horizon}", np.float64)
        lat = read_var(causal, "latitude", np.float64)
        lon = read_var(causal, "longitude", np.float64)

        input_cdod = read_var(causal, "input_cdod610_asof")
        input_unc = read_var(causal, "input_cdod610_uncertainty_asof")
        input_rel = read_var(causal, "input_cdod_reliability_asof")
        input_count = read_var(causal, "input_cdod_observation_count_asof")
        input_tw = read_var(causal, "input_cdodtw_sols_asof")
        input_age_support = read_var(causal, "input_age_since_latest_support_sols")
        input_age_nominal = read_var(causal, "input_age_since_source_nominal_sols")
        input_valid = read_var(causal, "input_valid_mask", np.uint8)

        target = read_var(causal, f"target_cdod610_h{horizon}")
        target_unc = read_var(causal, f"target_cdod610_uncertainty_h{horizon}")
        target_tw = read_var(causal, f"target_cdodtw_sols_h{horizon}")
        target_valid = read_var(causal, f"target_valid_mask_h{horizon}", np.uint8)

        mask_issue = read_var(masks, "issue_time", np.float64)
        mask_lat = read_var(masks, "latitude", np.float64)
        mask_lon = read_var(masks, "longitude", np.float64)
        fresh = read_var(masks, "input_fresh_mask_max_age_3d", np.uint8)
        future = read_var(masks, f"target_future_only_mask_h{horizon}", np.uint8)
        joint = read_var(masks, f"usable_pair_mask_h{horizon}_input_age_3d", np.uint8)
        support_lead = read_var(masks, f"target_support_start_lead_sols_h{horizon}")

        shape = (issue_time.size, lat.size, lon.size)
        cube_names = [
            "input_cdod", "input_unc", "input_rel", "input_count", "input_tw",
            "input_age_support", "input_age_nominal", "input_valid", "target",
            "target_unc", "target_tw", "target_valid", "fresh", "future",
            "joint", "support_lead",
        ]
        cubes = [input_cdod, input_unc, input_rel, input_count, input_tw,
                 input_age_support, input_age_nominal, input_valid, target,
                 target_unc, target_tw, target_valid, fresh, future, joint, support_lead]
        for name, values in zip(cube_names, cubes):
            if values.shape != shape:
                raise ValueError(f"{year} h{horizon}: {name} shape {values.shape} != {shape}.")
        if not np.allclose(issue_time, mask_issue, rtol=0, atol=1e-8):
            raise ValueError(f"{year}: causal and mask issue-time coordinates differ.")
        if not np.allclose(lat, mask_lat, rtol=0, atol=1e-8) or not np.allclose(lon, mask_lon, rtol=0, atol=1e-8):
            raise ValueError(f"{year}: causal and mask spatial coordinates differ.")
        if issue_ls.shape != issue_time.shape or target_ls.shape != issue_time.shape or target_time.shape != issue_time.shape:
            raise ValueError(f"{year} h{horizon}: time metadata shape mismatch.")
        if not np.isin(input_valid, (0, 1)).all() or not np.isin(target_valid, (0, 1)).all():
            raise ValueError(f"{year} h{horizon}: causal validity masks are not binary.")
        if not np.isin(fresh, (0, 1)).all() or not np.isin(future, (0, 1)).all() or not np.isin(joint, (0, 1)).all():
            raise ValueError(f"{year} h{horizon}: forecast masks are not binary.")

        expected_fresh = (
            (input_valid == 1)
            & np.isfinite(input_age_support)
            & (input_age_support >= -1e-5)
            & (input_age_support <= MAX_INPUT_AGE_SOLS + 1e-5)
        ).astype(np.uint8)
        if not np.array_equal(fresh, expected_fresh):
            raise ValueError(f"{year} h{horizon}: freshness mask fails independent recomputation.")

        expected_future = (
            (target_valid == 1)
            & np.isfinite(target)
            & np.isfinite(target_tw)
            & np.isfinite(support_lead)
            & (support_lead >= -1e-5)
        ).astype(np.uint8)
        if not np.array_equal(future, expected_future):
            raise ValueError(f"{year} h{horizon}: future-only target mask fails independent recomputation.")
        expected_joint = ((fresh == 1) & (future == 1)).astype(np.uint8)
        if not np.array_equal(joint, expected_joint):
            raise ValueError(f"{year} h{horizon}: joint mask is not fresh-input AND future-only-target.")

        has_target = np.any(target_valid == 1, axis=(1, 2))
        finite_target_time = np.isfinite(target_time)
        if np.any(has_target & ~finite_target_time):
            raise ValueError(f"{year} h{horizon}: valid target rows have missing nominal target times.")
        lead_rows = finite_target_time
        if not lead_rows.any() or not np.allclose((target_time - issue_time)[lead_rows], horizon, rtol=0, atol=1e-5):
            raise ValueError(f"{year} h{horizon}: nominal target lead is not +{horizon} sols.")
        if np.any(np.any(joint == 1, axis=(1, 2)) & ~np.isfinite(issue_ls)):
            raise ValueError(f"{year} h{horizon}: usable samples have missing issue solar longitude.")
        if np.any(np.any(joint == 1, axis=(1, 2)) & ~np.isfinite(target_ls)):
            raise ValueError(f"{year} h{horizon}: usable samples have missing target solar longitude.")
        selected = joint == 1
        if not np.isfinite(input_cdod[selected]).all():
            raise ValueError(f"{year} h{horizon}: selected input CDOD contains non-finite values.")
        if not np.isfinite(target[selected]).all():
            raise ValueError(f"{year} h{horizon}: selected target CDOD contains non-finite values.")

        return {
            "year": year,
            "issue_time": issue_time,
            "issue_ls": issue_ls,
            "target_ls": target_ls,
            "latitude": lat,
            "longitude": lon,
            "input_cdod": input_cdod,
            "input_unc": input_unc,
            "input_rel": input_rel,
            "input_count": input_count,
            "input_tw": input_tw,
            "input_age_support": input_age_support,
            "input_age_nominal": input_age_nominal,
            "input_valid": input_valid,
            "target": target,
            "target_unc": target_unc,
            "target_tw": target_tw,
            "target_valid": target_valid,
            "joint": joint,
            "source_dataset_version": attr_text(causal, "source_dataset_version", "unknown"),
            "source_instruments_year_level": attr_text(causal, "source_instruments_year_level", "unknown"),
            "source_file": attr_text(causal, "source_file", "unknown"),
        }


def make_feature_rows(data: dict[str, Any], issue_index: int, flat_indices: np.ndarray) -> np.ndarray:
    """Create feature rows using only current and earlier issue-time data."""
    idx = np.asarray(flat_indices, dtype=np.int64)
    n = idx.size
    if n == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)

    current = data["input_cdod"][issue_index].ravel()[idx]
    unc = data["input_unc"][issue_index].ravel()[idx]
    rel = data["input_rel"][issue_index].ravel()[idx]
    count = data["input_count"][issue_index].ravel()[idx]
    tw = data["input_tw"][issue_index].ravel()[idx]
    age_support = data["input_age_support"][issue_index].ravel()[idx]
    age_nominal = data["input_age_nominal"][issue_index].ravel()[idx]

    lag_cdod = np.full(n, np.nan, dtype=np.float32)
    lag_delta = np.full(n, np.nan, dtype=np.float32)
    lag_age = np.full(n, np.nan, dtype=np.float32)
    lag_available = np.zeros(n, dtype=np.float32)
    if issue_index > 0:
        dt = float(data["issue_time"][issue_index] - data["issue_time"][issue_index - 1])
        # A one-record lag is used only when the preceding issue is approximately one sol earlier.
        if 0.5 <= dt <= 1.5:
            previous_valid = data["input_valid"][issue_index - 1].ravel()[idx] == 1
            previous_cdod = data["input_cdod"][issue_index - 1].ravel()[idx]
            previous_age = data["input_age_support"][issue_index - 1].ravel()[idx]
            previous_valid &= np.isfinite(previous_cdod)
            rows = np.flatnonzero(previous_valid)
            if rows.size:
                lag_cdod[rows] = previous_cdod[rows]
                lag_delta[rows] = (current[rows] - previous_cdod[rows]) / dt
                lag_age[rows] = previous_age[rows]
                lag_available[rows] = 1.0

    nlat = data["latitude"].size
    nlon = data["longitude"].size
    lat_idx = idx // nlon
    lon_idx = idx % nlon
    lat = data["latitude"][lat_idx].astype(np.float32, copy=False)
    lon_rad = np.deg2rad(np.mod(data["longitude"][lon_idx], 360.0)).astype(np.float32)
    lat_rad = np.deg2rad(lat).astype(np.float32)
    issue_ls = float(data["issue_ls"][issue_index])
    target_ls = float(data["target_ls"][issue_index])
    issue_rad = math.radians(issue_ls % 360.0)
    target_rad = math.radians(target_ls % 360.0)

    count_feature = np.full(n, np.nan, dtype=np.float32)
    count_ok = np.isfinite(count) & (count >= 0)
    count_feature[count_ok] = np.log1p(count[count_ok]).astype(np.float32)

    columns = [
        current,
        unc,
        rel,
        count_feature,
        tw,
        age_support,
        age_nominal,
        lag_cdod,
        lag_delta,
        lag_age,
        lag_available,
        lat,
        np.sin(lat_rad),
        np.sin(lon_rad),
        np.cos(lon_rad),
        np.full(n, math.sin(issue_rad), dtype=np.float32),
        np.full(n, math.cos(issue_rad), dtype=np.float32),
        np.full(n, math.sin(target_rad), dtype=np.float32),
        np.full(n, math.cos(target_rad), dtype=np.float32),
    ]
    matrix = np.column_stack(columns).astype(np.float32, copy=False)
    matrix[~np.isfinite(matrix)] = np.nan  # XGBoost handles missing auxiliary features natively.
    if matrix.shape != (n, len(FEATURE_NAMES)):
        raise AssertionError("Feature matrix schema mismatch.")
    if not np.isfinite(matrix[:, 0]).all():
        raise ValueError("Current input CDOD feature unexpectedly contains missing values.")
    return matrix


def sample_indices(n: int, cap: int, seed: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=cap, replace=False).astype(np.int64))


def build_training_data(
    root: Path, horizon: int, max_per_issue: int, train_years: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    audit: dict[str, Any] = {}

    for year in train_years:
        # Stable per-year seed preserves identical sampling for retained years
        # when a sensitivity run excludes a different training year.
        year_seed_index = TRAIN_YEARS.index(year)
        data = read_year_arrays(root, year, horizon)
        cell_area = spherical_cell_weights(data["latitude"], data["longitude"])
        year_x: list[np.ndarray] = []
        year_y: list[np.ndarray] = []
        year_w: list[np.ndarray] = []
        valid_pairs = 0
        sampled_pairs = 0
        issue_times_with_samples = 0

        for issue_index in range(data["issue_time"].size):
            valid_indices = np.flatnonzero(data["joint"][issue_index].ravel() == 1)
            n_valid = valid_indices.size
            if n_valid == 0:
                continue
            issue_times_with_samples += 1
            valid_pairs += int(n_valid)
            chosen_local = sample_indices(
                n_valid,
                max_per_issue,
                RANDOM_SEED + horizon * 100_000 + year_seed_index * 10_000 + issue_index,
            )
            chosen = valid_indices[chosen_local]
            x = make_feature_rows(data, issue_index, chosen)
            y = data["target"][issue_index].ravel()[chosen].astype(np.float32, copy=False)
            if not np.isfinite(y).all():
                raise ValueError(f"{year} h{horizon} issue {issue_index}: non-finite target after mask selection.")
            # Horvitz-Thompson correction for uniform per-issue subsampling.
            inverse_fraction = float(n_valid / chosen.size)
            weight = cell_area[chosen] * inverse_fraction
            year_x.append(x)
            year_y.append(y)
            year_w.append(weight.astype(np.float64, copy=False))
            sampled_pairs += int(chosen.size)

        if not year_x:
            raise ValueError(f"{year} h{horizon}: no training samples after mask selection.")
        X_year = np.concatenate(year_x, axis=0)
        y_year = np.concatenate(year_y, axis=0)
        w_year = np.concatenate(year_w, axis=0)
        total_weight = float(w_year.sum())
        if not np.isfinite(total_weight) or total_weight <= 0:
            raise ValueError(f"{year} h{horizon}: invalid training sample weights.")
        w_year /= total_weight  # Every Martian year contributes equal total weight.
        xs.append(X_year)
        ys.append(y_year)
        ws.append(w_year)
        audit[year] = {
            "source_file": data["source_file"],
            "source_dataset_version": data["source_dataset_version"],
            "source_instruments_year_level": data["source_instruments_year_level"],
            "valid_joint_issue_cell_pairs": valid_pairs,
            "sampled_training_rows": sampled_pairs,
            "issue_times_with_samples": issue_times_with_samples,
            "normalized_sample_weight_sum": float(w_year.sum()),
        }
        print(
            f"  {year}: valid pairs={valid_pairs:,} | sampled rows={sampled_pairs:,} "
            f"| issue times={issue_times_with_samples} | normalized year weight={w_year.sum():.3f}"
        )
        del data, year_x, year_y, year_w, X_year, y_year, w_year

    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    weights = np.concatenate(ws, axis=0).astype(np.float64, copy=False)
    if not np.isfinite(y).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Training labels or weights are invalid.")

    # Each year's pre-scaled weights sum to one, so each year has equal mass.
    # Do NOT leave the combined objective weights summing to one: XGBoost's
    # min_child_weight is a weighted-Hessian threshold. With total weight=1,
    # min_child_weight=10 prevents all splits. Rescale to mean sample weight=1
    # while preserving exact relative weights and the equal-year contribution.
    weights = scale_objective_weights(weights)
    if not np.isclose(float(weights.sum()), float(weights.size), rtol=1e-10, atol=1e-6):
        raise AssertionError("Training objective weights do not have mean one.")

    offset = 0
    for year, year_weights in zip(train_years, ws):
        count = int(year_weights.size)
        audit[year]["final_objective_weight_sum"] = float(weights[offset:offset + count].sum())
        offset += count
    audit["objective_weight_scaling"] = {
        "method": "preserve relative weights; scale combined weights to mean 1",
        "total_weight": float(weights.sum()),
        "training_rows": int(weights.size),
        "mean_sample_weight": float(weights.mean()),
        "equal_year_contribution": True,
    }
    return X, y, weights, audit


def scale_objective_weights(weights: np.ndarray) -> np.ndarray:
    """Scale positive sample weights to mean 1 without changing relative/year balance.

    XGBoost's min_child_weight is expressed in weighted Hessian units. A set of
    weights normalized to sum to 1 makes min_child_weight=10 impossible to
    satisfy, which suppresses every tree split. Keep the relative weights but
    scale their total to the number of training rows (mean weight = 1).
    """
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Objective weights must be a non-empty 1-D array.")
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Objective weights must be finite and strictly positive.")
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Objective weight sum must be positive and finite.")
    scaled = values * (values.size / total)
    if not np.isclose(float(scaled.sum()), float(values.size), rtol=1e-10, atol=1e-8):
        raise AssertionError("Objective weight scaling failed to set mean weight to one.")
    return scaled


def calculate_weighted_metrics(y: np.ndarray, pred: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if y.shape != pred.shape or y.shape != weights.shape or y.size == 0:
        raise ValueError("Metric arrays must be non-empty and have identical shapes.")
    if not np.isfinite(y).all() or not np.isfinite(pred).all() or not np.isfinite(weights).all():
        raise ValueError("Metric arrays contain non-finite values.")
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Metric weights must be non-negative and have positive sum.")
    error = pred - y
    denom = np.abs(y) + np.abs(pred)
    smape = np.zeros_like(denom)
    np.divide(200.0 * np.abs(error), denom, out=smape, where=denom > EPS)
    total = float(weights.sum())
    return {
        "mae": float(np.sum(np.abs(error) * weights) / total),
        "rmse": float(np.sqrt(np.sum((error ** 2) * weights) / total)),
        "smape_percent": float(np.sum(smape * weights) / total),
        "bias_pred_minus_obs": float(np.sum(error * weights) / total),
    }


def read_baseline_metrics(path: Path, baseline_name: str) -> dict[int, dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required baseline summary not found: {path}")
    result: dict[int, dict[str, float]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("martian_year") != VALIDATION_YEAR:
                continue
            horizon_text = row.get("forecast_horizon_sols") or row.get("horizon_sols")
            if not horizon_text:
                continue
            horizon = int(float(horizon_text))
            result[horizon] = {
                "valid_issue_cell_pairs": float(row["valid_issue_cell_pairs"]),
                "mae": float(row["pooled_area_weighted_mae"]),
                "rmse": float(row["pooled_area_weighted_rmse"]),
                "smape_percent": float(row["pooled_area_weighted_smape_percent"]),
            }
    if set(result) != set(HORIZONS):
        raise ValueError(f"Could not read both MY30 horizons from {baseline_name} summary: {path}")
    return result


def evaluate_validation(
    root: Path,
    horizon: int,
    model: Any,
    persistence: dict[int, dict[str, float]],
    seasonal: dict[int, dict[str, float]],
    train_years: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    data = read_year_arrays(root, VALIDATION_YEAR, horizon)
    cell_area = spherical_cell_weights(data["latitude"], data["longitude"])
    ntime = data["issue_time"].size
    nlat = data["latitude"].size
    nlon = data["longitude"].size
    prediction_cube = np.full((ntime, nlat, nlon), np.nan, dtype=np.float32)
    valid_cube = (data["joint"] == 1).astype(np.uint8)

    pooled_y: list[np.ndarray] = []
    pooled_p: list[np.ndarray] = []
    pooled_w: list[np.ndarray] = []
    issue_metrics: list[dict[str, float]] = []
    issue_rows: list[dict[str, Any]] = []
    clipped_negative_count = 0
    total_coverage = 0.0
    n_pairs = 0

    for issue_index in range(ntime):
        selected = np.flatnonzero(data["joint"][issue_index].ravel() == 1)
        coverage = float(cell_area[selected].sum() * 100.0) if selected.size else 0.0
        total_coverage += coverage
        if selected.size == 0:
            issue_rows.append({
                "martian_year": VALIDATION_YEAR,
                "horizon_sols": horizon,
                "issue_index": issue_index,
                "issue_time_sols": float(data["issue_time"][issue_index]),
                "issue_solar_longitude_deg": float(data["issue_ls"][issue_index]) if np.isfinite(data["issue_ls"][issue_index]) else "",
                "valid_cells": 0,
                "area_coverage_percent": 0.0,
                "area_weighted_mae": "",
                "area_weighted_rmse": "",
                "area_weighted_smape_percent": "",
                "area_weighted_bias": "",
            })
            continue

        X = make_feature_rows(data, issue_index, selected)
        raw_pred = model.predict(X).astype(np.float32, copy=False)
        clipped_negative_count += int(np.count_nonzero(raw_pred < 0))
        pred = np.maximum(raw_pred, 0.0)
        y = data["target"][issue_index].ravel()[selected].astype(np.float32, copy=False)
        if not np.isfinite(pred).all() or not np.isfinite(y).all():
            raise ValueError(f"MY30 h{horizon} issue {issue_index}: prediction or target contains non-finite values.")
        prediction_cube[issue_index].ravel()[selected] = pred
        w = cell_area[selected]
        metric = calculate_weighted_metrics(y, pred, w)
        issue_metrics.append(metric)
        pooled_y.append(y)
        pooled_p.append(pred)
        pooled_w.append(w)
        n_pairs += int(selected.size)
        issue_rows.append({
            "martian_year": VALIDATION_YEAR,
            "horizon_sols": horizon,
            "issue_index": issue_index,
            "issue_time_sols": float(data["issue_time"][issue_index]),
            "issue_solar_longitude_deg": float(data["issue_ls"][issue_index]) if np.isfinite(data["issue_ls"][issue_index]) else "",
            "valid_cells": int(selected.size),
            "area_coverage_percent": coverage,
            "area_weighted_mae": metric["mae"],
            "area_weighted_rmse": metric["rmse"],
            "area_weighted_smape_percent": metric["smape_percent"],
            "area_weighted_bias": metric["bias_pred_minus_obs"],
        })

    if not pooled_y:
        raise ValueError(f"MY30 h{horizon}: no valid validation predictions were produced.")
    y_all = np.concatenate(pooled_y)
    pred_all = np.concatenate(pooled_p)
    weight_all = np.concatenate(pooled_w)
    pooled = calculate_weighted_metrics(y_all, pred_all, weight_all)
    if n_pairs != int(persistence[horizon]["valid_issue_cell_pairs"]):
        raise ValueError(f"MY30 h{horizon}: sample count differs from the persistence evaluation mask.")
    if n_pairs != int(seasonal[horizon]["valid_issue_cell_pairs"]):
        raise ValueError(f"MY30 h{horizon}: sample count differs from the seasonal baseline evaluation mask.")

    p = persistence[horizon]
    s = seasonal[horizon]
    result = {
        "martian_year": VALIDATION_YEAR,
        "split": "validation",
        "forecast_horizon_sols": horizon,
        "model": "xgboost_regressor",
        "training_years": ",".join(train_years),
        "validation_year": VALIDATION_YEAR,
        "maximum_input_age_sols": MAX_INPUT_AGE_SOLS,
        "valid_issue_cell_pairs": n_pairs,
        "issue_times_total": ntime,
        "issue_times_with_samples": len(issue_metrics),
        "zero_sample_issue_times": int(ntime - len(issue_metrics)),
        "mean_issue_time_area_coverage_percent": float(total_coverage / ntime),
        "pooled_area_weighted_mae": pooled["mae"],
        "pooled_area_weighted_rmse": pooled["rmse"],
        "pooled_area_weighted_smape_percent": pooled["smape_percent"],
        "pooled_area_weighted_bias": pooled["bias_pred_minus_obs"],
        "mean_issue_time_area_weighted_mae": float(np.mean([m["mae"] for m in issue_metrics])),
        "mean_issue_time_area_weighted_rmse": float(np.mean([m["rmse"] for m in issue_metrics])),
        "mean_issue_time_area_weighted_smape_percent": float(np.mean([m["smape_percent"] for m in issue_metrics])),
        "persistence_pooled_area_weighted_mae": p["mae"],
        "persistence_pooled_area_weighted_rmse": p["rmse"],
        "persistence_pooled_area_weighted_smape_percent": p["smape_percent"],
        "seasonal_climatology_pooled_area_weighted_mae": s["mae"],
        "seasonal_climatology_pooled_area_weighted_rmse": s["rmse"],
        "mae_skill_vs_persistence": 1.0 - pooled["mae"] / p["mae"],
        "rmse_skill_vs_persistence": 1.0 - pooled["rmse"] / p["rmse"],
        "mae_skill_vs_seasonal_climatology": 1.0 - pooled["mae"] / s["mae"],
        "negative_raw_predictions_clipped_to_zero": clipped_negative_count,
        "source_dataset_version": data["source_dataset_version"],
        "source_instruments_year_level": data["source_instruments_year_level"],
        "prediction_constraint": "negative raw CDOD predictions clipped to zero; CDOD is non-negative",
    }
    return result, issue_rows, prediction_cube, valid_cube


def self_test() -> None:
    weights = spherical_cell_weights(np.array([-45.0, 45.0]), np.array([0.0, 90.0, 180.0, 270.0]))
    if not np.isclose(weights.sum(), 1.0, atol=1e-12):
        raise AssertionError("Spherical cell weights do not sum to one.")
    first = sample_indices(1000, 100, 1234)
    second = sample_indices(1000, 100, 1234)
    if not np.array_equal(first, second) or first.size != 100 or np.unique(first).size != 100:
        raise AssertionError("Deterministic sampling test failed.")
    all_rows = sample_indices(5, 10, 1)
    if all_rows.tolist() != list(range(5)):
        raise AssertionError("Sampling must preserve all rows below the cap.")
    m = calculate_weighted_metrics(
        np.array([1.0, 2.0]), np.array([1.0, 3.0]), np.array([0.25, 0.75])
    )
    if not np.isclose(m["mae"], 0.75) or not np.isclose(m["bias_pred_minus_obs"], 0.75):
        raise AssertionError("Weighted metric test failed.")
    if not np.isfinite(m["rmse"]) or m["rmse"] <= 0:
        raise AssertionError("RMSE self-test failed.")
    raw_weights = np.array([0.2, 0.3, 0.5], dtype=np.float64)
    scaled_weights = scale_objective_weights(raw_weights)
    if not np.isclose(scaled_weights.sum(), 3.0) or not np.allclose(
        scaled_weights / scaled_weights.sum(), raw_weights / raw_weights.sum()
    ):
        raise AssertionError("Objective weight scaling must preserve ratios and set mean to one.")

    toy = {
        "issue_time": np.array([0.5, 1.5]),
        "issue_ls": np.array([10.0, 10.5]),
        "target_ls": np.array([11.5, 12.0]),
        "latitude": np.array([-45.0, 45.0]),
        "longitude": np.array([0.0, 180.0]),
        "input_cdod": np.array([[[0.1, 0.2], [0.3, 0.4]], [[0.2, 0.25], [0.35, 0.45]]], dtype=np.float32),
        "input_unc": np.full((2, 2, 2), 0.02, dtype=np.float32),
        "input_rel": np.full((2, 2, 2), 0.9, dtype=np.float32),
        "input_count": np.full((2, 2, 2), 5, dtype=np.float32),
        "input_tw": np.full((2, 2, 2), 3, dtype=np.float32),
        "input_age_support": np.full((2, 2, 2), 0.5, dtype=np.float32),
        "input_age_nominal": np.full((2, 2, 2), 2.0, dtype=np.float32),
        "input_valid": np.ones((2, 2, 2), dtype=np.uint8),
    }
    toy_features = make_feature_rows(toy, 1, np.array([0, 1, 2, 3]))
    if toy_features.shape != (4, len(FEATURE_NAMES)):
        raise AssertionError("Feature assembly shape test failed.")
    if not np.allclose(toy_features[:, 8], np.array([0.1, 0.05, 0.05, 0.05]), atol=1e-6):
        raise AssertionError("One-issue causal CDOD delta test failed.")
    if not np.all(toy_features[:, 10] == 1.0):
        raise AssertionError("Causal lag availability indicator test failed.")

    # Regression test for the sensitivity-run metadata path. The v1.0.2
    # sensitivity patch passed train_years into train_one_horizon but omitted
    # it from evaluate_validation, causing NameError after fitting the first model.
    # Exercise evaluation with a tiny synthetic 2x2 global grid and a fixed predictor.
    class _FixedPredictor:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.full(X.shape[0], 0.20, dtype=np.float32)

    synthetic_eval_data = {
        "issue_time": np.array([0.5], dtype=np.float64),
        "issue_ls": np.array([15.0], dtype=np.float64),
        "target_ls": np.array([17.0], dtype=np.float64),
        "latitude": np.array([-45.0, 45.0], dtype=np.float64),
        "longitude": np.array([0.0, 180.0], dtype=np.float64),
        "input_cdod": np.full((1, 2, 2), 0.20, dtype=np.float32),
        "input_unc": np.full((1, 2, 2), 0.02, dtype=np.float32),
        "input_rel": np.full((1, 2, 2), 0.90, dtype=np.float32),
        "input_count": np.full((1, 2, 2), 5.0, dtype=np.float32),
        "input_tw": np.full((1, 2, 2), 3.0, dtype=np.float32),
        "input_age_support": np.full((1, 2, 2), 0.5, dtype=np.float32),
        "input_age_nominal": np.full((1, 2, 2), 1.0, dtype=np.float32),
        "input_valid": np.ones((1, 2, 2), dtype=np.uint8),
        "target": np.full((1, 2, 2), 0.22, dtype=np.float32),
        "joint": np.ones((1, 2, 2), dtype=np.uint8),
        "source_dataset_version": "synthetic-test",
        "source_instruments_year_level": "synthetic-test",
    }
    original_reader = globals()["read_year_arrays"]
    try:
        globals()["read_year_arrays"] = lambda root, year, horizon: synthetic_eval_data
        baseline_stub = {
            3: {"valid_issue_cell_pairs": 4, "mae": 0.10, "rmse": 0.12, "smape_percent": 40.0},
        }
        eval_result, _, _, _ = evaluate_validation(
            Path("."), 3, _FixedPredictor(), baseline_stub, baseline_stub,
            ["MY25", "MY26", "MY28", "MY29"],
        )
        if eval_result["training_years"] != "MY25,MY26,MY28,MY29":
            raise AssertionError("Sensitivity training-year metadata was not propagated into validation.")
    finally:
        globals()["read_year_arrays"] = original_reader

    # Regression test for the XGBoost Hessian-weight scale. With total sample
    # weight=1 and min_child_weight=10, XGBoost cannot create any split.
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("XGBoost is required for the model self-test.") from exc
    rng = np.random.default_rng(44)
    X_syn = rng.normal(size=(600, 3)).astype(np.float32)
    y_syn = (2.0 * X_syn[:, 0] - 0.4 * X_syn[:, 1]).astype(np.float32)
    w_syn = scale_objective_weights(np.full(600, 1.0 / 600.0, dtype=np.float64))
    synthetic_model = XGBRegressor(
        objective="reg:squarederror", n_estimators=8, max_depth=3,
        min_child_weight=10, reg_lambda=10.0, tree_method="hist",
        device="cpu", n_jobs=1, random_state=7, verbosity=0,
    )
    synthetic_model.fit(X_syn, y_syn, sample_weight=w_syn, verbose=False)
    if len(synthetic_model.get_booster().get_score()) == 0:
        raise AssertionError("XGBoost did not produce any feature splits under corrected weight scaling.")


def train_one_horizon(
    root: Path,
    horizon: int,
    max_per_issue: int,
    estimators: int,
    max_depth: int,
    threads: int,
    model_dir: Path,
    output_dir: Path,
    persistence: dict[int, dict[str, float]],
    seasonal: dict[int, dict[str, float]],
    train_years: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray, dict[str, Any]]:
    try:
        import xgboost as xgb
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("XGBoost is not installed. Run: python -m pip install xgboost") from exc

    print(f"\n{'=' * 76}\nTRAINING XGBOOST +{horizon}-SOL MODEL\n{'=' * 76}")
    X_train, y_train, w_train, training_audit = build_training_data(root, horizon, max_per_issue, train_years)
    print(f"Training matrix     : {X_train.shape[0]:,} rows x {X_train.shape[1]} features")
    print(f"Training label range: {float(np.min(y_train)):.6f} to {float(np.max(y_train)):.6f}")
    print(f"Feature NaN values  : {int(np.count_nonzero(~np.isfinite(X_train))):,}")
    print(
        f"Weight sum          : {float(w_train.sum()):,.3f} | "
        f"mean sample weight={float(w_train.mean()):.6f} | "
        "equal total objective weight per training year"
    )
    for year in train_years:
        print(
            f"  {year} objective weight: "
            f"{training_audit[year]['final_objective_weight_sum']:,.3f}"
        )

    model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=estimators,
        max_depth=max_depth,
        learning_rate=0.04,
        min_child_weight=10,
        subsample=0.85,
        colsample_bytree=0.90,
        reg_lambda=10.0,
        reg_alpha=0.10,
        gamma=0.0,
        tree_method="hist",
        device="cpu",
        n_jobs=threads,
        random_state=RANDOM_SEED + horizon,
        verbosity=1,
    )
    model.fit(X_train, y_train, sample_weight=w_train, verbose=False)

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"xgboost_cdod_h{horizon}.json"
    model.save_model(str(model_path))

    result, issue_rows, prediction_cube, valid_cube = evaluate_validation(
        root, horizon, model, persistence, seasonal, train_years
    )
    result.update({
        "xgboost_version": xgb.__version__,
        "n_estimators": estimators,
        "max_depth": max_depth,
        "learning_rate": 0.04,
        "min_child_weight": 10,
        "subsample": 0.85,
        "colsample_bytree": 0.90,
        "reg_lambda": 10.0,
        "reg_alpha": 0.10,
        "max_training_samples_per_issue_time_per_year": max_per_issue,
        "training_rows": int(X_train.shape[0]),
        "training_feature_count": int(X_train.shape[1]),
        "training_feature_names": FEATURE_NAMES,
        "training_model_file": str(model_path.relative_to(root)),
        "training_model_sha256": file_sha256(model_path),
        "training_year_audit": training_audit,
    })

    result.update({
        "objective_weight_sum": float(w_train.sum()),
        "objective_weight_mean": float(w_train.mean()),
        "objective_weight_min": float(w_train.min()),
        "objective_weight_max": float(w_train.max()),
    })
    importance = np.asarray(model.feature_importances_, dtype=np.float64)
    importance_rows = [
        {"feature": name, "importance_gain_normalized": float(value)}
        for name, value in sorted(zip(FEATURE_NAMES, importance), key=lambda item: item[1], reverse=True)
    ]
    write_csv(output_dir / f"xgboost_feature_importance_h{horizon}.csv", importance_rows)
    del X_train, y_train, w_train, model
    return result, issue_rows, prediction_cube, valid_cube, {
        "model_path": str(model_path.relative_to(root)),
        "training_audit": training_audit,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--max-samples-per-issue", type=int, default=DEFAULT_MAX_SAMPLES_PER_ISSUE)
    parser.add_argument("--estimators", type=int, default=DEFAULT_ESTIMATORS)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument(
        "--exclude-training-year", choices=TRAIN_YEARS, default=None,
        help="Run a sensitivity experiment excluding one primary training year; outputs are isolated from primary artifacts.",
    )
    args = parser.parse_args()

    if args.self_test:
        self_test()
        print("XGBoost pipeline self-tests passed, including sensitivity-metadata and synthetic tree-split regression tests (no project data opened).")
        return 0
    if args.max_samples_per_issue < 50:
        raise ValueError("--max-samples-per-issue must be at least 50.")
    if args.estimators < 50 or args.max_depth < 2 or args.threads < 1:
        raise ValueError("Use estimators >=50, max-depth >=2 and threads >=1.")

    root = args.project_root.resolve()
    train_years = [y for y in TRAIN_YEARS if y != args.exclude_training_year]
    if len(train_years) < 3:
        raise ValueError("At least three training Martian years must remain.")
    run_tag = (f"sensitivity_excluding_{args.exclude_training_year}" if args.exclude_training_year else "primary")
    manifest_path = root / "reports" / "experiment_design" / "experiment_split_manifest.json"
    manifest = load_json(manifest_path)
    validate_experiment_manifest(manifest)

    persistence_path = root / "reports" / "baselines" / "persistence_validation" / "persistence_validation_summary.csv"
    seasonal_path = root / "reports" / "baselines" / "seasonal_climatology_validation" / "seasonal_climatology_validation_summary.csv"
    persistence = read_baseline_metrics(persistence_path, "persistence")
    seasonal = read_baseline_metrics(seasonal_path, "seasonal climatology")
    for horizon in HORIZONS:
        if int(persistence[horizon]["valid_issue_cell_pairs"]) != int(seasonal[horizon]["valid_issue_cell_pairs"]):
            raise ValueError(f"h{horizon}: persistence and seasonal baseline use different sample counts.")

    if args.exclude_training_year:
        output_dir = root / "reports" / "models" / f"xgboost_sensitivity_excluding_{args.exclude_training_year}"
        model_dir = root / "models" / f"xgboost_sensitivity_excluding_{args.exclude_training_year}"
    else:
        output_dir = root / "reports" / "models" / "xgboost_validation"
        model_dir = root / "models" / "xgboost"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("DUSTWATCH MARS — XGBoost CDOD Forecast Training")
    print(f"Project root       : {root}")
    print(f"Experiment run     : {run_tag}")
    print(f"Training years     : {', '.join(train_years)}")
    if args.exclude_training_year:
        print(f"Sensitivity exclusion: {args.exclude_training_year}")
    print(f"Validation year    : {VALIDATION_YEAR}")
    print(f"Locked test years  : {', '.join(LOCKED_TEST_YEARS)} (not opened)")
    print("Forecast horizons  : +3, +5 sols (separate models)")
    print(f"Maximum input age  : {MAX_INPUT_AGE_SOLS:g} sols")
    print(f"Samples per issue  : at most {args.max_samples_per_issue:,} per training year")
    print(f"XGBoost estimators : {args.estimators}")
    print(f"Max tree depth     : {args.max_depth}")
    print(f"CPU threads        : {args.threads}")
    print("Validation policy  : MY30 used for reporting/model selection; no early stopping")
    print("Test policy        : MY31-MY33 are not opened by this script")

    summary_rows: list[dict[str, Any]] = []
    issue_rows_all: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    model_records: dict[str, Any] = {}
    shared_coords: dict[str, np.ndarray] | None = None

    for horizon in HORIZONS:
        result, issue_rows, pred_cube, valid_cube, record = train_one_horizon(
            root, horizon, args.max_samples_per_issue, args.estimators,
            args.max_depth, args.threads, model_dir, output_dir,
            persistence, seasonal, train_years,
        )
        result["experiment_run"] = run_tag
        result["excluded_training_year_for_sensitivity"] = args.exclude_training_year or "none"
        summary_rows.append(result)
        issue_rows_all.extend(issue_rows)
        predictions[f"prediction_h{horizon}"] = pred_cube
        masks[f"valid_mask_h{horizon}"] = valid_cube
        model_records[str(horizon)] = record
        if shared_coords is None:
            # Validation coordinate arrays only; MY30 has the same schema for both horizons.
            data = read_year_arrays(root, VALIDATION_YEAR, horizon)
            shared_coords = {
                "issue_time": data["issue_time"].astype(np.float64),
                "issue_solar_longitude": data["issue_ls"].astype(np.float32),
                "latitude": data["latitude"].astype(np.float32),
                "longitude": data["longitude"].astype(np.float32),
            }
        print(
            f"\nMY30 +{horizon} | XGBoost MAE={result['pooled_area_weighted_mae']:.6f} "
            f"| persistence MAE={result['persistence_pooled_area_weighted_mae']:.6f} "
            f"| seasonal MAE={result['seasonal_climatology_pooled_area_weighted_mae']:.6f} "
            f"| skill vs persistence={result['mae_skill_vs_persistence']:+.2%} "
            f"| valid pairs={result['valid_issue_cell_pairs']:,}"
        )

    summary_path = output_dir / "xgboost_validation_summary.csv"
    issue_path = output_dir / "xgboost_validation_by_issue_time.csv"
    write_csv(summary_path, summary_rows)
    write_csv(issue_path, issue_rows_all)

    prediction_path = output_dir / "xgboost_validation_predictions.npz"
    assert shared_coords is not None
    np.savez_compressed(prediction_path, **shared_coords, **predictions, **masks)

    try:
        import xgboost as xgb
        xgb_version = xgb.__version__
    except Exception:
        xgb_version = "unknown"

    result_manifest = {
        "project": "DUSTWATCH MARS",
        "script_version": SCRIPT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_family": "XGBoost gradient-boosted decision trees",
        "experiment_run": run_tag,
        "xgboost_version": xgb_version,
        "primary_training_years": TRAIN_YEARS,
        "training_years_opened": train_years,
        "excluded_training_year_for_sensitivity": args.exclude_training_year,
        "validation_year_opened": VALIDATION_YEAR,
        "locked_test_years": LOCKED_TEST_YEARS,
        "locked_test_years_opened": False,
        "forecast_horizons_sols": list(HORIZONS),
        "maximum_input_age_sols": MAX_INPUT_AGE_SOLS,
        "sampling": {
            "method": "deterministic uniform sample without replacement within each issue time",
            "maximum_samples_per_issue_time_per_year": args.max_samples_per_issue,
            "inverse_sampling_probability_weight_correction": True,
            "spherical_cell_area_weighting": True,
            "equal_total_training_weight_per_martian_year": True,
            "objective_weight_scaling": "combined sample weights scaled to sum to training row count (mean=1); preserves relative weights and equal year contribution; required for meaningful min_child_weight threshold",
            "objective_weight_sum_is_equal_to_training_rows": True,
            "random_seed": RANDOM_SEED,
        },
        "features": FEATURE_NAMES,
        "causal_lag_definition": "Previous issue-time as-of snapshot; used only when previous issue time is 0.5 to 1.5 sols earlier; never uses future rows.",
        "model_hyperparameters": {
            "n_estimators": args.estimators,
            "max_depth": args.max_depth,
            "learning_rate": 0.04,
            "min_child_weight": 10,
            "subsample": 0.85,
            "colsample_bytree": 0.90,
            "reg_lambda": 10.0,
            "reg_alpha": 0.10,
            "tree_method": "hist",
            "device": "cpu",
            "n_jobs": args.threads,
        },
        "models": model_records,
        "metrics": summary_rows,
        "outputs": [
            str(summary_path.relative_to(root)),
            str(issue_path.relative_to(root)),
            str(prediction_path.relative_to(root)),
        ],
        "scientific_caveats": [
            "This is a research model trained on retrospective LMD IWB products, not an operational real-time Mars forecast.",
            "The future-only label mask uses the centred IWB temporal-support approximation and does not establish actual spacecraft downlink availability.",
            "Training samples are spatially and temporally correlated; row counts are not independent sample counts.",
            "Training years have different native grids, coverage, instruments and retrieval versions; these heterogeneities require year-wise interpretation.",
            "MY27 is sparse; sensitivity runs can exclude it without overwriting primary model artifacts.",
            "MY30 is used for validation/model selection and is not an independent final test.",
            "MY31-MY33 were not opened. They must remain locked until the model and evaluation protocol are frozen.",
            "Negative predictions are clipped to zero because CDOD is non-negative; clipped counts are reported.",
            "No calibrated dust-event probability or storm warning is produced by this regression model.",
        ],
    }
    manifest_out = output_dir / "xgboost_training_manifest.json"
    with manifest_out.open("w", encoding="utf-8") as handle:
        json.dump(result_manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("\nXGBOOST VALIDATION COMPARISON")
    print(f"{'Horizon':<9}{'XGB MAE':>12}{'Persist MAE':>14}{'Seasonal MAE':>14}{'Skill vs Persist':>18}")
    for row in summary_rows:
        print(
            f"+{row['forecast_horizon_sols']:<8}"
            f"{row['pooled_area_weighted_mae']:>12.6f}"
            f"{row['persistence_pooled_area_weighted_mae']:>14.6f}"
            f"{row['seasonal_climatology_pooled_area_weighted_mae']:>14.6f}"
            f"{row['mae_skill_vs_persistence']:>17.2%}"
        )
    print("\nOUTPUTS")
    print(f"  {summary_path}")
    print(f"  {issue_path}")
    print(f"  {prediction_path}")
    print(f"  {manifest_out}")
    print(f"  {model_dir / 'xgboost_cdod_h3.json'}")
    print(f"  {model_dir / 'xgboost_cdod_h5.json'}")
    print("\nTRAINING AND VALIDATION COMPLETE.")
    print(f"Only training years {', '.join(train_years)} and validation year MY30 were opened.")
    print("Locked test years MY31-MY33 were not opened.")
    print("Do not deploy this model as a validated predictor unless it beats the baselines on MY30 and then passes the locked test protocol.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
