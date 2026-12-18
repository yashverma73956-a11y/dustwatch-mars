#!/usr/bin/env python3
"""Run a year-balanced seasonal-climatology baseline for DUSTWATCH MARS.

The predictor is a training-only climatology of future CDOD targets, binned by
latitude band, longitude sector and target solar longitude (Ls). Native grids
are not regridded. To reduce resolution/coverage imbalance, each training year
first contributes its own area-weighted bin means; those yearly means are then
averaged with equal weight across years.

Sparse bins fall back hierarchically:
  1. latitude x longitude x Ls bin (requires >= 2 contributing training years)
  2. latitude x Ls bin (>= 2 years)
  3. Ls-only global seasonal bin (>= 2 years)
  4. equal-year global training mean

Only MY25-MY29 training target maps and MY30 validation targets are opened.
MY31-MY33 are not opened. The same MY30 joint sample masks as persistence are
used for evaluation, so metrics can be compared directly.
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
TRAIN_YEARS = ["MY25", "MY26", "MY27", "MY28", "MY29"]
VALIDATION_YEAR = "MY30"
LOCKED_TEST_YEARS = ["MY31", "MY32", "MY33"]
HORIZONS = (3, 5)
MAX_INPUT_AGE_SOLS = 3
LAT_BIN_DEG = 15.0
LON_BIN_DEG = 45.0
LS_BIN_DEG = 30.0
MIN_YEARS_PER_BIN = 2
EPSILON = 1e-8


def read_var(ds: Any, name: str, dtype: Any = np.float64) -> np.ndarray:
    if name not in ds.variables:
        raise ValueError(f"Required variable '{name}' is missing.")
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


def validate_manifest(manifest: dict[str, Any]) -> None:
    split = manifest.get("primary_split", {})
    if split.get("train_years") != TRAIN_YEARS:
        raise ValueError("Experiment manifest training years do not match MY25-MY29.")
    if split.get("validation_years") != [VALIDATION_YEAR]:
        raise ValueError("Experiment manifest validation year must be MY30.")
    if split.get("locked_test_years") != LOCKED_TEST_YEARS:
        raise ValueError("Experiment manifest locked test years do not match MY31-MY33.")
    if int(manifest.get("maximum_input_age_sols", -1)) != MAX_INPUT_AGE_SOLS:
        raise ValueError("Experiment manifest input-age cap must be 3 sols.")
    if set(manifest.get("forecast_horizons_sols", [])) != set(HORIZONS):
        raise ValueError("Experiment manifest horizons must be +3 and +5 sols.")


def area_weights(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
        raise ValueError("Latitude/longitude must be 1-D coordinates with at least two cells.")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Spatial coordinates contain non-finite values.")
    if np.any((lat < -90.0) | (lat > 90.0)):
        raise ValueError("Latitude outside [-90, 90].")
    order = np.argsort(lat)
    slat = lat[order]
    dlat = np.diff(slat)
    if np.any(dlat <= 0) or not np.allclose(dlat, np.median(dlat), rtol=0, atol=1e-6):
        raise ValueError("Latitude grid is not unique and regular.")
    edges = np.empty(slat.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (slat[:-1] + slat[1:])
    edges[0] = max(-90.0, slat[0] - 0.5 * dlat[0])
    edges[-1] = min(90.0, slat[-1] + 0.5 * dlat[-1])
    if not np.isclose(edges[0], -90.0, atol=1e-4) or not np.isclose(edges[-1], 90.0, atol=1e-4):
        raise ValueError("Latitude grid does not span pole-to-pole.")
    band = np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1]))
    row = np.empty_like(band)
    row[order] = band
    lon_mod = np.mod(lon, 360.0)
    lon_sorted = np.sort(lon_mod)
    dlon = np.diff(np.concatenate([lon_sorted, [lon_sorted[0] + 360.0]]))
    if np.any(dlon <= 0) or not np.allclose(dlon, np.median(dlon), rtol=0, atol=1e-5):
        raise ValueError("Longitude grid must be unique and globally regular.")
    if not np.isclose(dlon.sum(), 360.0, atol=1e-5):
        raise ValueError("Longitude grid does not span 360 degrees.")
    w = np.repeat((row / row.sum())[:, None] / lon.size, lon.size, axis=1)
    if not np.isclose(w.sum(), 1.0, atol=1e-12):
        raise AssertionError("Area weights failed normalization.")
    return w


def bin_indices(latitude: np.ndarray, longitude: np.ndarray, ls: float) -> tuple[np.ndarray, np.ndarray, int]:
    if not np.isfinite(ls):
        raise ValueError("Cannot bin a non-finite solar longitude.")
    nlat = int(round(180.0 / LAT_BIN_DEG))
    nlon = int(round(360.0 / LON_BIN_DEG))
    nls = int(round(360.0 / LS_BIN_DEG))
    lat_idx = np.floor((np.asarray(latitude) + 90.0) / LAT_BIN_DEG).astype(np.int64)
    lat_idx = np.clip(lat_idx, 0, nlat - 1)
    lon_idx = np.floor(np.mod(np.asarray(longitude), 360.0) / LON_BIN_DEG).astype(np.int64)
    lon_idx = np.clip(lon_idx, 0, nlon - 1)
    ls_idx = int(np.floor((float(ls) % 360.0) / LS_BIN_DEG))
    return lat_idx, lon_idx, min(max(ls_idx, 0), nls - 1)


def equal_year_climatology(year_sums: list[np.ndarray], year_weights: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if len(year_sums) != len(year_weights) or not year_sums:
        raise ValueError("Expected aligned per-year climatology accumulators.")
    per_year = []
    for sums, weights in zip(year_sums, year_weights):
        mean = np.full(sums.shape, np.nan, dtype=np.float64)
        np.divide(sums, weights, out=mean, where=weights > 0)
        per_year.append(mean)
    stack = np.stack(per_year, axis=0)
    count = np.sum(np.isfinite(stack), axis=0).astype(np.int16)
    total = np.nansum(stack, axis=0)
    mean = np.full(total.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=mean, where=count > 0)
    return mean, count


def build_training_climatology(root: Path, horizon: int) -> dict[str, Any]:
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise RuntimeError("netCDF4 is required; run python -m pip install netCDF4") from exc

    nlat = int(round(180.0 / LAT_BIN_DEG))
    nlon = int(round(360.0 / LON_BIN_DEG))
    nls = int(round(360.0 / LS_BIN_DEG))
    fine_size = nlat * nlon * nls
    latls_size = nlat * nls
    ls_size = nls
    fine_sums: list[np.ndarray] = []
    fine_weights: list[np.ndarray] = []
    latls_sums: list[np.ndarray] = []
    latls_weights: list[np.ndarray] = []
    ls_sums: list[np.ndarray] = []
    ls_weights: list[np.ndarray] = []
    global_means: list[float] = []
    year_counts: dict[str, int] = {}

    for year in TRAIN_YEARS:
        causal_path = root / "data" / "processed" / "causal_daily" / f"{year}_causal_daily.nc"
        mask_path = root / "data" / "processed" / "forecast_sample_masks" / f"{year}_forecast_sample_masks.nc"
        if not causal_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing training causal/mask file for {year}.")
        with Dataset(causal_path, "r") as causal, Dataset(mask_path, "r") as masks:
            issue = read_var(causal, "issue_time")
            lat = read_var(causal, "latitude")
            lon = read_var(causal, "longitude")
            issue_mask = read_var(masks, "issue_time")
            mask_lat = read_var(masks, "latitude")
            mask_lon = read_var(masks, "longitude")
            if not np.allclose(issue, issue_mask, rtol=0, atol=1e-8):
                raise ValueError(f"{year}: causal/mask issue-time coordinates differ.")
            if not np.allclose(lat, mask_lat, rtol=0, atol=1e-8) or not np.allclose(lon, mask_lon, rtol=0, atol=1e-8):
                raise ValueError(f"{year}: causal/mask spatial coordinates differ.")
            ls_arr = read_var(causal, f"target_solar_longitude_h{horizon}")
            target = read_var(causal, f"target_cdod610_h{horizon}", np.float32)
            target_valid = read_var(causal, f"target_valid_mask_h{horizon}", np.uint8)
            target_tw = read_var(causal, f"target_cdodtw_sols_h{horizon}", np.float32)
            future = read_var(masks, f"target_future_only_mask_h{horizon}", np.uint8)
            support_lead = read_var(masks, f"target_support_start_lead_sols_h{horizon}", np.float32)
            nominal = read_var(causal, f"target_nominal_time_h{horizon}")
            shape = (issue.size, lat.size, lon.size)
            if target.shape != shape or target_valid.shape != shape or target_tw.shape != shape or future.shape != shape or support_lead.shape != shape:
                raise ValueError(f"{year} h{horizon}: target/mask shape mismatch.")
            if ls_arr.shape != issue.shape or nominal.shape != issue.shape:
                raise ValueError(f"{year} h{horizon}: target Ls/time shape mismatch.")
            if not np.isin(target_valid, (0, 1)).all() or not np.isin(future, (0, 1)).all():
                raise ValueError(f"{year} h{horizon}: target masks are not binary.")
            valid_rows = np.any(target_valid == 1, axis=(1, 2))
            if np.any(valid_rows & ~np.isfinite(nominal)):
                raise ValueError(f"{year} h{horizon}: target cells exist without nominal target time.")
            finite_lead = np.isfinite(nominal - issue)
            if not finite_lead.any() or not np.allclose((nominal - issue)[finite_lead], horizon, rtol=0, atol=1e-5):
                raise ValueError(f"{year} h{horizon}: target nominal lead is not exactly {horizon} sols.")
            expected_future = ((target_valid == 1) & np.isfinite(target) & np.isfinite(target_tw)
                               & np.isfinite(support_lead) & (support_lead >= -1e-5)).astype(np.uint8)
            if not np.array_equal(future, expected_future):
                raise ValueError(f"{year} h{horizon}: future-only mask fails independent recomputation.")
            if np.any(np.any(future == 1, axis=(1, 2)) & ~np.isfinite(ls_arr)):
                raise ValueError(f"{year} h{horizon}: valid future targets have missing target solar longitude.")

            cell_area = area_weights(lat, lon).ravel()
            lat_idx, lon_idx, _ = bin_indices(lat, lon, 0.0)
            lat_grid = np.broadcast_to(lat_idx[:, None], (lat.size, lon.size))
            lon_grid = np.broadcast_to(lon_idx[None, :], (lat.size, lon.size))
            per_fine_sum = np.zeros(fine_size, dtype=np.float64)
            per_fine_w = np.zeros(fine_size, dtype=np.float64)
            per_latls_sum = np.zeros(latls_size, dtype=np.float64)
            per_latls_w = np.zeros(latls_size, dtype=np.float64)
            per_ls_sum = np.zeros(ls_size, dtype=np.float64)
            per_ls_w = np.zeros(ls_size, dtype=np.float64)
            global_sum = 0.0
            global_w = 0.0

            for i in range(issue.size):
                ls_value = float(ls_arr[i])
                if not np.isfinite(ls_value):
                    if np.any(future[i] == 1):
                        raise ValueError(f"{year} h{horizon}: non-empty future target mask has missing target Ls at row {i}.")
                    continue
                _, _, ls_idx = bin_indices(lat, lon, ls_value)
                valid = (future[i] == 1) & np.isfinite(target[i])
                if not valid.any():
                    continue
                target_flat = target[i].ravel()[valid.ravel()].astype(np.float64, copy=False)
                weights_flat = cell_area[valid.ravel()]
                fine_ids = ((lat_grid * nlon + lon_grid) * nls + ls_idx).ravel()[valid.ravel()]
                latls_ids = (lat_grid * nls + ls_idx).ravel()[valid.ravel()]
                ls_ids = np.full(target_flat.size, ls_idx, dtype=np.int64)
                per_fine_sum += np.bincount(fine_ids, weights=target_flat * weights_flat, minlength=fine_size)
                per_fine_w += np.bincount(fine_ids, weights=weights_flat, minlength=fine_size)
                per_latls_sum += np.bincount(latls_ids, weights=target_flat * weights_flat, minlength=latls_size)
                per_latls_w += np.bincount(latls_ids, weights=weights_flat, minlength=latls_size)
                per_ls_sum += np.bincount(ls_ids, weights=target_flat * weights_flat, minlength=ls_size)
                per_ls_w += np.bincount(ls_ids, weights=weights_flat, minlength=ls_size)
                global_sum += float(np.sum(target_flat * weights_flat))
                global_w += float(np.sum(weights_flat))

            if global_w <= 0:
                raise ValueError(f"{year} h{horizon}: no future-only training target cells.")
            fine_sums.append(per_fine_sum)
            fine_weights.append(per_fine_w)
            latls_sums.append(per_latls_sum)
            latls_weights.append(per_latls_w)
            ls_sums.append(per_ls_sum)
            ls_weights.append(per_ls_w)
            global_means.append(global_sum / global_w)
            year_counts[year] = int(np.count_nonzero(future))
            print(f"  {year}: target samples={year_counts[year]:,} | target Ls rows={int(np.count_nonzero(np.isfinite(ls_arr)))} | grid={lat.size}x{lon.size}")

    fine_mean, fine_year_count = equal_year_climatology(fine_sums, fine_weights)
    latls_mean, latls_year_count = equal_year_climatology(latls_sums, latls_weights)
    ls_mean, ls_year_count = equal_year_climatology(ls_sums, ls_weights)
    global_mean = float(np.mean(global_means))
    return {
        "fine_mean": fine_mean.reshape(nlat, nlon, nls),
        "fine_year_count": fine_year_count.reshape(nlat, nlon, nls),
        "latls_mean": latls_mean.reshape(nlat, nls),
        "latls_year_count": latls_year_count.reshape(nlat, nls),
        "ls_mean": ls_mean,
        "ls_year_count": ls_year_count,
        "global_mean": global_mean,
        "training_global_means": dict(zip(TRAIN_YEARS, global_means)),
        "training_target_samples": year_counts,
    }


def metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> dict[str, float]:
    err = p - y
    denom = np.abs(y) + np.abs(p)
    smape = np.zeros_like(denom, dtype=np.float64)
    np.divide(200.0 * np.abs(err), denom, out=smape, where=denom > EPSILON)
    sw = float(np.sum(w))
    if sw <= 0:
        raise ValueError("Metric weights sum to zero.")
    return {
        "mae": float(np.sum(np.abs(err) * w) / sw),
        "rmse": float(math.sqrt(np.sum((err ** 2) * w) / sw)),
        "smape_percent": float(np.sum(smape * w) / sw),
        "bias_pred_minus_obs": float(np.sum(err * w) / sw),
    }


def predict_from_climatology(clim: dict[str, Any], lat: np.ndarray, lon: np.ndarray, ls: float) -> tuple[np.ndarray, np.ndarray]:
    nlat = int(round(180.0 / LAT_BIN_DEG))
    nlon = int(round(360.0 / LON_BIN_DEG))
    nls = int(round(360.0 / LS_BIN_DEG))
    lat_idx, lon_idx, ls_idx = bin_indices(lat, lon, ls)
    fine_ids = ((lat_idx[:, None] * nlon + lon_idx[None, :]) * nls + ls_idx)
    latls_ids = (lat_idx[:, None] * nls + ls_idx)
    pred = clim["fine_mean"][lat_idx[:, None], lon_idx[None, :], ls_idx].copy()
    count = clim["fine_year_count"][lat_idx[:, None], lon_idx[None, :], ls_idx]
    level = np.zeros(pred.shape, dtype=np.uint8)  # 0=fine
    use = (count < MIN_YEARS_PER_BIN) | ~np.isfinite(pred)

    coarse = clim["latls_mean"][lat_idx, ls_idx][:, None]
    coarse_count = clim["latls_year_count"][lat_idx, ls_idx][:, None]
    coarse = np.broadcast_to(coarse, pred.shape)
    coarse_count = np.broadcast_to(coarse_count, pred.shape)
    use_coarse = use & (coarse_count >= MIN_YEARS_PER_BIN) & np.isfinite(coarse)
    pred[use_coarse] = coarse[use_coarse]
    level[use_coarse] = 1
    use = use & ~use_coarse

    seasonal = float(clim["ls_mean"][ls_idx]) if np.isfinite(clim["ls_mean"][ls_idx]) and clim["ls_year_count"][ls_idx] >= MIN_YEARS_PER_BIN else np.nan
    if np.isfinite(seasonal):
        pred[use] = seasonal
        level[use] = 2
        use[:] = False

    pred[use] = float(clim["global_mean"])
    level[use] = 3
    if not np.isfinite(pred).all():
        raise ValueError("Seasonal climatology produced non-finite predictions after fallback.")
    return pred, level


def read_persistence_summary(path: Path) -> dict[int, dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Persistence comparison summary is missing: {path}")
    rows: dict[int, dict[str, float]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("martian_year") != VALIDATION_YEAR:
                continue
            h = int(row.get("forecast_horizon_sols", row.get("horizon_sols", -1)))
            rows[h] = {
                "valid_issue_cell_pairs": float(row["valid_issue_cell_pairs"]),
                "pooled_area_weighted_mae": float(row["pooled_area_weighted_mae"]),
                "pooled_area_weighted_rmse": float(row["pooled_area_weighted_rmse"]),
                "pooled_area_weighted_smape_percent": float(row["pooled_area_weighted_smape_percent"]),
            }
    if set(rows) != set(HORIZONS):
        raise ValueError("Could not find both MY30 +3/+5 persistence metrics for an apples-to-apples comparison.")
    return rows


def evaluate_validation(root: Path, horizon: int, clim: dict[str, Any], persistence: dict[int, dict[str, float]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise RuntimeError("netCDF4 is required; install with python -m pip install netCDF4") from exc
    year = VALIDATION_YEAR
    causal_path = root / "data" / "processed" / "causal_daily" / f"{year}_causal_daily.nc"
    mask_path = root / "data" / "processed" / "forecast_sample_masks" / f"{year}_forecast_sample_masks.nc"
    if not causal_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError("MY30 validation causal or mask dataset is missing.")
    issue_rows: list[dict[str, Any]] = []
    pooled_y: list[np.ndarray] = []
    pooled_p: list[np.ndarray] = []
    pooled_w: list[np.ndarray] = []
    per_issue: list[dict[str, float]] = []
    total_coverage = 0.0
    fallback_counts = np.zeros(4, dtype=np.int64)

    with Dataset(causal_path, "r") as causal, Dataset(mask_path, "r") as masks:
        issue = read_var(causal, "issue_time")
        issue_soy = read_var(causal, "issue_soy")
        issue_ls = read_var(causal, "issue_solar_longitude")
        target_ls = read_var(causal, f"target_solar_longitude_h{horizon}")
        lat = read_var(causal, "latitude")
        lon = read_var(causal, "longitude")
        target = read_var(causal, f"target_cdod610_h{horizon}", np.float32)
        joint = read_var(masks, f"usable_pair_mask_h{horizon}_input_age_{MAX_INPUT_AGE_SOLS}d", np.uint8)
        future = read_var(masks, f"target_future_only_mask_h{horizon}", np.uint8)
        fresh = read_var(masks, f"input_fresh_mask_max_age_{MAX_INPUT_AGE_SOLS}d", np.uint8)
        target_valid = read_var(causal, f"target_valid_mask_h{horizon}", np.uint8)
        shape = (issue.size, lat.size, lon.size)
        if target.shape != shape or joint.shape != shape or future.shape != shape or fresh.shape != shape or target_valid.shape != shape:
            raise ValueError(f"MY30 h{horizon}: validation variable shape mismatch.")
        if target_ls.shape != issue.shape or issue_ls.shape != issue.shape or issue_soy.shape != issue.shape:
            raise ValueError(f"MY30 h{horizon}: validation time metadata shape mismatch.")
        if not np.isin(joint, (0, 1)).all() or not np.array_equal(joint, ((fresh == 1) & (future == 1)).astype(np.uint8)):
            raise ValueError(f"MY30 h{horizon}: joint validation mask fails component-mask check.")
        if np.any(np.any(joint == 1, axis=(1, 2)) & ~np.isfinite(target_ls)):
            raise ValueError(f"MY30 h{horizon}: valid joint samples have missing target Ls.")
        aw = area_weights(lat, lon).ravel()
        n_pairs = int(np.count_nonzero(joint))
        if n_pairs != int(persistence[horizon]["valid_issue_cell_pairs"]):
            raise ValueError(f"MY30 h{horizon}: joint sample count differs from persistence baseline.")

        for i in range(issue.size):
            selected = joint[i].ravel() == 1
            count = int(np.count_nonzero(selected))
            coverage = float(np.sum(aw[selected]) * 100.0)
            total_coverage += coverage
            if count == 0:
                issue_rows.append({
                    "martian_year": year, "horizon_sols": horizon, "issue_index": i,
                    "issue_time_sols": float(issue[i]), "issue_soy": float(issue_soy[i]) if np.isfinite(issue_soy[i]) else "",
                    "issue_solar_longitude_deg": float(issue_ls[i]) if np.isfinite(issue_ls[i]) else "",
                    "target_solar_longitude_deg": float(target_ls[i]) if np.isfinite(target_ls[i]) else "",
                    "valid_cells": 0, "area_coverage_percent": 0.0,
                    "area_weighted_mae": "", "area_weighted_rmse": "", "area_weighted_smape_percent": "",
                    "fallback_fine_cells": 0, "fallback_lat_ls_cells": 0, "fallback_ls_cells": 0, "fallback_global_cells": 0,
                })
                continue
            if not np.isfinite(target[i].ravel()[selected]).all():
                raise ValueError(f"MY30 h{horizon} issue {i}: selected target contains non-finite values.")
            pred_map, levels = predict_from_climatology(clim, lat, lon, float(target_ls[i]))
            pred_flat = pred_map.ravel()[selected].astype(np.float64)
            y = target[i].ravel()[selected].astype(np.float64)
            w = aw[selected]
            m = metrics(y, pred_flat, w)
            per_issue.append(m)
            pooled_y.append(y)
            pooled_p.append(pred_flat)
            pooled_w.append(w)
            selected_levels = levels.ravel()[selected]
            for level in range(4):
                fallback_counts[level] += int(np.count_nonzero(selected_levels == level))
            issue_rows.append({
                "martian_year": year, "horizon_sols": horizon, "issue_index": i,
                "issue_time_sols": float(issue[i]), "issue_soy": float(issue_soy[i]) if np.isfinite(issue_soy[i]) else "",
                "issue_solar_longitude_deg": float(issue_ls[i]) if np.isfinite(issue_ls[i]) else "",
                "target_solar_longitude_deg": float(target_ls[i]), "valid_cells": count,
                "area_coverage_percent": coverage, "area_weighted_mae": m["mae"],
                "area_weighted_rmse": m["rmse"], "area_weighted_smape_percent": m["smape_percent"],
                "fallback_fine_cells": int(np.count_nonzero(selected_levels == 0)),
                "fallback_lat_ls_cells": int(np.count_nonzero(selected_levels == 1)),
                "fallback_ls_cells": int(np.count_nonzero(selected_levels == 2)),
                "fallback_global_cells": int(np.count_nonzero(selected_levels == 3)),
            })

    if not pooled_y:
        raise ValueError(f"MY30 h{horizon}: no usable validation samples.")
    y_all = np.concatenate(pooled_y)
    p_all = np.concatenate(pooled_p)
    w_all = np.concatenate(pooled_w)
    pooled = metrics(y_all, p_all, w_all)
    pers = persistence[horizon]
    n = int(y_all.size)
    result = {
        "martian_year": VALIDATION_YEAR,
        "split": "validation",
        "forecast_horizon_sols": horizon,
        "baseline": "year_balanced_seasonal_climatology",
        "prediction_definition": f"Equal-year means of future-only training targets in {LAT_BIN_DEG:g}deg latitude x {LON_BIN_DEG:g}deg longitude x {LS_BIN_DEG:g}deg target-Ls bins; hierarchical sparse-bin fallback.",
        "training_years": ",".join(TRAIN_YEARS),
        "minimum_training_years_per_bin": MIN_YEARS_PER_BIN,
        "maximum_input_age_sols_for_evaluation_mask": MAX_INPUT_AGE_SOLS,
        "valid_issue_cell_pairs": n,
        "issue_times_total": int(issue.size),
        "issue_times_with_samples": int(len(per_issue)),
        "zero_sample_issue_times": int(issue.size - len(per_issue)),
        "mean_issue_time_area_coverage_percent": float(total_coverage / issue.size),
        "pooled_area_weighted_mae": pooled["mae"],
        "pooled_area_weighted_rmse": pooled["rmse"],
        "pooled_area_weighted_smape_percent": pooled["smape_percent"],
        "pooled_area_weighted_bias": pooled["bias_pred_minus_obs"],
        "mean_issue_time_area_weighted_mae": float(np.mean([x["mae"] for x in per_issue])),
        "mean_issue_time_area_weighted_rmse": float(np.mean([x["rmse"] for x in per_issue])),
        "mean_issue_time_area_weighted_smape_percent": float(np.mean([x["smape_percent"] for x in per_issue])),
        "persistence_pooled_area_weighted_mae": pers["pooled_area_weighted_mae"],
        "persistence_pooled_area_weighted_rmse": pers["pooled_area_weighted_rmse"],
        "persistence_pooled_area_weighted_smape_percent": pers["pooled_area_weighted_smape_percent"],
        "mae_skill_vs_persistence": 1.0 - pooled["mae"] / pers["pooled_area_weighted_mae"],
        "rmse_skill_vs_persistence": 1.0 - pooled["rmse"] / pers["pooled_area_weighted_rmse"],
        "fallback_fine_cells": int(fallback_counts[0]),
        "fallback_lat_ls_cells": int(fallback_counts[1]),
        "fallback_ls_cells": int(fallback_counts[2]),
        "fallback_global_cells": int(fallback_counts[3]),
        "source_dataset_version": attr_text(causal, "source_dataset_version", "unknown"),
        "source_instruments_year_level": attr_text(causal, "source_instruments_year_level", "unknown"),
    }
    return result, issue_rows


def self_test() -> None:
    lat = np.array([-45.0, 45.0])
    lon = np.array([0.0, 90.0, 180.0, 270.0])
    if not np.isclose(area_weights(lat, lon).sum(), 1.0):
        raise AssertionError("Spherical area weights did not normalize.")
    li, oi, si = bin_indices(np.array([-90, 0, 90]), np.array([0, 45, 359]), 360.0)
    if li.tolist() != [0, 6, 11] or oi.tolist() != [0, 1, 7] or si != 0:
        raise AssertionError("Latitude/longitude/Ls binning test failed.")
    means, counts = equal_year_climatology(
        [np.array([2.0, np.nan]), np.array([4.0, 8.0])],
        [np.array([1.0, 0.0]), np.array([1.0, 1.0])],
    )
    if not np.allclose(means, np.array([3.0, 8.0]), equal_nan=True) or counts.tolist() != [2, 1]:
        raise AssertionError("Equal-year climatology weighting test failed.")
    m = metrics(np.array([1.0, 2.0]), np.array([1.0, 3.0]), np.array([0.25, 0.75]))
    if not np.isclose(m["mae"], 0.75) or not np.isclose(m["bias_pred_minus_obs"], 0.75):
        raise AssertionError("Weighted metric test failed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Seasonal climatology baseline self-tests passed.")
        return 0

    root = args.project_root.resolve()
    output_dir = root / "reports" / "baselines" / "seasonal_climatology_validation"
    manifest = load_json(root / "reports" / "experiment_design" / "experiment_split_manifest.json")
    validate_manifest(manifest)
    persistence_path = root / "reports" / "baselines" / "persistence_validation" / "persistence_validation_summary.csv"
    persistence = read_persistence_summary(persistence_path)

    print("DUSTWATCH MARS — Year-Balanced Seasonal Climatology Baseline")
    print(f"Project root       : {root}")
    print(f"Training years     : {', '.join(TRAIN_YEARS)}")
    print(f"Validation year    : {VALIDATION_YEAR}")
    print(f"Locked test years  : {', '.join(LOCKED_TEST_YEARS)} (not opened)")
    print(f"Bins               : {LAT_BIN_DEG:g}deg lat x {LON_BIN_DEG:g}deg lon x {LS_BIN_DEG:g}deg target Ls")
    print(f"Minimum bin support: {MIN_YEARS_PER_BIN} training years")
    print("\nBuilding training-only climatologies...")

    summary_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []
    training_records: dict[str, Any] = {}
    for h in HORIZONS:
        print(f"\nHorizon +{h} sols")
        climatology = build_training_climatology(root, h)
        training_records[str(h)] = {
            "training_global_means_by_year": climatology["training_global_means"],
            "future_only_target_samples_by_year": climatology["training_target_samples"],
        }
        summary, rows = evaluate_validation(root, h, climatology, persistence)
        summary_rows.append(summary)
        issue_rows.extend(rows)
        print(
            f"  MY30 +{h} | pairs={summary['valid_issue_cell_pairs']:,} "
            f"| seasonal MAE={summary['pooled_area_weighted_mae']:.6f} "
            f"| persistence MAE={summary['persistence_pooled_area_weighted_mae']:.6f} "
            f"| MAE skill={summary['mae_skill_vs_persistence']:+.2%} "
            f"| coverage={summary['mean_issue_time_area_coverage_percent']:.2f}%"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "seasonal_climatology_validation_summary.csv"
    issue_path = output_dir / "seasonal_climatology_validation_by_issue_time.csv"
    manifest_path = output_dir / "seasonal_climatology_validation_manifest.json"
    write_csv(summary_path, summary_rows)
    write_csv(issue_path, issue_rows)
    result_manifest = {
        "project": "DUSTWATCH MARS",
        "script_version": SCRIPT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": "year_balanced_seasonal_climatology",
        "training_years_opened": TRAIN_YEARS,
        "validation_year_opened": VALIDATION_YEAR,
        "locked_test_years": LOCKED_TEST_YEARS,
        "locked_test_years_opened": False,
        "horizons_sols": list(HORIZONS),
        "maximum_input_age_sols_for_validation_mask": MAX_INPUT_AGE_SOLS,
        "binning": {"latitude_band_deg": LAT_BIN_DEG, "longitude_sector_deg": LON_BIN_DEG, "target_solar_longitude_bin_deg": LS_BIN_DEG},
        "minimum_training_years_per_bin": MIN_YEARS_PER_BIN,
        "year_balancing": "Compute area-weighted bin means within each training year, then average available year means equally.",
        "sparse_bin_fallback": ["lat_lon_ls", "lat_ls", "ls_only", "global_equal_year_mean"],
        "training_records": training_records,
        "scientific_caveats": [
            "This is a seasonal climatology baseline, not a dynamical or machine-learning forecast.",
            "Training labels are future-only retrospective IWB target estimates; temporal support uses the centred-window approximation.",
            "The baseline uses no validation-year CDOD values to construct the climatology.",
            "Validation is evaluated on exactly the same MY30 joint masks as persistence.",
            "Native grids are preserved; latitude/longitude/Ls bins aggregate observations without regridding the maps.",
            "Adjacent issue times and neighbouring grid cells are correlated; issue-cell pairs are not independent samples.",
            "MY31-MY33 were not opened.",
        ],
        "outputs": [str(summary_path.relative_to(root)), str(issue_path.relative_to(root))],
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(result_manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("\nCOMPARISON SUMMARY")
    print(f"{'Horizon':<10}{'Seasonal MAE':>15}{'Persistence MAE':>19}{'MAE skill':>13}{'RMSE skill':>13}")
    for r in summary_rows:
        print(f"+{r['forecast_horizon_sols']:<9}{r['pooled_area_weighted_mae']:>15.6f}{r['persistence_pooled_area_weighted_mae']:>19.6f}{r['mae_skill_vs_persistence']:>12.2%}{r['rmse_skill_vs_persistence']:>12.2%}")
    print("\nOUTPUTS")
    print(f"  {summary_path}")
    print(f"  {issue_path}")
    print(f"  {manifest_path}")
    print("\nBASELINE COMPLETE. Training years MY25-MY29 and validation year MY30 were opened.")
    print("Locked test years MY31-MY33 were not opened.")
    print("A negative skill score means this climatology is worse than persistence.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
