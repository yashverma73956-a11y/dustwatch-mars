#!/usr/bin/env python3
"""One-time locked test evaluation for DUSTWATCH MARS XGBoost candidates.

Candidate models are the MY27-excluded models trained on MY25, MY26, MY28,
MY29 and selected using MY30 validation. The script never fits or tunes a model.

Run once in two phases:
  1) preflight (default): freezes/hashes artifacts; does NOT open MY31-MY33.
  2) --confirm-test-access: opens MY31-MY33 and evaluates XGBoost vs persistence.

After test access starts, the output directory contains a lock marker. Do not
rerun, retune or replace candidate models after seeing the locked-test results.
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

SCRIPT_VERSION = "1.0.0"
TRAIN_YEARS = ["MY25", "MY26", "MY28", "MY29"]
VALIDATION_YEAR = "MY30"
TEST_YEARS = ["MY31", "MY32", "MY33"]
HORIZONS = (3, 5)
MAX_INPUT_AGE_SOLS = 3.0
RUN_NAME = "locked_test_xgboost_excluding_MY27"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def weighted_metrics(y: np.ndarray, pred: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if y.shape != pred.shape or y.shape != weights.shape or y.size == 0:
        raise ValueError("Metric arrays must be non-empty and have identical shapes.")
    if not np.isfinite(y).all() or not np.isfinite(pred).all() or not np.isfinite(weights).all():
        raise ValueError("Metric arrays contain non-finite values.")
    if np.any(weights < 0.0) or float(weights.sum()) <= 0.0:
        raise ValueError("Metric weights must be non-negative with positive sum.")
    error = pred - y
    denom = np.abs(y) + np.abs(pred)
    smape = np.zeros_like(denom)
    np.divide(200.0 * np.abs(error), denom, out=smape, where=denom > 1e-8)
    total = float(weights.sum())
    return {
        "mae": float(np.sum(np.abs(error) * weights) / total),
        "rmse": float(np.sqrt(np.sum((error ** 2) * weights) / total)),
        "smape_percent": float(np.sum(smape * weights) / total),
        "bias_pred_minus_obs": float(np.sum(error * weights) / total),
    }


def preflight(root: Path) -> dict[str, Any]:
    """Verify and freeze selected model artifacts without opening test datasets."""
    split_path = root / "reports" / "experiment_design" / "experiment_split_manifest.json"
    model_dir = root / "models" / "xgboost_sensitivity_excluding_MY27"
    train_manifest_path = root / "reports" / "models" / "xgboost_sensitivity_excluding_MY27" / "xgboost_training_manifest.json"
    validation_path = root / "reports" / "models" / "xgboost_sensitivity_excluding_MY27" / "xgboost_validation_summary.csv"
    freeze_path = model_dir / "MODEL_FREEZE_MANIFEST.json"

    split = load_json(split_path)
    primary = split.get("primary_split", {})
    if primary.get("validation_years") != [VALIDATION_YEAR] or primary.get("locked_test_years") != TEST_YEARS:
        raise ValueError("Experiment split manifest does not match MY30 validation and MY31-MY33 locked test.")

    train_manifest = load_json(train_manifest_path)
    if train_manifest.get("training_years_opened") != TRAIN_YEARS:
        raise ValueError(f"Candidate training years must be exactly {TRAIN_YEARS}.")
    if train_manifest.get("validation_year_opened") != VALIDATION_YEAR:
        raise ValueError("Candidate must have been selected using MY30 validation.")
    if train_manifest.get("locked_test_years_opened") is not False:
        raise ValueError("Training manifest does not certify that locked test years remained unopened.")
    if train_manifest.get("locked_test_years") != TEST_YEARS:
        raise ValueError("Training manifest locked-test declaration does not match MY31-MY33.")
    if float(train_manifest.get("maximum_input_age_sols", -1)) != MAX_INPUT_AGE_SOLS:
        raise ValueError("Candidate input-age cap must be 3 sols.")

    feature_names = train_manifest.get("features")
    if not isinstance(feature_names, list) or len(feature_names) != 19:
        raise ValueError("Candidate training manifest must declare the expected 19 features.")

    validation_rows = read_csv(validation_path)
    validation_by_h = {}
    for row in validation_rows:
        h = int(float(row.get("forecast_horizon_sols", row.get("horizon_sols", -1))))
        validation_by_h[h] = row
    if set(validation_by_h) != set(HORIZONS):
        raise ValueError("Sensitivity validation summary must contain both +3 and +5-sol results.")

    model_files = {h: model_dir / f"xgboost_cdod_h{h}.json" for h in HORIZONS}
    for h, path in model_files.items():
        if not path.is_file() or path.stat().st_size < 1000:
            raise FileNotFoundError(f"Candidate model is missing or unexpectedly small: {path}")
        row = validation_by_h[h]
        skill = float(row["mae_skill_vs_persistence"])
        mae = float(row["pooled_area_weighted_mae"])
        if not (math.isfinite(skill) and math.isfinite(mae) and mae > 0):
            raise ValueError(f"MY30 validation metrics are invalid for +{h} sols.")
        if skill <= 0:
            raise ValueError(f"Candidate does not beat persistence on MY30 at +{h} sols; refusing to freeze it.")

    artifacts = {
        "split_manifest_sha256": sha256(split_path),
        "training_manifest_sha256": sha256(train_manifest_path),
        "validation_summary_sha256": sha256(validation_path),
        "model_sha256": {str(h): sha256(path) for h, path in model_files.items()},
        "model_bytes": {str(h): path.stat().st_size for h, path in model_files.items()},
    }
    freeze = {
        "project": "DUSTWATCH MARS",
        "freeze_schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_FOR_ONE_TIME_LOCKED_TEST",
        "candidate": "XGBoost sensitivity model excluding MY27",
        "training_years": TRAIN_YEARS,
        "validation_year": VALIDATION_YEAR,
        "locked_test_years": TEST_YEARS,
        "locked_test_years_opened_at_freeze": False,
        "forecast_horizons_sols": list(HORIZONS),
        "maximum_input_age_sols": MAX_INPUT_AGE_SOLS,
        "feature_names": feature_names,
        "xgboost_version": train_manifest.get("xgboost_version", "unknown"),
        "model_hyperparameters": train_manifest.get("model_hyperparameters", {}),
        "validation_results": {
            str(h): {
                "mae": float(validation_by_h[h]["pooled_area_weighted_mae"]),
                "persistence_mae": float(validation_by_h[h]["persistence_pooled_area_weighted_mae"]),
                "mae_skill_vs_persistence": float(validation_by_h[h]["mae_skill_vs_persistence"]),
            }
            for h in HORIZONS
        },
        "artifact_hashes": artifacts,
        "protocol": "No retraining, hyperparameter changes, feature changes or model selection after locked test access.",
    }

    if freeze_path.exists():
        existing = load_json(freeze_path)
        old_hashes = existing.get("artifact_hashes", {})
        if old_hashes != artifacts:
            raise RuntimeError(
                "A model freeze already exists but candidate artifacts have changed. "
                "Do not overwrite a frozen candidate; resolve provenance before test access."
            )
        print(f"Existing model freeze verified: {freeze_path}")
    else:
        freeze_path.parent.mkdir(parents=True, exist_ok=True)
        with freeze_path.open("w", encoding="utf-8") as handle:
            json.dump(freeze, handle, indent=2, ensure_ascii=False)
        print(f"Model freeze created: {freeze_path}")

    # Check path existence only; deliberately do not open the three test datasets.
    missing_test_paths = []
    for year in TEST_YEARS:
        for path in (
            root / "data" / "processed" / "causal_daily" / f"{year}_causal_daily.nc",
            root / "data" / "processed" / "forecast_sample_masks" / f"{year}_forecast_sample_masks.nc",
        ):
            if not path.is_file():
                missing_test_paths.append(str(path))
    if missing_test_paths:
        raise FileNotFoundError("Test data file(s) missing: " + "; ".join(missing_test_paths))

    # Load the frozen boosters during preflight, before any test data are opened.
    loaded_models = load_models(model_files, len(feature_names))
    return {
        "freeze_path": freeze_path,
        "model_files": model_files,
        "models": loaded_models,
        "train_manifest": train_manifest,
        "freeze": freeze,
    }


def load_models(model_files: dict[int, Path], feature_count: int) -> dict[int, Any]:
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("xgboost is required. Install with: python -m pip install xgboost") from exc
    models = {}
    for h, path in model_files.items():
        model = XGBRegressor()
        model.load_model(path)
        booster_features = int(model.get_booster().num_features())
        if booster_features != feature_count:
            raise ValueError(f"+{h} model expects {booster_features} features; freeze declares {feature_count}.")
        models[h] = model
    return models


def evaluate_locked_test(root: Path, frozen: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    # Import the exact training feature pipeline. This preserves the same causal feature definitions.
    from train_xgboost_forecasts import (
        HORIZONS as TRAIN_HORIZONS,
        MAX_INPUT_AGE_SOLS as TRAIN_AGE_CAP,
        make_feature_rows,
        read_year_arrays,
        spherical_cell_weights,
    )
    if tuple(TRAIN_HORIZONS) != HORIZONS or float(TRAIN_AGE_CAP) != MAX_INPUT_AGE_SOLS:
        raise RuntimeError("Training feature module constants differ from the frozen evaluation protocol.")

    models = frozen["models"]
    annual_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []
    seasonal_rows: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}

    # Gather equal-year pooled metric arrays separately for each horizon.
    pooled_by_h: dict[int, dict[str, list[np.ndarray]]] = {
        h: {"y": [], "xgb": [], "persist": [], "w": []} for h in HORIZONS
    }
    year_metric_by_h: dict[int, list[dict[str, float]]] = {h: [] for h in HORIZONS}

    for year in TEST_YEARS:
        print(f"\nOpening locked test year {year} for final evaluation...")
        for horizon in HORIZONS:
            data = read_year_arrays(root, year, horizon)
            area = spherical_cell_weights(data["latitude"], data["longitude"])
            nt, nlat, nlon = data["joint"].shape
            pred_cube = np.full((nt, nlat, nlon), np.nan, dtype=np.float32)
            persist_cube = np.full_like(pred_cube, np.nan)
            target_cube = np.full_like(pred_cube, np.nan)
            valid_cube = (data["joint"] == 1).astype(np.uint8)

            all_y: list[np.ndarray] = []
            all_xgb: list[np.ndarray] = []
            all_persist: list[np.ndarray] = []
            all_w: list[np.ndarray] = []
            issue_xgb_metrics: list[dict[str, float]] = []
            issue_persist_metrics: list[dict[str, float]] = []
            total_coverage = 0.0
            wins = 0
            compared_issue_times = 0
            seasonal_acc: dict[int, dict[str, list[np.ndarray]]] = {}

            for issue_index in range(nt):
                selected = np.flatnonzero(data["joint"][issue_index].ravel() == 1)
                coverage = float(area[selected].sum() * 100.0) if selected.size else 0.0
                total_coverage += coverage
                issue_ls = float(data["issue_ls"][issue_index]) if np.isfinite(data["issue_ls"][issue_index]) else float("nan")
                if selected.size == 0:
                    issue_rows.append({
                        "martian_year": year,
                        "horizon_sols": horizon,
                        "issue_index": issue_index,
                        "issue_time_sols": float(data["issue_time"][issue_index]),
                        "issue_solar_longitude_deg": issue_ls if math.isfinite(issue_ls) else "",
                        "ls_bin_start_deg": int(math.floor((issue_ls % 360.0) / 30.0) * 30) if math.isfinite(issue_ls) else "",
                        "valid_cells": 0,
                        "area_coverage_percent": 0.0,
                        "xgb_area_weighted_mae": "",
                        "persistence_area_weighted_mae": "",
                        "xgb_mae_skill_vs_persistence": "",
                        "xgb_better_issue_time": "",
                    })
                    continue

                X = make_feature_rows(data, issue_index, selected)
                raw_pred = models[horizon].predict(X).astype(np.float32, copy=False)
                pred = np.maximum(raw_pred, 0.0)
                y = data["target"][issue_index].ravel()[selected].astype(np.float32, copy=False)
                persistence = data["input_cdod"][issue_index].ravel()[selected].astype(np.float32, copy=False)
                if not np.isfinite(pred).all() or not np.isfinite(y).all() or not np.isfinite(persistence).all():
                    raise ValueError(f"{year} h{horizon} issue {issue_index}: non-finite prediction/target/input on selected mask.")

                pred_cube[issue_index].ravel()[selected] = pred
                persist_cube[issue_index].ravel()[selected] = persistence
                target_cube[issue_index].ravel()[selected] = y
                w = area[selected]
                xm = weighted_metrics(y, pred, w)
                pm = weighted_metrics(y, persistence, w)
                issue_xgb_metrics.append(xm)
                issue_persist_metrics.append(pm)
                wins += int(xm["mae"] < pm["mae"])
                compared_issue_times += 1
                all_y.append(y)
                all_xgb.append(pred)
                all_persist.append(persistence)
                all_w.append(w)

                ls_bin = int(math.floor((issue_ls % 360.0) / 30.0) * 30) if math.isfinite(issue_ls) else -1
                if ls_bin >= 0:
                    slot = seasonal_acc.setdefault(ls_bin, {"y": [], "xgb": [], "persist": [], "w": []})
                    slot["y"].append(y)
                    slot["xgb"].append(pred)
                    slot["persist"].append(persistence)
                    slot["w"].append(w)

                issue_rows.append({
                    "martian_year": year,
                    "horizon_sols": horizon,
                    "issue_index": issue_index,
                    "issue_time_sols": float(data["issue_time"][issue_index]),
                    "issue_solar_longitude_deg": issue_ls if math.isfinite(issue_ls) else "",
                    "ls_bin_start_deg": ls_bin if ls_bin >= 0 else "",
                    "valid_cells": int(selected.size),
                    "area_coverage_percent": coverage,
                    "xgb_area_weighted_mae": xm["mae"],
                    "persistence_area_weighted_mae": pm["mae"],
                    "xgb_mae_skill_vs_persistence": (1.0 - xm["mae"] / pm["mae"]) if pm["mae"] > 0 else "",
                    "xgb_better_issue_time": bool(xm["mae"] < pm["mae"]),
                })

            if not all_y:
                raise ValueError(f"{year} h{horizon}: no usable locked-test pairs.")
            y_all = np.concatenate(all_y)
            xgb_all = np.concatenate(all_xgb)
            persist_all = np.concatenate(all_persist)
            w_all = np.concatenate(all_w)
            xm_year = weighted_metrics(y_all, xgb_all, w_all)
            pm_year = weighted_metrics(y_all, persist_all, w_all)
            skill = 1.0 - xm_year["mae"] / pm_year["mae"] if pm_year["mae"] > 0 else float("nan")
            annual_row = {
                "martian_year": year,
                "horizon_sols": horizon,
                "grid_rows": nlat,
                "grid_columns": nlon,
                "issue_times_total": nt,
                "issue_times_with_samples": compared_issue_times,
                "zero_sample_issue_times": nt - compared_issue_times,
                "valid_issue_cell_pairs": int(y_all.size),
                "mean_issue_time_area_coverage_percent": total_coverage / nt,
                "xgb_area_weighted_mae": xm_year["mae"],
                "xgb_area_weighted_rmse": xm_year["rmse"],
                "xgb_area_weighted_smape_percent": xm_year["smape_percent"],
                "xgb_area_weighted_bias": xm_year["bias_pred_minus_obs"],
                "persistence_area_weighted_mae": pm_year["mae"],
                "persistence_area_weighted_rmse": pm_year["rmse"],
                "persistence_area_weighted_smape_percent": pm_year["smape_percent"],
                "persistence_area_weighted_bias": pm_year["bias_pred_minus_obs"],
                "mae_skill_vs_persistence": skill,
                "rmse_skill_vs_persistence": 1.0 - xm_year["rmse"] / pm_year["rmse"] if pm_year["rmse"] > 0 else float("nan"),
                "xgb_winning_issue_times": wins,
                "xgb_winning_issue_time_percent": 100.0 * wins / compared_issue_times if compared_issue_times else float("nan"),
                "mean_issue_time_xgb_mae": float(np.mean([m["mae"] for m in issue_xgb_metrics])),
                "mean_issue_time_persistence_mae": float(np.mean([m["mae"] for m in issue_persist_metrics])),
                "source_dataset_version": data["source_dataset_version"],
                "source_instruments_year_level": data["source_instruments_year_level"],
                "source_file": data["source_file"],
            }
            annual_rows.append(annual_row)
            year_metric_by_h[horizon].append({
                "xgb": xm_year,
                "persistence": pm_year,
                "weight_total": float(w_all.sum()),
            })
            pooled_by_h[horizon]["y"].append(y_all)
            pooled_by_h[horizon]["xgb"].append(xgb_all)
            pooled_by_h[horizon]["persist"].append(persist_all)
            # Each Martian year gets exactly one-third of pooled test weight.
            pooled_by_h[horizon]["w"].append(w_all / float(w_all.sum()) / len(TEST_YEARS))

            for ls_bin, slot in sorted(seasonal_acc.items()):
                sy = np.concatenate(slot["y"])
                sx = np.concatenate(slot["xgb"])
                sp = np.concatenate(slot["persist"])
                sw = np.concatenate(slot["w"])
                smx = weighted_metrics(sy, sx, sw)
                smp = weighted_metrics(sy, sp, sw)
                # Seasonal rows are calculated within one year; cross-year means below can be formed transparently.
                seasonal_rows.append({
                    "martian_year": year,
                    "horizon_sols": horizon,
                    "ls_bin_start_deg": ls_bin,
                    "ls_bin_end_deg": ls_bin + 30,
                    "issue_times": sum(1 for row in issue_rows if row["martian_year"] == year and row["horizon_sols"] == horizon and row["ls_bin_start_deg"] == ls_bin and row["valid_cells"] > 0),
                    "valid_issue_cell_pairs": int(sy.size),
                    "xgb_area_weighted_mae": smx["mae"],
                    "persistence_area_weighted_mae": smp["mae"],
                    "mae_skill_vs_persistence": 1.0 - smx["mae"] / smp["mae"] if smp["mae"] > 0 else float("nan"),
                })

            for key, arr in {
                f"{year}_h{horizon}_prediction_xgb": pred_cube,
                f"{year}_h{horizon}_prediction_persistence": persist_cube,
                f"{year}_h{horizon}_target": target_cube,
                f"{year}_h{horizon}_valid_mask": valid_cube,
                f"{year}_h{horizon}_issue_time": data["issue_time"].astype(np.float64),
                f"{year}_h{horizon}_issue_ls": data["issue_ls"].astype(np.float32),
                f"{year}_h{horizon}_latitude": data["latitude"].astype(np.float32),
                f"{year}_h{horizon}_longitude": data["longitude"].astype(np.float32),
            }.items():
                predictions[key] = arr

            print(
                f"  {year} +{horizon}: XGB MAE={xm_year['mae']:.6f} "
                f"| persistence MAE={pm_year['mae']:.6f} "
                f"| skill={skill:+.2%} | pairs={y_all.size:,} "
                f"| mean coverage={annual_row['mean_issue_time_area_coverage_percent']:.2f}%"
            )

    # Equal-year pooled metrics: each Martian year contributes one-third regardless of usable pair count.
    pooled_rows: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        parts = pooled_by_h[horizon]
        y_all = np.concatenate(parts["y"])
        xgb_all = np.concatenate(parts["xgb"])
        persist_all = np.concatenate(parts["persist"])
        weights = np.concatenate(parts["w"])
        xm = weighted_metrics(y_all, xgb_all, weights)
        pm = weighted_metrics(y_all, persist_all, weights)
        pooled_rows.append({
            "martian_year": "MY31-MY33_EQUAL_YEAR_AGGREGATE",
            "horizon_sols": horizon,
            "valid_issue_cell_pairs_total": int(y_all.size),
            "xgb_equal_year_area_weighted_mae": xm["mae"],
            "xgb_equal_year_area_weighted_rmse": xm["rmse"],
            "xgb_equal_year_area_weighted_smape_percent": xm["smape_percent"],
            "xgb_equal_year_area_weighted_bias": xm["bias_pred_minus_obs"],
            "persistence_equal_year_area_weighted_mae": pm["mae"],
            "persistence_equal_year_area_weighted_rmse": pm["rmse"],
            "persistence_equal_year_area_weighted_smape_percent": pm["smape_percent"],
            "persistence_equal_year_area_weighted_bias": pm["bias_pred_minus_obs"],
            "mae_skill_vs_persistence": 1.0 - xm["mae"] / pm["mae"] if pm["mae"] > 0 else float("nan"),
            "rmse_skill_vs_persistence": 1.0 - xm["rmse"] / pm["rmse"] if pm["rmse"] > 0 else float("nan"),
            "year_mean_mae_skill_percent": 100.0 * float(np.mean([
                1.0 - item["xgb"]["mae"] / item["persistence"]["mae"]
                for item in year_metric_by_h[horizon]
            ])),
        })

    return annual_rows, issue_rows, seasonal_rows, pooled_rows, predictions


def self_test() -> None:
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 2.5, 2.0])
    w = np.array([0.2, 0.3, 0.5])
    result = weighted_metrics(y, p, w)
    if not np.isclose(result["mae"], 0.65):
        raise AssertionError("Weighted MAE self-test failed.")
    if not np.isclose(result["bias_pred_minus_obs"], -0.35):
        raise AssertionError("Weighted bias self-test failed.")
    if not np.isfinite(result["rmse"]) or result["rmse"] <= 0:
        raise AssertionError("Weighted RMSE self-test failed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--confirm-test-access", action="store_true", help="Explicitly open the locked test years. This is a one-time final evaluation.")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        print("Locked-test evaluator self-tests passed (no project datasets opened).")
        return 0

    root = args.project_root.resolve()
    frozen = preflight(root)
    print("DUSTWATCH MARS — Locked Test Evaluation Preflight")
    print(f"Project root       : {root}")
    print(f"Candidate model    : MY27-excluded XGBoost")
    print(f"Training years     : {', '.join(TRAIN_YEARS)}")
    print(f"Validation year    : {VALIDATION_YEAR}")
    print(f"Locked test years  : {', '.join(TEST_YEARS)}")
    print("Horizons           : +3, +5 sols")
    print("Model freeze       : VERIFIED")
    for h in HORIZONS:
        v = frozen["freeze"]["validation_results"][str(h)]
        print(f"MY30 +{h}: MAE={v['mae']:.6f} | persistence={v['persistence_mae']:.6f} | skill={v['mae_skill_vs_persistence']:+.2%}")
    print(f"Test dataset paths : present (not opened)")
    print(f"Freeze manifest    : {frozen['freeze_path']}")
    if not args.confirm_test_access:
        print("\nPREFLIGHT COMPLETE. MY31-MY33 were NOT opened.")
        print("After reviewing this freeze, run once with --confirm-test-access to perform final evaluation.")
        return 0

    output_dir = root / "reports" / "models" / RUN_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    start_marker = output_dir / "LOCKED_TEST_ACCESS_STARTED.json"
    final_manifest_path = output_dir / "locked_test_evaluation_manifest.json"
    if start_marker.exists() or final_manifest_path.exists():
        raise RuntimeError(
            "Locked test evaluation has already started or completed. Refusing to rerun. "
            "Use the existing outputs; do not repeat test access."
        )

    start_record = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "test_years": TEST_YEARS,
        "frozen_model_hashes": frozen["freeze"]["artifact_hashes"]["model_sha256"],
        "one_time_evaluation": True,
    }
    with start_marker.open("w", encoding="utf-8") as handle:
        json.dump(start_record, handle, indent=2)

    print("\nLOCKED TEST ACCESS CONFIRMED. Evaluating MY31-MY33 now.")
    annual, issues, seasonal, pooled_rows, prediction_arrays = evaluate_locked_test(root, frozen)
    annual_path = output_dir / "locked_test_by_year.csv"
    issue_path = output_dir / "locked_test_by_issue_time.csv"
    seasonal_path = output_dir / "locked_test_by_season.csv"
    prediction_path = output_dir / "locked_test_predictions.npz"
    summary_path = output_dir / "locked_test_summary.csv"

    # Equal-year pooled results use each Martian year's normalized area weights
    # and give the three test years exactly one-third of total evaluation weight.
    summary_rows = []
    for pooled in pooled_rows:
        summary_rows.append({
            "martian_year": pooled["martian_year"],
            "horizon_sols": pooled["horizon_sols"],
            "valid_issue_cell_pairs_total": pooled["valid_issue_cell_pairs_total"],
            "xgb_equal_year_area_weighted_mae": pooled["xgb_equal_year_area_weighted_mae"],
            "xgb_equal_year_area_weighted_rmse": pooled["xgb_equal_year_area_weighted_rmse"],
            "xgb_equal_year_area_weighted_smape_percent": pooled["xgb_equal_year_area_weighted_smape_percent"],
            "xgb_equal_year_area_weighted_bias": pooled["xgb_equal_year_area_weighted_bias"],
            "persistence_equal_year_area_weighted_mae": pooled["persistence_equal_year_area_weighted_mae"],
            "persistence_equal_year_area_weighted_rmse": pooled["persistence_equal_year_area_weighted_rmse"],
            "persistence_equal_year_area_weighted_smape_percent": pooled["persistence_equal_year_area_weighted_smape_percent"],
            "persistence_equal_year_area_weighted_bias": pooled["persistence_equal_year_area_weighted_bias"],
            "mae_skill_vs_persistence": pooled["mae_skill_vs_persistence"],
            "rmse_skill_vs_persistence": pooled["rmse_skill_vs_persistence"],
            "mean_annual_mae_skill_percent": pooled["year_mean_mae_skill_percent"],
        })

    write_csv(annual_path, annual)
    write_csv(issue_path, issues)
    write_csv(seasonal_path, seasonal)
    write_csv(summary_path, summary_rows)
    np.savez_compressed(prediction_path, **prediction_arrays)

    manifest = {
        "project": "DUSTWATCH MARS",
        "evaluator_version": SCRIPT_VERSION,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_status": "COMPLETED_ONE_TIME_LOCKED_TEST",
        "candidate": "MY27-excluded XGBoost; no retraining after MY30 validation",
        "training_years": TRAIN_YEARS,
        "validation_year": VALIDATION_YEAR,
        "test_years_opened": TEST_YEARS,
        "forecast_horizons_sols": list(HORIZONS),
        "maximum_input_age_sols": MAX_INPUT_AGE_SOLS,
        "model_freeze_manifest": str(frozen["freeze_path"].relative_to(root)),
        "frozen_model_hashes": frozen["freeze"]["artifact_hashes"]["model_sha256"],
        "outputs": [str(p.relative_to(root)) for p in (annual_path, issue_path, seasonal_path, summary_path, prediction_path)],
        "scientific_notes": [
            "This is retrospective evaluation against observation-only LMD IWB targets, not operational forecast skill.",
            "The test target support uses the centred IWB-window approximation recorded in the causal sample pipeline.",
            "XGBoost predictions are clipped at zero because CDOD is non-negative; clipping is a physical-bound constraint, not uncertainty calibration.",
            "Area-weighted metrics are reported separately for each Martian year; summary metrics give each test year equal weight.",
            "Training samples and issue-time/grid-cell pairs are correlated and are not independent sample counts.",
            "MY33 is dataset version 2.1 and has different retrieval weighting from the preceding version 2.0 years.",
            "No calibrated dust-event probability or operational storm warning is produced.",
            "No retraining, hyperparameter tuning or feature selection is allowed using these locked-test results.",
        ],
    }
    with final_manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    print("\nFINAL LOCKED-TEST SUMMARY")
    for row in summary_rows:
        years = [r for r in annual if int(r["horizon_sols"]) == int(row["horizon_sols"])]
        years_beaten = sum(float(r["mae_skill_vs_persistence"]) > 0 for r in years)
        print(
            f"  +{row['horizon_sols']} sols | equal-year XGB MAE={row['xgb_equal_year_area_weighted_mae']:.6f} "
            f"| persistence MAE={row['persistence_equal_year_area_weighted_mae']:.6f} "
            f"| equal-year skill={row['mae_skill_vs_persistence']:+.2%} "
            f"| years beaten={years_beaten}/3"
        )
    print("\nOUTPUTS")
    for path in (annual_path, issue_path, seasonal_path, summary_path, prediction_path, final_manifest_path):
        print(f"  {path}")
    print("\nLOCKED TEST EVALUATION COMPLETE. Do not tune or retrain using these results.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
