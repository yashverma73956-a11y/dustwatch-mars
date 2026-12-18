#!/usr/bin/env python3
"""Export frozen XGBoost predictions for the MY30 validation replay only.

This script reads only MY30 causal_daily data and its forecast masks. It does
not open MY31-MY33 NetCDF data, does not retrain models, and does not alter any
frozen model artifact. It uses the exact feature functions from
scripts/train_xgboost_forecasts.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
MODEL_REL = Path("models/xgboost_sensitivity_excluding_MY27")
REPORT_REL = Path("reports/models")
EXPECTED_MODEL_HASHES = {
    3: "037d8793d8f7c9ede490bf3192fb79c0805fa3141f5c1c55ad2b8c9856257249",
    5: "f36bf646db7ae191e0ab9903ad8d1bf4bc9aa97de027252ef9e542a906a835c9",
}
EXPECTED_FEATURE_NAMES = [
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


class ExportError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ExportError(f"Required JSON artifact is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ExportError(f"Could not parse JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ExportError(f"Expected a JSON object in {path}")
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ExportError(f"Required CSV artifact is missing: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ExportError(message)


def close_arrays(name: str, left: np.ndarray, right: np.ndarray, *, atol: float = 2e-6) -> None:
    a = np.asarray(left)
    b = np.asarray(right)
    require(a.shape == b.shape, f"{name} shape mismatch: replay {a.shape}, source {b.shape}")
    try:
        ok = np.allclose(a, b, rtol=0.0, atol=atol, equal_nan=True)
    except TypeError:
        ok = np.array_equal(a, b)
    require(bool(ok), f"{name} differs between the MY30 replay bundle and the MY30 causal source.")


def close_on_mask(name: str, left: np.ndarray, right: np.ndarray, mask: np.ndarray, *, atol: float = 2e-6) -> None:
    a = np.asarray(left)[mask]
    b = np.asarray(right)[mask]
    require(a.shape == b.shape, f"{name} valid-cell shape mismatch")
    require(bool(np.allclose(a, b, rtol=0.0, atol=atol, equal_nan=True)),
            f"{name} differs on valid MY30 cells between replay and causal source.")


def row_for_horizon(rows: list[dict[str, str]], horizon: int, key: str) -> dict[str, str]:
    matches = [r for r in rows if str(r.get(key, "")) == str(horizon) and r.get("martian_year") == "MY30"]
    require(len(matches) == 1, f"Expected exactly one MY30 +{horizon} validation row in {key} summary; found {len(matches)}.")
    return matches[0]


def test_rows_for_horizon(rows: list[dict[str, str]], horizon: int) -> dict[str, str]:
    matches = [r for r in rows if int(float(r.get("horizon_sols", -1))) == horizon
               and r.get("martian_year") == "MY31-MY33_EQUAL_YEAR_AGGREGATE"]
    require(len(matches) == 1, f"Expected one equal-year locked-test aggregate for +{horizon} sols.")
    return matches[0]


def model_metrics_record(row: dict[str, str]) -> dict[str, float | int]:
    keys = {
        "pooled_area_weighted_mae": "pooled_area_weighted_mae",
        "pooled_area_weighted_rmse": "pooled_area_weighted_rmse",
        "pooled_area_weighted_smape_percent": "pooled_area_weighted_smape_percent",
        "persistence_pooled_area_weighted_mae": "persistence_pooled_area_weighted_mae",
        "persistence_pooled_area_weighted_rmse": "persistence_pooled_area_weighted_rmse",
        "persistence_pooled_area_weighted_smape_percent": "persistence_pooled_area_weighted_smape_percent",
        "mae_skill_vs_persistence": "mae_skill_vs_persistence",
        "rmse_skill_vs_persistence": "rmse_skill_vs_persistence",
        "valid_issue_cell_pairs": "valid_issue_cell_pairs",
        "mean_issue_time_area_coverage_percent": "mean_issue_time_area_coverage_percent",
    }
    return {out: float(row[src]) for out, src in keys.items()}


def locked_test_record(row: dict[str, str]) -> dict[str, float | int]:
    return {
        "xgb_mae": float(row["xgb_equal_year_area_weighted_mae"]),
        "xgb_rmse": float(row["xgb_equal_year_area_weighted_rmse"]),
        "persistence_mae": float(row["persistence_equal_year_area_weighted_mae"]),
        "persistence_rmse": float(row["persistence_equal_year_area_weighted_rmse"]),
        "mae_skill_vs_persistence": float(row["mae_skill_vs_persistence"]),
        "rmse_skill_vs_persistence": float(row["rmse_skill_vs_persistence"]),
        "valid_issue_cell_pairs": int(float(row["valid_issue_cell_pairs_total"])),
    }


def validate_project_artifacts(root: Path) -> tuple[dict[str, Any], dict[int, Path], dict[int, dict[str, str]], dict[int, dict[str, str]], list[dict[str, str]]]:
    model_dir = root / MODEL_REL
    freeze_path = model_dir / "MODEL_FREEZE_MANIFEST.json"
    freeze = load_json(freeze_path)
    require(freeze.get("status") == "FROZEN_FOR_ONE_TIME_LOCKED_TEST", "Model freeze status is not the approved one-time locked-test freeze.")
    require(freeze.get("training_years") == ["MY25", "MY26", "MY28", "MY29"], "Frozen model training years differ from MY25, MY26, MY28 and MY29.")
    require(freeze.get("validation_year") == "MY30", "Frozen model validation year is not MY30.")
    require(freeze.get("locked_test_years") == ["MY31", "MY32", "MY33"], "Frozen locked test years differ from MY31-MY33.")
    require(freeze.get("forecast_horizons_sols") == [3, 5], "Frozen horizons must be +3 and +5 sols.")
    require(float(freeze.get("maximum_input_age_sols", -1)) == 3.0, "Frozen maximum input age must be 3 sols.")
    require(freeze.get("feature_names") == EXPECTED_FEATURE_NAMES, "Frozen 19-feature schema does not match the training pipeline.")

    try:
        import xgboost as xgb
    except ImportError as exc:
        raise ExportError("XGBoost is not installed in the active project environment. Install xgboost 3.4.1 in the project venv.") from exc
    require(xgb.__version__ == str(freeze.get("xgboost_version")),
            f"XGBoost version mismatch: frozen={freeze.get('xgboost_version')}, installed={xgb.__version__}.")

    model_paths: dict[int, Path] = {}
    for horizon in (3, 5):
        path = model_dir / f"xgboost_cdod_h{horizon}.json"
        require(path.is_file(), f"Frozen +{horizon} model is missing: {path}")
        actual = sha256_file(path)
        expected = EXPECTED_MODEL_HASHES[horizon]
        require(actual == expected, f"Frozen +{horizon} model SHA-256 mismatch. Refusing to use a modified model.")
        require(freeze.get("artifact_hashes", {}).get("model_sha256", {}).get(str(horizon)) == expected,
                f"Freeze manifest +{horizon} model hash does not match the approved digest.")
        model_paths[horizon] = path

    validation_rows = read_csv(root / REPORT_REL / "xgboost_sensitivity_excluding_MY27" / "xgboost_validation_summary.csv")
    validation: dict[int, dict[str, str]] = {}
    for h in (3, 5):
        row = row_for_horizon(validation_rows, h, "forecast_horizon_sols")
        require(row.get("training_years") == "MY25,MY26,MY28,MY29", f"MY30 +{h} validation row has unexpected training years.")
        require(row.get("validation_year") == "MY30", f"MY30 +{h} validation row has an unexpected validation year.")
        validation[h] = row

    test_dir = REPORT_REL / "locked_test_xgboost_excluding_MY27"
    test_manifest = load_json(root / test_dir / "locked_test_evaluation_manifest.json")
    require(test_manifest.get("evaluation_status") == "COMPLETED_ONE_TIME_LOCKED_TEST", "Locked-test evaluation manifest does not record completion.")
    require(test_manifest.get("test_years_opened") == ["MY31", "MY32", "MY33"], "Locked-test manifest does not list exactly MY31-MY33.")
    require(test_manifest.get("frozen_model_hashes") == {"3": EXPECTED_MODEL_HASHES[3], "5": EXPECTED_MODEL_HASHES[5]},
            "Locked-test evaluation does not reference the frozen model hashes in this bundle.")
    test_summary_rows = read_csv(root / test_dir / "locked_test_summary.csv")
    test_by_year = read_csv(root / test_dir / "locked_test_by_year.csv")
    require(len(test_by_year) == 6, "Locked-test by-year report must contain six rows (three years x two horizons).")
    for h in (3, 5):
        test_rows_for_horizon(test_summary_rows, h)
        require(sum(1 for r in test_by_year if int(float(r["horizon_sols"])) == h) == 3,
                f"Locked-test by-year report does not contain exactly three +{h} rows.")

    return freeze, model_paths, validation, {h: test_rows_for_horizon(test_summary_rows, h) for h in (3, 5)}, test_by_year


def compare_replay_with_causal(root: Path, replay: dict[str, np.ndarray], data: dict[str, Any], horizon: int) -> None:
    close_arrays("issue_time_sols", replay["issue_time_sols"], data["issue_time"])
    close_arrays("issue_solar_longitude_deg", replay["issue_solar_longitude_deg"], data["issue_ls"])
    close_arrays("latitude_deg", replay["latitude_deg"], data["latitude"])
    close_arrays("longitude_deg", replay["longitude_deg"], data["longitude"])
    close_arrays("input_valid_mask", replay["input_valid_mask"], data["input_valid"])
    input_valid = data["input_valid"] == 1
    close_on_mask("persistence input CDOD", replay["prediction_cdod610"], data["input_cdod"], input_valid)
    close_on_mask("input support age", replay["input_age_sols"], data["input_age_support"], input_valid)
    close_arrays(f"joint_mask_h{horizon}", replay[f"joint_mask_h{horizon}"], data["joint"])
    close_on_mask(f"target_h{horizon}_cdod610", replay[f"target_h{horizon}_cdod610"], data["target"], data["joint"] == 1)
    target_time = np.asarray(replay[f"target_time_h{horizon}_sols"], dtype=np.float64)
    finite_target_time = np.isfinite(target_time)
    require(bool(finite_target_time.any()), f"target_time_h{horizon}_sols has no finite target times.")
    expected_target_time = np.asarray(data["issue_time"], dtype=np.float64) + float(horizon)
    require(bool(np.allclose(target_time[finite_target_time], expected_target_time[finite_target_time], rtol=0.0, atol=1e-5)),
            f"target_time_h{horizon}_sols does not preserve the +{horizon}-sol lead on finite rows.")
    has_joint = np.any(data["joint"] == 1, axis=(1, 2))
    require(bool(np.isfinite(target_time[has_joint]).all()), f"Valid +{horizon} target rows have missing nominal target times.")
    close_arrays(f"target_ls_h{horizon}_deg", replay[f"target_ls_h{horizon}_deg"], data["target_ls"])


def predict_one_horizon(root: Path, horizon: int, model_path: Path, replay: dict[str, np.ndarray], validation_row: dict[str, str]) -> tuple[np.ndarray, dict[str, float | int]]:
    # Imports are from the exact, versioned training feature pipeline.
    scripts_dir = str(root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        from train_xgboost_forecasts import (
            FEATURE_NAMES,
            calculate_weighted_metrics,
            make_feature_rows,
            read_year_arrays,
            spherical_cell_weights,
        )
        from xgboost import XGBRegressor
    except Exception as exc:
        raise ExportError(f"Could not import the project training/inference pipeline: {exc}") from exc

    require(FEATURE_NAMES == EXPECTED_FEATURE_NAMES, "Training code feature names differ from the frozen feature schema.")
    data = read_year_arrays(root, "MY30", horizon)
    require(data.get("year") == "MY30", "The model exporter loaded an unexpected Martian year.")
    require(data.get("source_dataset_version") == "2-0", "MY30 source dataset version differs from the validated MY30 v2.0 run.")
    compare_replay_with_causal(root, replay, data, horizon)

    model = XGBRegressor()
    model.load_model(str(model_path))
    booster = model.get_booster()
    require(int(booster.num_features()) == len(EXPECTED_FEATURE_NAMES),
            f"+{horizon} frozen model expects {booster.num_features()} features, not 19.")

    prediction_cube = np.full(data["input_cdod"].shape, np.nan, dtype=np.float32)
    area = spherical_cell_weights(data["latitude"], data["longitude"]).reshape(data["latitude"].size, data["longitude"].size)
    pooled_y: list[np.ndarray] = []
    pooled_p: list[np.ndarray] = []
    pooled_w: list[np.ndarray] = []
    pair_count = 0
    clipped_count = 0

    for issue_index in range(data["issue_time"].size):
        selected = np.flatnonzero(data["joint"][issue_index].ravel() == 1)
        if selected.size == 0:
            continue
        features = make_feature_rows(data, issue_index, selected)
        raw = model.predict(features).astype(np.float32, copy=False)
        require(np.isfinite(raw).all(), f"MY30 +{horizon}, issue {issue_index}: model emitted non-finite predictions.")
        clipped_count += int(np.count_nonzero(raw < 0.0))
        prediction = np.maximum(raw, 0.0)
        target = data["target"][issue_index].ravel()[selected].astype(np.float32, copy=False)
        require(np.isfinite(target).all(), f"MY30 +{horizon}, issue {issue_index}: valid targets are non-finite.")
        prediction_cube[issue_index].ravel()[selected] = prediction
        pooled_y.append(target)
        pooled_p.append(prediction)
        pooled_w.append(area.ravel()[selected])
        pair_count += int(selected.size)

    require(bool(pooled_y), f"MY30 +{horizon}: no valid validation predictions were generated.")
    weights = np.concatenate(pooled_w)
    metrics = calculate_weighted_metrics(np.concatenate(pooled_y), np.concatenate(pooled_p), weights)
    require(pair_count == int(float(validation_row["valid_issue_cell_pairs"])),
            f"MY30 +{horizon}: valid prediction count differs from the frozen validation report.")
    for metric_name, report_name in (
        ("mae", "pooled_area_weighted_mae"),
        ("rmse", "pooled_area_weighted_rmse"),
        ("smape_percent", "pooled_area_weighted_smape_percent"),
    ):
        reported = float(validation_row[report_name])
        actual = float(metrics[metric_name])
        require(abs(actual - reported) <= 2e-6,
                f"MY30 +{horizon}: recomputed {metric_name} {actual:.9f} differs from the validated report {reported:.9f}.")

    return prediction_cube, {
        "valid_issue_cell_pairs": pair_count,
        "negative_raw_predictions_clipped_to_zero": clipped_count,
        "pooled_area_weighted_mae": float(metrics["mae"]),
        "pooled_area_weighted_rmse": float(metrics["rmse"]),
        "pooled_area_weighted_smape_percent": float(metrics["smape_percent"]),
        "pooled_area_weighted_bias": float(metrics["bias_pred_minus_obs"]),
    }


def self_test() -> None:
    require(len(EXPECTED_FEATURE_NAMES) == 19, "Expected 19 features.")
    require(len(set(EXPECTED_FEATURE_NAMES)) == 19, "Feature names must be unique.")
    require(all(len(EXPECTED_MODEL_HASHES[h]) == 64 for h in (3, 5)), "Model digests must be SHA-256 strings.")
    sample = np.array([0.1, -0.2, 0.0], dtype=np.float32)
    clipped = np.maximum(sample, 0.0)
    require(np.array_equal(clipped, np.array([0.1, 0.0, 0.0], dtype=np.float32)), "Non-negative CDOD constraint self-test failed.")
    print("MY30 XGBoost exporter self-tests passed (no project datasets or MY31-MY33 files opened).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--force", action="store_true", help="Replace existing MY30 prediction export after all checks pass.")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0

    root = args.project_root.resolve()
    app_data = root / "app" / "data"
    replay_npz = app_data / "validation_replay.npz"
    replay_json = app_data / "validation_replay.json"
    out_npz = app_data / "xgboost_my30_predictions.npz"
    out_json = app_data / "xgboost_my30_predictions.json"

    require(replay_npz.is_file() and replay_json.is_file(), "MY30 validation replay NPZ/JSON files are missing from app/data.")
    require(args.force or (not out_npz.exists() and not out_json.exists()),
            "An MY30 XGBoost export already exists. Use --force only when intentionally rebuilding from the same frozen models and MY30 source.")
    replay_meta = load_json(replay_json)
    require(replay_meta.get("application_mode") == "historical_validation_replay" and replay_meta.get("martian_year") == "MY30",
            "App replay metadata is not the approved MY30 historical validation replay.")
    require(replay_meta.get("source_dataset_version") == "2-0", "App replay metadata does not identify MY30 dataset version 2.0.")
    require(replay_meta.get("locked_test_years") == ["MY31", "MY32", "MY33"], "MY30 replay metadata has unexpected locked test-year labels.")
    require(sha256_file(replay_npz) == replay_meta.get("bundle_sha256"), "MY30 replay NPZ SHA-256 does not match its metadata.")

    freeze, model_paths, validation_rows, test_rows, test_by_year_rows = validate_project_artifacts(root)
    replay_required = {
        "issue_time_sols", "issue_solar_longitude_deg", "latitude_deg", "longitude_deg",
        "prediction_cdod610", "input_age_sols", "input_valid_mask",
        "target_h3_cdod610", "target_h5_cdod610", "joint_mask_h3", "joint_mask_h5",
        "target_time_h3_sols", "target_time_h5_sols", "target_ls_h3_deg", "target_ls_h5_deg",
    }
    with np.load(replay_npz, allow_pickle=False) as archive:
        missing = replay_required.difference(archive.files)
        require(not missing, f"MY30 replay NPZ is missing arrays: {sorted(missing)}")
        replay = {key: np.asarray(archive[key]) for key in replay_required}

    outputs: dict[str, np.ndarray] = {}
    actual_validation: dict[str, dict[str, float | int]] = {}
    for horizon in (3, 5):
        print(f"Generating MY30 validation-only XGBoost predictions for +{horizon} sols...")
        prediction, metrics = predict_one_horizon(root, horizon, model_paths[horizon], replay, validation_rows[horizon])
        outputs[f"xgboost_prediction_h{horizon}_cdod610"] = prediction
        actual_validation[str(horizon)] = metrics
        print(f"  pairs={metrics['valid_issue_cell_pairs']:,} | MAE={metrics['pooled_area_weighted_mae']:.9f} | RMSE={metrics['pooled_area_weighted_rmse']:.9f}")

    test_by_year: list[dict[str, float | int | str]] = []
    for row in test_by_year_rows:
        test_by_year.append({
            "martian_year": row["martian_year"],
            "horizon_sols": int(float(row["horizon_sols"])),
            "xgb_mae": float(row["xgb_area_weighted_mae"]),
            "persistence_mae": float(row["persistence_area_weighted_mae"]),
            "mae_skill_vs_persistence": float(row["mae_skill_vs_persistence"]),
            "mean_issue_time_area_coverage_percent": float(row["mean_issue_time_area_coverage_percent"]),
            "source_dataset_version": row["source_dataset_version"],
        })

    test_summary = {str(h): locked_test_record(test_rows[h]) for h in (3, 5)}
    validation_summary = {str(h): model_metrics_record(validation_rows[h]) for h in (3, 5)}
    freeze_path = root / MODEL_REL / "MODEL_FREEZE_MANIFEST.json"
    test_manifest_path = root / REPORT_REL / "locked_test_xgboost_excluding_MY27" / "locked_test_evaluation_manifest.json"
    metadata = {
        "schema_version": 1,
        "export_status": "EXPORTED_MY30_VALIDATION_PREDICTIONS",
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "martian_year": "MY30",
        "split": "validation",
        "grid_shape": [int(replay["latitude_deg"].size), int(replay["longitude_deg"].size)],
        "forecast_horizons_sols": [3, 5],
        "maximum_input_age_sols": 3.0,
        "feature_count": len(EXPECTED_FEATURE_NAMES),
        "feature_names": EXPECTED_FEATURE_NAMES,
        "candidate": freeze["candidate"],
        "training_years": freeze["training_years"],
        "validation_year": "MY30",
        "xgboost_version": freeze["xgboost_version"],
        "model_hashes": {str(h): sha256_file(model_paths[h]) for h in (3, 5)},
        "model_freeze_manifest_sha256": sha256_file(freeze_path),
        "validation_replay_npz_sha256": sha256_file(replay_npz),
        "validation_replay_metadata_sha256": sha256_file(replay_json),
        "validation_metrics": validation_summary,
        "recomputed_prediction_metrics": actual_validation,
        "locked_test_evaluation": {
            "status": "COMPLETED_ONE_TIME_LOCKED_TEST",
            "test_years": ["MY31", "MY32", "MY33"],
            "test_prediction_arrays_embedded": False,
            "equal_year_aggregate_metrics": test_summary,
            "by_year_metrics": test_by_year,
            "evaluation_manifest_sha256": sha256_file(test_manifest_path),
            "protocol": "Frozen candidate; no retraining, feature changes or hyperparameter selection after locked test access.",
        },
        "scientific_notes": [
            "The map arrays exported here are MY30 validation predictions only; no MY31-MY33 prediction arrays are embedded.",
            "MY31-MY33 results are included only as summary metrics from the completed one-time locked-test report.",
            "This is retrospective validation against LMD IWB retrieval estimates, not an operational Mars forecast.",
            "The future-only target mask relies on the centred IWB temporal-support approximation and does not prove actual spacecraft downlink availability.",
            "MY33 uses dataset version 2.1 with different retrieval weighting from the version 2.0 years; the observed degradation is reported without post-test tuning.",
            "XGBoost outputs are clipped at zero because CDOD is non-negative; predictive uncertainty is not calibrated.",
            "Instrument provenance is recorded at Martian-year level, not per grid cell.",
        ],
    }

    app_data.mkdir(parents=True, exist_ok=True)
    temp_npz = out_npz.with_suffix(".npz.tmp")
    temp_json = out_json.with_suffix(".json.tmp")
    with temp_npz.open("wb") as handle:
        np.savez_compressed(handle, **outputs)
    metadata["prediction_archive_sha256"] = sha256_file(temp_npz)
    temp_json.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    # Atomic promotion only after both outputs have been completely written.
    os.replace(temp_npz, out_npz)
    os.replace(temp_json, out_json)

    with np.load(out_npz, allow_pickle=False) as check:
        for h in (3, 5):
            key = f"xgboost_prediction_h{h}_cdod610"
            require(key in check.files and check[key].shape == outputs[key].shape, f"Post-write validation failed for {key}.")
            mask = replay[f"joint_mask_h{h}"] == 1
            require(np.isfinite(check[key][mask]).all(), f"Post-write validation found non-finite predictions for +{h} sols.")
            require(np.isnan(check[key][~mask]).all(), f"Post-write validation found predictions outside the valid +{h} mask.")
            require(np.all(check[key][mask] >= 0.0), f"Post-write validation found negative CDOD for +{h} sols.")

    print("\nMY30 XGBoost replay export complete.")
    print(f"Prediction archive : {out_npz}")
    print(f"Metadata           : {out_json}")
    print("MY31-MY33 NetCDF datasets were not opened. Locked-test arrays were not exported.")
    print("Frozen model files were read-only; no retraining or model modification was performed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ExportError as exc:
        print(f"EXPORT BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2)
