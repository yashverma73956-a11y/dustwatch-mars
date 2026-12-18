from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DATA_DIR = Path(os.environ.get("DUSTWATCH_DATA_DIR", str(APP_DIR / "data"))).resolve()
BUNDLE_PATH = DATA_DIR / "validation_replay.npz"
METADATA_PATH = DATA_DIR / "validation_replay.json"
MODEL_PREDICTIONS_PATH = DATA_DIR / "xgboost_my30_predictions.npz"
MODEL_METADATA_PATH = DATA_DIR / "xgboost_my30_predictions.json"

EXPECTED_MODEL_HASHES = {
    "3": "037d8793d8f7c9ede490bf3192fb79c0805fa3141f5c1c55ad2b8c9856257249",
    "5": "f36bf646db7ae191e0ab9903ad8d1bf4bc9aa97de027252ef9e542a906a835c9",
}
EXPECTED_FEATURE_NAMES = [
    "input_cdod610", "input_uncertainty", "input_reliability", "log1p_observation_count",
    "input_cdodtw_sols", "input_age_since_support_sols", "input_age_since_nominal_sols",
    "lag1_input_cdod610", "lag1_delta_cdod610_per_sol", "lag1_input_age_since_support_sols",
    "lag1_available", "latitude_deg", "sin_latitude", "sin_longitude", "cos_longitude",
    "sin_issue_ls", "cos_issue_ls", "sin_target_ls", "cos_target_ls",
]
EXPECTED_FEATURE_COUNT = len(EXPECTED_FEATURE_NAMES)

REQUIRED_KEYS = {
    "issue_time_sols", "issue_soy", "issue_solar_longitude_deg",
    "latitude_deg", "longitude_deg", "prediction_cdod610", "input_age_sols",
    "input_valid_mask", "target_h3_cdod610", "target_h5_cdod610",
    "joint_mask_h3", "joint_mask_h5", "target_time_h3_sols", "target_time_h5_sols",
    "target_ls_h3_deg", "target_ls_h5_deg", "coverage_percent_h3", "coverage_percent_h5",
}
MODEL_REQUIRED_KEYS = {
    "xgboost_prediction_h3_cdod610", "xgboost_prediction_h5_cdod610",
}

app = FastAPI(
    title="DUSTWATCH MARS API",
    description="Read-only MY30 validation replay with frozen XGBoost and persistence comparison.",
    version="1.2.0",
    docs_url="/api/docs",
    redoc_url=None,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ReplayUnavailable(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def load_replay() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    required_files = (BUNDLE_PATH, METADATA_PATH, MODEL_PREDICTIONS_PATH, MODEL_METADATA_PATH)
    missing_files = [str(path) for path in required_files if not path.is_file()]
    if missing_files:
        raise ReplayUnavailable(
            "Required MY30 replay artifacts are missing: " + ", ".join(missing_files)
            + ". Run scripts/export_my30_xgboost_replay.py from the project root, then restart the app."
        )

    try:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        model_metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        with np.load(BUNDLE_PATH, allow_pickle=False) as archive:
            missing = REQUIRED_KEYS.difference(archive.files)
            if missing:
                raise ValueError(f"Replay bundle is missing arrays: {sorted(missing)}")
            arrays = {key: np.asarray(archive[key]) for key in REQUIRED_KEYS}
        with np.load(MODEL_PREDICTIONS_PATH, allow_pickle=False) as archive:
            missing = MODEL_REQUIRED_KEYS.difference(archive.files)
            if missing:
                raise ValueError(f"XGBoost prediction archive is missing arrays: {sorted(missing)}")
            model_arrays = {key: np.asarray(archive[key]) for key in MODEL_REQUIRED_KEYS}
    except Exception as exc:
        raise ReplayUnavailable(f"Replay artifacts could not be loaded: {exc}") from exc

    if metadata.get("application_mode") != "historical_validation_replay" or metadata.get("martian_year") != "MY30":
        raise ReplayUnavailable("Replay metadata does not identify the approved MY30 validation replay.")
    if metadata.get("split") != "validation" or set(metadata.get("horizons_sols", [])) != {3, 5}:
        raise ReplayUnavailable("Replay metadata must identify the MY30 validation split with +3 and +5 sol horizons.")
    if metadata.get("locked_test_years") != ["MY31", "MY32", "MY33"]:
        raise ReplayUnavailable("Replay metadata has an unexpected independent test-year definition.")

    if model_metadata.get("export_status") != "EXPORTED_MY30_VALIDATION_PREDICTIONS":
        raise ReplayUnavailable("XGBoost prediction metadata does not confirm a completed MY30-only export.")
    if model_metadata.get("martian_year") != "MY30" or model_metadata.get("split") != "validation":
        raise ReplayUnavailable("XGBoost prediction artifact is not for the MY30 validation split.")
    if model_metadata.get("locked_test_evaluation", {}).get("test_prediction_arrays_embedded") is not False:
        raise ReplayUnavailable("The MY31-MY33 report must be summary-only; test prediction arrays must not be embedded.")
    if model_metadata.get("feature_count") != EXPECTED_FEATURE_COUNT or model_metadata.get("feature_names") != EXPECTED_FEATURE_NAMES:
        raise ReplayUnavailable("XGBoost feature schema differs from the frozen 19-feature model schema.")
    if model_metadata.get("training_years") != ["MY25", "MY26", "MY28", "MY29"]:
        raise ReplayUnavailable("XGBoost training-year provenance differs from the frozen candidate.")
    if model_metadata.get("forecast_horizons_sols") != [3, 5] or float(model_metadata.get("maximum_input_age_sols", -1)) != 3.0:
        raise ReplayUnavailable("XGBoost horizon or input-age configuration differs from the frozen candidate.")
    if model_metadata.get("grid_shape") != [int(arrays["latitude_deg"].size), int(arrays["longitude_deg"].size)]:
        raise ReplayUnavailable("XGBoost prediction grid differs from the MY30 validation replay grid.")
    if model_metadata.get("model_hashes") != EXPECTED_MODEL_HASHES:
        raise ReplayUnavailable("XGBoost prediction metadata does not reference the approved frozen model hashes.")
    if model_metadata.get("validation_replay_npz_sha256") != metadata.get("bundle_sha256"):
        raise ReplayUnavailable("XGBoost prediction artifact was not generated from this MY30 replay bundle.")
    if model_metadata.get("validation_replay_metadata_sha256") != sha256_file(METADATA_PATH):
        raise ReplayUnavailable("XGBoost prediction metadata references a different MY30 replay descriptor.")
    if model_metadata.get("prediction_archive_sha256") != sha256_file(MODEL_PREDICTIONS_PATH):
        raise ReplayUnavailable("XGBoost prediction archive hash does not match its export metadata.")
    if model_metadata.get("locked_test_evaluation", {}).get("status") != "COMPLETED_ONE_TIME_LOCKED_TEST":
        raise ReplayUnavailable("Completed MY31-MY33 locked-test summary is missing from the model metadata.")

    issue = arrays["issue_time_sols"]
    lat = arrays["latitude_deg"]
    lon = arrays["longitude_deg"]
    if issue.ndim != 1 or not issue.size or not np.isfinite(issue).all() or np.any(np.diff(issue) <= 0):
        raise ReplayUnavailable("Issue-time coordinate is invalid.")
    if lat.ndim != 1 or lon.ndim != 1 or not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ReplayUnavailable("Spatial coordinates are invalid.")
    if np.any(lat < -90) or np.any(lat > 90):
        raise ReplayUnavailable("Latitude is outside [-90, 90].")
    shape = (issue.size, lat.size, lon.size)
    for key in (
        "issue_soy", "issue_solar_longitude_deg", "coverage_percent_h3", "coverage_percent_h5",
        "target_time_h3_sols", "target_time_h5_sols", "target_ls_h3_deg", "target_ls_h5_deg",
    ):
        if arrays[key].shape != issue.shape:
            raise ReplayUnavailable(f"Array {key} has an invalid shape.")
    for key in (
        "prediction_cdod610", "input_age_sols", "input_valid_mask", "target_h3_cdod610",
        "target_h5_cdod610", "joint_mask_h3", "joint_mask_h5",
    ):
        if arrays[key].shape != shape:
            raise ReplayUnavailable(f"Array {key} has shape {arrays[key].shape}; expected {shape}.")
    for key in ("input_valid_mask", "joint_mask_h3", "joint_mask_h5"):
        if not np.isin(arrays[key], [0, 1]).all():
            raise ReplayUnavailable(f"Array {key} is not binary.")

    for horizon in (3, 5):
        mask = arrays[f"joint_mask_h{horizon}"] == 1
        xgb_key = f"xgboost_prediction_h{horizon}_cdod610"
        pred = model_arrays[xgb_key]
        if pred.shape != shape:
            raise ReplayUnavailable(f"Array {xgb_key} has shape {pred.shape}; expected {shape}.")
        if not np.isfinite(pred[mask]).all():
            raise ReplayUnavailable(f"Valid MY30 +{horizon} XGBoost predictions contain non-finite values.")
        if not np.isnan(pred[~mask]).all():
            raise ReplayUnavailable(f"MY30 +{horizon} XGBoost predictions exist outside the joint valid-pair mask.")
        if np.any(pred[mask] < -1e-7):
            raise ReplayUnavailable(f"MY30 +{horizon} XGBoost predictions contain negative CDOD values.")
        if not np.isfinite(arrays["prediction_cdod610"][mask]).all() or not np.isfinite(arrays[f"target_h{horizon}_cdod610"][mask]).all():
            raise ReplayUnavailable(f"Valid MY30 +{horizon} pairs contain non-finite persistence or target values.")

    arrays.update(model_arrays)
    metadata["model_evaluation"] = model_metadata
    return arrays, metadata


def finite_grid(values: np.ndarray, mask: np.ndarray) -> list[list[float | None]]:
    selected = np.asarray(values, dtype=np.float64).copy()
    selected[~mask] = np.nan
    return [[float(v) if math.isfinite(float(v)) else None for v in row] for row in selected]


def readiness() -> tuple[bool, str]:
    try:
        load_replay()
        return True, "MY30 validation replay and frozen XGBoost predictions loaded"
    except ReplayUnavailable as exc:
        return False, str(exc)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    ready, detail = readiness()
    return {
        "status": "ok" if ready else "waiting_for_model_replay_export",
        "data_ready": ready,
        "service": "dustwatch-mars",
        "mode": "historical_validation_replay_with_frozen_xgboost",
        "detail": detail,
    }


@app.get("/api/summary")
def summary() -> dict[str, Any]:
    try:
        _, metadata = load_replay()
    except ReplayUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return metadata


@app.get("/api/times")
def times(horizon_sols: int = Query(default=3)) -> dict[str, Any]:
    if horizon_sols not in (3, 5):
        raise HTTPException(status_code=422, detail="horizon_sols must be 3 or 5")
    try:
        arrays, _ = load_replay()
    except ReplayUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    horizon = int(horizon_sols)
    mask = arrays[f"joint_mask_h{horizon}"]
    valid_cells = np.count_nonzero(mask, axis=(1, 2))
    return {
        "martian_year": "MY30",
        "horizon_sols": horizon,
        "items": [
            {
                "issue_index": int(i),
                "issue_time_sols": float(arrays["issue_time_sols"][i]),
                "issue_soy": float(arrays["issue_soy"][i]) if np.isfinite(arrays["issue_soy"][i]) else None,
                "issue_ls_deg": float(arrays["issue_solar_longitude_deg"][i]) if np.isfinite(arrays["issue_solar_longitude_deg"][i]) else None,
                "target_time_sols": float(arrays[f"target_time_h{horizon}_sols"][i]) if np.isfinite(arrays[f"target_time_h{horizon}_sols"][i]) else None,
                "target_ls_deg": float(arrays[f"target_ls_h{horizon}_deg"][i]) if np.isfinite(arrays[f"target_ls_h{horizon}_deg"][i]) else None,
                "coverage_percent": float(arrays[f"coverage_percent_h{horizon}"][i]),
                "valid_cells": int(valid_cells[i]),
            }
            for i in range(arrays["issue_time_sols"].size)
        ],
    }


@app.get("/api/map")
def map_data(
    issue_index: int = Query(0, ge=0),
    horizon_sols: int = Query(3),
) -> dict[str, Any]:
    if horizon_sols not in (3, 5):
        raise HTTPException(status_code=422, detail="horizon_sols must be 3 or 5")
    try:
        arrays, metadata = load_replay()
    except ReplayUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if issue_index >= arrays["issue_time_sols"].size:
        raise HTTPException(status_code=404, detail="issue_index is outside MY30 validation range")

    horizon = int(horizon_sols)
    mask = arrays[f"joint_mask_h{horizon}"][issue_index] == 1
    count = int(np.count_nonzero(mask))
    if count == 0:
        raise HTTPException(status_code=404, detail="No valid grid cells for this issue time and horizon")

    persistence = arrays["prediction_cdod610"][issue_index]
    xgboost = arrays[f"xgboost_prediction_h{horizon}_cdod610"][issue_index]
    observed = arrays[f"target_h{horizon}_cdod610"][issue_index]
    xgb_error = np.abs(xgboost.astype(np.float64) - observed.astype(np.float64))
    persistence_error = np.abs(persistence.astype(np.float64) - observed.astype(np.float64))
    selected_age = arrays["input_age_sols"][issue_index][mask]

    return {
        "martian_year": "MY30",
        "horizon_sols": horizon,
        "issue_index": int(issue_index),
        "issue_time_sols": float(arrays["issue_time_sols"][issue_index]),
        "issue_soy": float(arrays["issue_soy"][issue_index]) if np.isfinite(arrays["issue_soy"][issue_index]) else None,
        "issue_ls_deg": float(arrays["issue_solar_longitude_deg"][issue_index]) if np.isfinite(arrays["issue_solar_longitude_deg"][issue_index]) else None,
        "target_time_sols": float(arrays[f"target_time_h{horizon}_sols"][issue_index]) if np.isfinite(arrays[f"target_time_h{horizon}_sols"][issue_index]) else None,
        "target_ls_deg": float(arrays[f"target_ls_h{horizon}_deg"][issue_index]) if np.isfinite(arrays[f"target_ls_h{horizon}_deg"][issue_index]) else None,
        "coverage_percent": float(arrays[f"coverage_percent_h{horizon}"][issue_index]),
        "valid_cells": count,
        "mean_input_age_sols": float(np.mean(selected_age)),
        "latitude_deg": arrays["latitude_deg"].astype(float).tolist(),
        "longitude_deg": arrays["longitude_deg"].astype(float).tolist(),
        "xgboost_prediction_cdod610": finite_grid(xgboost, mask),
        "persistence_prediction_cdod610": finite_grid(persistence, mask),
        "observed_cdod610": finite_grid(observed, mask),
        "xgboost_absolute_error_cdod610": finite_grid(xgb_error, mask),
        "persistence_absolute_error_cdod610": finite_grid(persistence_error, mask),
        "valid_mask": mask.astype(int).tolist(),
        "baseline": metadata["baseline"],
        "model_candidate": metadata["model_evaluation"]["candidate"],
        "dataset_version": metadata["source_dataset_version"],
    }
