#!/usr/bin/env python3
"""Export a compact, read-only MY30 persistence-validation replay for the web app.

This exporter opens MY30 validation files only. It verifies the approved experiment
manifest, the persistence validation report, native-grid alignment, freshness masks,
future-only target masks, and forecast support timing. It never opens MY31-MY33.

Outputs:
  app/data/validation_replay.npz
  app/data/validation_replay.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

SCRIPT_VERSION = "1.0.0"
YEAR = "MY30"
HORIZONS = (3, 5)
MAX_INPUT_AGE = 3


def read_var(ds: Dataset, name: str, dtype: Any = np.float64) -> np.ndarray:
    if name not in ds.variables:
        raise ValueError(f"Required NetCDF variable '{name}' is missing.")
    values = ds.variables[name][:]
    if np.ma.isMaskedArray(values):
        fill = 0 if np.issubdtype(np.dtype(dtype), np.integer) else np.nan
        values = np.ma.filled(values, fill)
    return np.asarray(values, dtype=dtype)


def attr(ds: Dataset, name: str, default: str = "") -> str:
    value = getattr(ds, name, default)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def area_weights(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if lat.ndim != 1 or lon.ndim != 1 or len(lat) < 2 or len(lon) < 2:
        raise ValueError("Latitude/longitude must be 1-D arrays with at least two cells.")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Non-finite spatial coordinate found.")
    order = np.argsort(lat)
    slat = lat[order]
    dlat = np.diff(slat)
    if np.any(dlat <= 0) or not np.allclose(dlat, np.median(dlat), rtol=0, atol=1e-6):
        raise ValueError("Latitude centres are not unique and regularly spaced.")
    edges = np.empty(len(slat) + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (slat[:-1] + slat[1:])
    edges[0] = max(-90.0, slat[0] - 0.5 * dlat[0])
    edges[-1] = min(90.0, slat[-1] + 0.5 * dlat[-1])
    if not np.isclose(edges[0], -90.0, atol=1e-4) or not np.isclose(edges[-1], 90.0, atol=1e-4):
        raise ValueError("Latitude coordinate does not define a pole-to-pole grid.")
    band = np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1]))
    row = np.empty_like(band)
    row[order] = band
    lon_mod = np.mod(lon, 360.0)
    lon_sorted = np.sort(lon_mod)
    dlon = np.diff(np.concatenate([lon_sorted, [lon_sorted[0] + 360.0]]))
    if np.any(dlon <= 0) or not np.allclose(dlon, np.median(dlon), rtol=0, atol=1e-5):
        raise ValueError("Longitude grid is not globally regular.")
    if not np.isclose(dlon.sum(), 360.0, atol=1e-5):
        raise ValueError("Longitude grid does not span 360 degrees.")
    w = np.repeat((row / row.sum())[:, None] / len(lon), len(lon), axis=1)
    if not np.isclose(w.sum(), 1.0, atol=1e-12):
        raise AssertionError("Area weights failed normalization.")
    return w


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_metrics(path: Path) -> dict[str, dict[str, float | int | str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Persistence summary not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get("martian_year") == YEAR]
    if len(rows) != 2:
        raise ValueError(f"Expected exactly two persistence summary rows for {YEAR}; found {len(rows)}.")
    result = {}
    for row in rows:
        h = str(int(row["forecast_horizon_sols"]))
        if int(h) not in HORIZONS:
            raise ValueError(f"Unexpected persistence horizon: {h}")
        if row.get("baseline") != "persistence_latest_causal_input":
            raise ValueError("Persistence summary does not identify the expected baseline.")
        numeric_fields = [
            "max_input_age_sols", "issue_times_total", "issue_times_with_samples",
            "zero_sample_issue_times", "valid_issue_cell_pairs", "mean_issue_time_area_coverage_percent",
            "pooled_area_weighted_mae", "pooled_area_weighted_rmse",
            "pooled_area_weighted_smape_percent", "pooled_area_weighted_bias",
            "mean_issue_time_area_weighted_mae", "mean_issue_time_area_weighted_rmse",
            "mean_issue_time_area_weighted_smape_percent",
        ]
        converted: dict[str, float | int | str] = {"baseline": row["baseline"]}
        for key in numeric_fields:
            val = float(row[key])
            if not np.isfinite(val):
                raise ValueError(f"Non-finite metric '{key}' for horizon {h}.")
            converted[key] = int(val) if key in {"issue_times_total", "issue_times_with_samples", "zero_sample_issue_times", "valid_issue_cell_pairs"} else val
        result[h] = converted
    if set(result) != {"3", "5"}:
        raise ValueError("Persistence summary must contain +3 and +5 sol rows.")
    return result


def export(root: Path, output_dir: Path) -> tuple[Path, Path]:
    manifest_path = root / "reports" / "experiment_design" / "experiment_split_manifest.json"
    baseline_dir = root / "reports" / "baselines" / "persistence_validation"
    baseline_manifest_path = baseline_dir / "persistence_validation_manifest.json"
    summary_path = baseline_dir / "persistence_validation_summary.csv"
    manifest = load_json(manifest_path)
    split = manifest.get("primary_split", {})
    if split.get("train_years") != ["MY25", "MY26", "MY27", "MY28", "MY29"]:
        raise ValueError("Approved training-year split does not match MY25-MY29.")
    if split.get("validation_years") != [YEAR]:
        raise ValueError("Validation partition must be exactly MY30.")
    if split.get("locked_test_years") != ["MY31", "MY32", "MY33"]:
        raise ValueError("Locked test partition differs from MY31-MY33.")
    if int(manifest.get("maximum_input_age_sols", -1)) != MAX_INPUT_AGE:
        raise ValueError("Experiment manifest does not use a three-sol input-age cap.")
    if set(manifest.get("forecast_horizons_sols", [])) != set(HORIZONS):
        raise ValueError("Experiment manifest must define +3 and +5 sol horizons.")

    baseline_manifest = load_json(baseline_manifest_path)
    if baseline_manifest.get("validation_years") != [YEAR]:
        raise ValueError("Persistence report is not exclusively MY30 validation.")
    if baseline_manifest.get("locked_test_years_opened") is not False:
        raise ValueError("Persistence report does not confirm test years were kept locked.")
    metrics = read_metrics(summary_path)

    causal_path = root / "data" / "processed" / "causal_daily" / f"{YEAR}_causal_daily.nc"
    mask_path = root / "data" / "processed" / "forecast_sample_masks" / f"{YEAR}_forecast_sample_masks.nc"
    if not causal_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError("MY30 causal dataset or sample-mask dataset is missing.")

    with Dataset(causal_path, "r") as causal, Dataset(mask_path, "r") as masks:
        issue_time = read_var(causal, "issue_time")
        issue_soy = read_var(causal, "issue_soy")
        issue_ls = read_var(causal, "issue_solar_longitude")
        lat = read_var(causal, "latitude")
        lon = read_var(causal, "longitude")
        mask_issue = read_var(masks, "issue_time")
        mask_lat = read_var(masks, "latitude")
        mask_lon = read_var(masks, "longitude")
        if not np.allclose(issue_time, mask_issue, rtol=0, atol=1e-8):
            raise ValueError("Causal and mask issue-time coordinates differ.")
        if not np.allclose(lat, mask_lat, rtol=0, atol=1e-8) or not np.allclose(lon, mask_lon, rtol=0, atol=1e-8):
            raise ValueError("Causal and mask spatial coordinates differ.")
        if not np.isfinite(issue_time).all() or np.any(np.diff(issue_time) <= 0):
            raise ValueError("MY30 issue times are not finite and strictly increasing.")
        shape = (len(issue_time), len(lat), len(lon))
        prediction = read_var(causal, "input_cdod610_asof", np.float32)
        input_valid = read_var(causal, "input_valid_mask", np.uint8)
        input_age = read_var(causal, "input_age_since_latest_support_sols", np.float32)
        if prediction.shape != shape or input_valid.shape != shape or input_age.shape != shape:
            raise ValueError("Causal input arrays have inconsistent dimensions.")
        if not np.isin(input_valid, [0, 1]).all():
            raise ValueError("Input validity mask is not binary.")

        fresh = read_var(masks, f"input_fresh_mask_max_age_{MAX_INPUT_AGE}d", np.uint8)
        expected_fresh = (
            (input_valid == 1) & np.isfinite(prediction) & np.isfinite(input_age)
            & (input_age >= -1e-6) & (input_age <= MAX_INPUT_AGE + 1e-6)
        ).astype(np.uint8)
        if not np.array_equal(fresh, expected_fresh):
            raise ValueError("Input freshness mask fails independent recomputation.")

        arrays: dict[str, np.ndarray] = {
            "issue_time_sols": issue_time.astype(np.float64),
            "issue_soy": issue_soy.astype(np.float64),
            "issue_solar_longitude_deg": issue_ls.astype(np.float64),
            "latitude_deg": lat.astype(np.float64),
            "longitude_deg": lon.astype(np.float64),
            "prediction_cdod610": prediction.astype(np.float32),
            "input_age_sols": input_age.astype(np.float32),
            "input_valid_mask": input_valid.astype(np.uint8),
        }
        aw = area_weights(lat, lon)
        for h in HORIZONS:
            target = read_var(causal, f"target_cdod610_h{h}", np.float32)
            target_valid = read_var(causal, f"target_valid_mask_h{h}", np.uint8)
            target_tw = read_var(causal, f"target_cdodtw_sols_h{h}", np.float32)
            target_nominal = read_var(causal, f"target_nominal_time_h{h}")
            target_ls = read_var(causal, f"target_solar_longitude_h{h}")
            future = read_var(masks, f"target_future_only_mask_h{h}", np.uint8)
            joint = read_var(masks, f"usable_pair_mask_h{h}_input_age_{MAX_INPUT_AGE}d", np.uint8)
            support_lead = read_var(masks, f"target_support_start_lead_sols_h{h}", np.float32)
            if any(a.shape != shape for a in (target, target_valid, target_tw, future, joint, support_lead)):
                raise ValueError(f"MY30 h{h}: target/mask dimensions do not match the native grid.")
            if target_nominal.shape != issue_time.shape or target_ls.shape != issue_time.shape:
                raise ValueError(f"MY30 h{h}: target coordinate arrays have an invalid shape.")
            if not np.isin(target_valid, [0, 1]).all() or not np.isin(future, [0, 1]).all() or not np.isin(joint, [0, 1]).all():
                raise ValueError(f"MY30 h{h}: masks are not binary.")
            valid_time = np.any(target_valid == 1, axis=(1, 2))
            lead = target_nominal - issue_time
            if np.any(valid_time & ~np.isfinite(target_nominal)):
                raise ValueError(f"MY30 h{h}: target cells exist without a target nominal time.")
            finite_lead = np.isfinite(lead)
            if not finite_lead.any() or not np.allclose(lead[finite_lead], float(h), rtol=0, atol=1e-5):
                raise ValueError(f"MY30 h{h}: nominal target lead is not exactly {h} sols.")
            expected_future = (
                (target_valid == 1) & np.isfinite(target) & np.isfinite(target_tw)
                & np.isfinite(support_lead) & (support_lead >= -1e-5)
            ).astype(np.uint8)
            if not np.array_equal(future, expected_future):
                raise ValueError(f"MY30 h{h}: future-only target mask fails independent recomputation.")
            if not np.array_equal(joint, (fresh & future).astype(np.uint8)):
                raise ValueError(f"MY30 h{h}: joint mask is not the intersection of fresh input and future-only target.")
            selected = joint == 1
            if not selected.any() or not np.isfinite(prediction[selected]).all() or not np.isfinite(target[selected]).all():
                raise ValueError(f"MY30 h{h}: selected validation data are empty or non-finite.")
            if np.any(prediction[selected] < -1e-6) or np.any(target[selected] < -1e-6):
                raise ValueError(f"MY30 h{h}: negative CDOD in selected validation samples.")
            inv_rows = [r for r in manifest.get("sample_inventory", []) if r.get("martian_year") == YEAR and int(r.get("horizon_sols", -1)) == h]
            if len(inv_rows) != 1 or int(inv_rows[0]["valid_issue_cell_pairs"]) != int(np.count_nonzero(selected)):
                raise ValueError(f"MY30 h{h}: sample count differs from the experiment manifest.")
            if int(metrics[str(h)]["valid_issue_cell_pairs"]) != int(np.count_nonzero(selected)):
                raise ValueError(f"MY30 h{h}: sample count differs from the persistence report.")
            arrays[f"target_h{h}_cdod610"] = target.astype(np.float32)
            arrays[f"joint_mask_h{h}"] = joint.astype(np.uint8)
            arrays[f"target_time_h{h}_sols"] = target_nominal.astype(np.float64)
            arrays[f"target_ls_h{h}_deg"] = target_ls.astype(np.float64)
            arrays[f"coverage_percent_h{h}"] = (np.sum(joint * aw[None, :, :], axis=(1, 2)) * 100.0).astype(np.float32)

        source_file = attr(causal, "source_file", "unknown")
        source_version = attr(causal, "source_dataset_version", "unknown")
        instruments = attr(causal, "source_instruments_year_level", "unknown")
        source_title = attr(causal, "source_global_title", "")
        target_units = attr(causal, "primary_target_units", "Pa/Pa")

    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / "validation_replay.npz"
    metadata_path = output_dir / "validation_replay.json"
    np.savez_compressed(bundle_path, **arrays)
    metadata = {
        "project": "DUSTWATCH MARS",
        "artifact_schema_version": 1,
        "exporter_version": SCRIPT_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "application_mode": "historical_validation_replay",
        "martian_year": YEAR,
        "split": "validation",
        "locked_test_years_opened": False,
        "locked_test_years": ["MY31", "MY32", "MY33"],
        "target_variable": "cdod610",
        "target_units": target_units,
        "target_description": "9.3 micrometre absorption column dust optical depth normalized to 610 Pa",
        "source_file": source_file,
        "source_dataset_version": source_version,
        "source_instruments_year_level": instruments,
        "source_global_title": source_title,
        "grid_shape": [int(len(lat)), int(len(lon))],
        "issue_time_count": int(len(issue_time)),
        "horizons_sols": list(HORIZONS),
        "maximum_input_age_sols": MAX_INPUT_AGE,
        "baseline": "persistence_latest_causal_input",
        "prediction_definition": "Latest causally available input CDOD at the same native grid cell; identical persistence prediction field for each horizon, evaluated under each horizon's distinct valid-pair mask.",
        "metrics": metrics,
        "scientific_notes": [
            "This application is a retrospective MY30 validation replay, not a live Mars forecast service.",
            "Predictions are from the persistence baseline; no machine-learning model has been trained or deployed yet.",
            "Targets are retrospective IWB CDOD estimates, not instantaneous ground truth.",
            "The future-only target mask assumes centred IWB temporal support and does not prove actual spacecraft downlink availability.",
            "Native MY30 grid is retained; no regridding, interpolation, gap filling or spatial smoothing is applied.",
            "Retrieval target uncertainty is not the same as calibrated predictive uncertainty; this application does not claim calibrated forecast probabilities.",
            "Instrument provenance is at Martian-year level only, not per grid cell.",
        ],
        "bundle_file": bundle_path.name,
        "bundle_bytes": int(bundle_path.stat().st_size),
        "bundle_sha256": sha256(bundle_path),
    }
    tmp = metadata_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(metadata_path)
    return bundle_path, metadata_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir.resolve() if args.output_dir else root / "app" / "data"
    print("DUSTWATCH MARS — Export MY30 validation replay")
    print(f"Project root : {root}")
    print(f"Output       : {output}")
    print("Years opened : MY30 only (MY31-MY33 remain locked)")
    try:
        bundle, meta = export(root, output)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    print("\nEXPORT PASSED")
    print(f"  Bundle   : {bundle} ({bundle.stat().st_size:,} bytes)")
    print(f"  Metadata : {meta}")
    for h in HORIZONS:
        row = metadata["metrics"][str(h)]
        print(f"  +{h} sols : MAE={float(row['pooled_area_weighted_mae']):.6f} | RMSE={float(row['pooled_area_weighted_rmse']):.6f} | sMAPE={float(row['pooled_area_weighted_smape_percent']):.2f}%")
    print("Only MY30 validation files were opened. Locked test years were not accessed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
