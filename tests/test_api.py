import hashlib
import json

import numpy as np
from fastapi.testclient import TestClient

from app import main


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_fixture(folder):
    """Create a self-contained MY30-shaped replay and XGBoost fixture.

    The fixture uses synthetic values only. It does not read production replay
    arrays, model files, or MY31-MY33 data.
    """
    folder.mkdir(parents=True, exist_ok=True)
    t, ny, nx = 3, 2, 4
    shape = (t, ny, nx)

    issue = np.array([10.0, 11.0, 12.0], dtype=np.float64)
    persistence = np.full(shape, 0.20, dtype=np.float32)
    age = np.full(shape, 1.0, dtype=np.float32)
    input_mask = np.ones(shape, dtype=np.uint8)
    target3 = np.full(shape, 0.25, dtype=np.float32)
    target5 = np.full(shape, 0.28, dtype=np.float32)
    joint3 = np.ones(shape, dtype=np.uint8)
    joint5 = np.ones(shape, dtype=np.uint8)
    joint3[1, 0, 0] = 0
    joint5[2, 1, 1] = 0

    replay_path = folder / "validation_replay.npz"
    np.savez_compressed(
        replay_path,
        issue_time_sols=issue,
        issue_soy=np.array([100.0, 101.0, 102.0]),
        issue_solar_longitude_deg=np.array([50.0, 51.0, 52.0]),
        latitude_deg=np.array([-45.0, 45.0]),
        longitude_deg=np.array([0.0, 90.0, 180.0, 270.0]),
        prediction_cdod610=persistence,
        input_age_sols=age,
        input_valid_mask=input_mask,
        target_h3_cdod610=target3,
        target_h5_cdod610=target5,
        joint_mask_h3=joint3,
        joint_mask_h5=joint5,
        target_time_h3_sols=issue + 3.0,
        target_time_h5_sols=issue + 5.0,
        target_ls_h3_deg=np.array([53.0, 54.0, 55.0]),
        target_ls_h5_deg=np.array([55.0, 56.0, 57.0]),
        coverage_percent_h3=np.array([100.0, 87.5, 100.0], dtype=np.float32),
        coverage_percent_h5=np.array([100.0, 100.0, 87.5], dtype=np.float32),
    )

    replay_metadata = {
        "project": "DUSTWATCH MARS",
        "artifact_schema_version": 1,
        "application_mode": "historical_validation_replay",
        "martian_year": "MY30",
        "split": "validation",
        "locked_test_years": ["MY31", "MY32", "MY33"],
        "locked_test_years_opened": False,
        "horizons_sols": [3, 5],
        "baseline": "persistence_latest_causal_input",
        "source_dataset_version": "2-0",
        "source_instruments_year_level": "THEMIS + MCS",
        "bundle_sha256": _sha256(replay_path),
        "metrics": {
            "3": {
                "pooled_area_weighted_mae": 0.02,
                "pooled_area_weighted_rmse": 0.03,
                "pooled_area_weighted_smape_percent": 20.0,
            },
            "5": {
                "pooled_area_weighted_mae": 0.03,
                "pooled_area_weighted_rmse": 0.04,
                "pooled_area_weighted_smape_percent": 21.0,
            },
        },
    }
    replay_metadata_path = folder / "validation_replay.json"
    replay_metadata_path.write_text(json.dumps(replay_metadata, indent=2), encoding="utf-8")

    # Predictions exist only on their corresponding joint valid-pair masks.
    xgb3 = np.full(shape, np.nan, dtype=np.float32)
    xgb5 = np.full(shape, np.nan, dtype=np.float32)
    xgb3[joint3 == 1] = 0.23
    xgb5[joint5 == 1] = 0.26

    prediction_path = folder / "xgboost_my30_predictions.npz"
    np.savez_compressed(
        prediction_path,
        xgboost_prediction_h3_cdod610=xgb3,
        xgboost_prediction_h5_cdod610=xgb5,
    )

    model_metadata = {
        "export_status": "EXPORTED_MY30_VALIDATION_PREDICTIONS",
        "martian_year": "MY30",
        "split": "validation",
        "candidate": "MY27-excluded XGBoost",
        "feature_count": main.EXPECTED_FEATURE_COUNT,
        "feature_names": main.EXPECTED_FEATURE_NAMES,
        "training_years": ["MY25", "MY26", "MY28", "MY29"],
        "forecast_horizons_sols": [3, 5],
        "maximum_input_age_sols": 3.0,
        "grid_shape": [ny, nx],
        "model_hashes": main.EXPECTED_MODEL_HASHES,
        "validation_replay_npz_sha256": replay_metadata["bundle_sha256"],
        "validation_replay_metadata_sha256": _sha256(replay_metadata_path),
        "prediction_archive_sha256": _sha256(prediction_path),
        "locked_test_evaluation": {
            "status": "COMPLETED_ONE_TIME_LOCKED_TEST",
            "test_prediction_arrays_embedded": False,
            "test_years": ["MY31", "MY32", "MY33"],
        },
    }
    model_metadata_path = folder / "xgboost_my30_predictions.json"
    model_metadata_path.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    return {
        "bundle": replay_path,
        "metadata": replay_metadata_path,
        "model_predictions": prediction_path,
        "model_metadata": model_metadata_path,
    }


def test_dashboard_and_api(monkeypatch, tmp_path):
    paths = make_fixture(tmp_path)
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "BUNDLE_PATH", paths["bundle"])
    monkeypatch.setattr(main, "METADATA_PATH", paths["metadata"])
    monkeypatch.setattr(main, "MODEL_PREDICTIONS_PATH", paths["model_predictions"])
    monkeypatch.setattr(main, "MODEL_METADATA_PATH", paths["model_metadata"])

    main.load_replay.cache_clear()
    try:
        client = TestClient(main.app)

        assert client.get("/").status_code == 200

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["data_ready"] is True
        assert health.json()["mode"] == "historical_validation_replay_with_frozen_xgboost"

        summary = client.get("/api/summary")
        assert summary.status_code == 200
        summary_json = summary.json()
        assert summary_json["martian_year"] == "MY30"
        assert summary_json["model_evaluation"]["candidate"] == "MY27-excluded XGBoost"

        for horizon in (3, 5):
            times_response = client.get(f"/api/times?horizon_sols={horizon}")
            assert times_response.status_code == 200
            times = times_response.json()["items"]
            assert len(times) == 3
            assert times[0]["valid_cells"] == 8

            issue_index = 1 if horizon == 3 else 2
            map_response = client.get(
                f"/api/map?issue_index={issue_index}&horizon_sols={horizon}"
            )
            assert map_response.status_code == 200
            payload = map_response.json()
            assert payload["valid_cells"] == 7
            assert payload["model_candidate"] == "MY27-excluded XGBoost"
            assert payload["xgboost_prediction_cdod610"][0][0] is None if horizon == 3 else payload["xgboost_prediction_cdod610"][1][1] is None
            assert payload["persistence_prediction_cdod610"][0][0] is None if horizon == 3 else payload["persistence_prediction_cdod610"][1][1] is None
            assert payload["observed_cdod610"][0][0] is None if horizon == 3 else payload["observed_cdod610"][1][1] is None
            assert payload["xgboost_absolute_error_cdod610"][0][0] is None if horizon == 3 else payload["xgboost_absolute_error_cdod610"][1][1] is None
            assert payload["persistence_absolute_error_cdod610"][0][0] is None if horizon == 3 else payload["persistence_absolute_error_cdod610"][1][1] is None

        assert client.get("/api/map?issue_index=99&horizon_sols=3").status_code == 404
        assert client.get("/api/times?horizon_sols=1").status_code == 422
        assert client.get("/api/map?issue_index=0&horizon_sols=1").status_code == 422
    finally:
        main.load_replay.cache_clear()
