# DUSTWATCH MARS — XGBoost training-year sensitivity (v1.0.2)

## Purpose

Run a controlled sensitivity experiment that excludes one primary training year (especially sparse MY27) while leaving the primary model artifacts untouched.

## What changed

- Adds `--exclude-training-year` with allowed values MY25–MY29.
- The canonical experiment manifest is still validated against the original primary split (MY25–MY29 train, MY30 validation, MY31–MY33 locked test).
- A sensitivity run trains only on the selected subset and evaluates on MY30.
- Sensitivity model files and reports are written to separate directories:
  - `models/xgboost_sensitivity_excluding_MY27/`
  - `reports/models/xgboost_sensitivity_excluding_MY27/`
- Primary outputs under `models/xgboost/` and `reports/models/xgboost_validation/` are not overwritten.
- Per-year deterministic sampling seeds are anchored to the original primary year index. Thus, the retained years use the same sampled issue-time/grid-cell rows as the primary experiment.
- Remaining training years are rebalanced to equal total objective weight.
- MY31–MY33 are not opened.

## Run

```powershell
python -m py_compile .\scripts\train_xgboost_forecasts.py
python .\scripts\train_xgboost_forecasts.py --self-test
python .\scripts\train_xgboost_forecasts.py --exclude-training-year MY27
```

## Outputs

For the MY27 exclusion run:

```text
models/xgboost_sensitivity_excluding_MY27/
  xgboost_cdod_h3.json
  xgboost_cdod_h5.json

reports/models/xgboost_sensitivity_excluding_MY27/
  xgboost_validation_summary.csv
  xgboost_validation_by_issue_time.csv
  xgboost_validation_predictions.npz
  xgboost_feature_importance_h3.csv
  xgboost_feature_importance_h5.csv
  xgboost_training_manifest.json
```

## Interpretation

Compare the sensitivity metrics with the primary model's MY30 metrics. This is a training-composition robustness test, not a new independent test set: MY30 remains the validation year and is still used for model selection. Do not open MY31–MY33 until the model and protocol are frozen.
