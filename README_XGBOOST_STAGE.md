# DUSTWATCH MARS — XGBoost Stage 1

## Purpose
Train separate +3-sol and +5-sol CDOD regression models using MY25–MY29 only, evaluate on MY30 only, and never open MY31–MY33.

## Install
From the repository root, with the project virtual environment active:

```powershell
python -m pip install --upgrade pip
python -m pip install -r .\requirements-ml.txt
```

On Windows, if XGBoost reports a missing runtime DLL, install the current Microsoft Visual C++ Redistributable (x64), restart the terminal, and retry the import.

## Verify

```powershell
python -c "import xgboost; print(xgboost.__version__)"
python -m py_compile .\scripts\train_xgboost_forecasts.py
python .\scripts\train_xgboost_forecasts.py --self-test
```

## Train

```powershell
python .\scripts\train_xgboost_forecasts.py
```

Default training settings: at most 300 samples per issue time per Martian year, 350 estimators, depth 7, CPU histogram method, deterministic sampling, and equal total sample weight per training year. Training runs separately for horizons +3 and +5.

Optional lower-cost smoke run (still uses real training data; not a final model):

```powershell
python .\scripts\train_xgboost_forecasts.py --max-samples-per-issue 100 --estimators 100 --threads 4
```

## Outputs

- `models/xgboost/xgboost_cdod_h3.json`
- `models/xgboost/xgboost_cdod_h5.json`
- `reports/models/xgboost_validation/xgboost_validation_summary.csv`
- `reports/models/xgboost_validation/xgboost_validation_by_issue_time.csv`
- `reports/models/xgboost_validation/xgboost_validation_predictions.npz`
- `reports/models/xgboost_validation/xgboost_feature_importance_h3.csv`
- `reports/models/xgboost_validation/xgboost_feature_importance_h5.csv`
- `reports/models/xgboost_validation/xgboost_training_manifest.json`

## Scientific safeguards

- MY25–MY29 are the only training years read.
- MY30 is the only validation year read.
- MY31–MY33 are not opened.
- The joint input-fresh / future-only target masks are independently recomputed and checked.
- Training retains native grids; no spatial regridding or gap filling is performed.
- Causal one-issue lag features use only the previous issue-time snapshot.
- The row cap is per issue time; inverse sampling probability and spherical cell-area weights are applied.
- Martian years are equalized by total training weight.
- Negative raw predictions are clipped to zero because CDOD is non-negative; clipped counts are reported.
- This is a research regression model on retrospective IWB targets, not an operational Mars forecast or a calibrated storm-probability system.

## Validation interpretation
A positive MAE skill versus persistence means the XGBoost MAE is lower than persistence on the MY30 validation set. MY30 is used for model selection, not final independent proof. The locked MY31–MY33 test must remain untouched until model design and evaluation choices are frozen.
