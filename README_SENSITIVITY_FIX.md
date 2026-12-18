# DUSTWATCH MARS XGBoost sensitivity fix — v1.0.3

## Defect fixed

Version 1.0.2 correctly filtered the training years for sensitivity runs and passed
that list into `train_one_horizon`, but `evaluate_validation` referenced
`train_years` without accepting it as an argument. The first sensitivity model was
fit and saved; evaluation then stopped with `NameError: name 'train_years' is not defined`.

Version 1.0.3 adds `train_years` to `evaluate_validation` and passes the selected
training-year list through explicitly. The report metadata therefore records the
actual training years used by the sensitivity experiment.

A synthetic regression test exercises the validation evaluation path and checks
that the filtered training-year metadata is propagated. The existing synthetic
XGBoost tree-split regression test remains enabled.

## Install

Extract this package into the project root. It replaces only:

`scripts/train_xgboost_forecasts.py`

No scientific NetCDF data, baseline reports, primary model files, or dashboard
files are changed by installation.

## Run checks

```powershell
python -m py_compile .\scripts\train_xgboost_forecasts.py
python .\scripts\train_xgboost_forecasts.py --self-test
```

## Run the MY27 sensitivity experiment

```powershell
python .\scripts\train_xgboost_forecasts.py --exclude-training-year MY27
```

Sensitivity outputs remain isolated under:

- `reports/models/xgboost_sensitivity_excluding_MY27/`
- `models/xgboost_sensitivity_excluding_MY27/`

The run uses MY25, MY26, MY28 and MY29 for training, MY30 for validation, and
must not open MY31–MY33.
