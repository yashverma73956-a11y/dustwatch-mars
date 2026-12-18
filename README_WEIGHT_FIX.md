# DUSTWATCH MARS — XGBoost objective-weight correction (v1.0.1)

## Why this correction is necessary

The previous training script normalized all training sample weights to a total of exactly 1.0 while using XGBoost `min_child_weight=10` and `reg_lambda=10`.

For squared-error regression, the per-row Hessian is 1 multiplied by the sample weight. Therefore, the sum of Hessian weights over the entire training set was only 1.0. No child node could satisfy `min_child_weight=10`, so the trees could not split. A synthetic regression test reproduces this: the old weight scale results in zero split features; scaling the same relative weights to mean 1 permits tree splits.

As a result, the first reported XGBoost metrics (MAE 0.084414 for +3 sols and 0.084751 for +5 sols) are **invalid as a meaningful ML benchmark**. Do not report them as evidence of model skill or failure.

## Correction

Version 1.0.1 preserves all relative sample weights and equal total contribution from each training Martian year, but rescales the combined weights so their sum equals the number of training rows (mean sample weight = 1). This puts `min_child_weight=10` on a meaningful weighted-Hessian scale. The script prints each year's final objective weight sum and adds weight diagnostics to the training manifest.

The script also adds a synthetic XGBoost tree-split regression test to `--self-test`.

## Install

From the project root in PowerShell:

```powershell
Copy-Item "$HOME\Downloads\train_xgboost_forecasts.py" `
  ".\scripts\train_xgboost_forecasts.py" -Force
Copy-Item "$HOME\Downloads\requirements-ml.txt" `
  ".\requirements-ml.txt" -Force

python -m py_compile .\scripts\train_xgboost_forecasts.py
python .\scripts\train_xgboost_forecasts.py --self-test
```

Then run the model training command:

```powershell
python .\scripts\train_xgboost_forecasts.py
```

Training remains MY25-MY29, validation MY30. MY31-MY33 remain unopened. Existing model JSON files and validation reports will be overwritten by this corrected run. This does not modify any raw or processed NetCDF datasets.
