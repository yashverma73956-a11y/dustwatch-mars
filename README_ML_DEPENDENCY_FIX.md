# DUSTWATCH MARS — XGBoost dependency correction

The XGBoost training script uses `xgboost.XGBRegressor`, the scikit-learn estimator interface. Install scikit-learn as an explicit dependency before running the training script.

From the repository root, with the project virtual environment active:

```powershell
python -m pip install -r .\requirements-ml.txt
python -c "import sklearn, xgboost; print('scikit-learn:', sklearn.__version__); print('XGBoost:', xgboost.__version__)"
python .\scripts\train_xgboost_forecasts.py --self-test
python .\scripts\train_xgboost_forecasts.py
```

This patch changes no project datasets, training features, masks, model settings, or validation policy. It only declares the missing Python dependency.
