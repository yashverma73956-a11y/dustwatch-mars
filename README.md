# DUSTWATCH MARS
## Martian Atmospheric Dust Intelligence and Optical-Depth Forecasting

DUSTWATCH MARS is an independent student research project investigating short-horizon forecasting of Martian atmospheric column dust optical depth (CDOD).

The project combines multi-year archived Mars atmospheric observations, causal temporal filtering, native-grid spatial evaluation, XGBoost forecasting, persistence benchmarking, and an interactive scientific validation dashboard.

**Research build:** 1.2.0  
**Application mode:** Historical MY30 validation replay  
**Target:** CDOD610 — dust optical depth normalized to 610 Pa  
**Forecast horizons:** +3 and +5 sols

> This is a retrospective research validation application, not a live Mars forecast or mission-operations system.

## Copyright and reuse

DUSTWATCH MARS is shared publicly for inspection and portfolio demonstration. The original project materials remain copyrighted by the project author; this repository is not released under an open-source licence. Public GitHub access is still subject to GitHub's Terms of Service, including the right to view and fork public repositories through GitHub. See [RIGHTS.md](RIGHTS.md) for the full copyright and usage notice. Third-party datasets, software, and other materials remain subject to their respective terms.

## Research results

The candidate XGBoost models were trained on MY25, MY26, MY28 and MY29, selected using MY30 validation, and evaluated once on the locked independent test years MY31–MY33.

### Independent test performance

Area-weighted mean absolute error (MAE), with equal weighting across test years.

| Horizon | XGBoost MAE | Persistence MAE | MAE skill |
|---|---:|---:|---:|
| +3 sols | 0.023991 | 0.025132 | +4.54% |
| +5 sols | 0.027209 | 0.027896 | +2.46% |

XGBoost outperformed persistence in two of the three independent test years at both horizons.

### Performance by Martian year

| Test year | Horizon | XGBoost MAE | Persistence MAE | Skill |
|---|---|---:|---:|---:|
| MY31 | +3 sols | 0.024779 | 0.027064 | +8.44% |
| MY31 | +5 sols | 0.027764 | 0.029475 | +5.81% |
| MY32 | +3 sols | 0.025267 | 0.027358 | +7.64% |
| MY32 | +5 sols | 0.027920 | 0.030290 | +7.82% |
| MY33 | +3 sols | 0.021927 | 0.020975 | -4.54% |
| MY33 | +5 sols | 0.025942 | 0.023922 | -8.44% |

**Important limitation:** MY33 underperforms persistence at both horizons. MY33 uses source dataset version 2.1, with different retrieval weighting from the preceding version 2.0 years. This is a documented dataset difference, not a proven explanation for the performance degradation.

## Scientific methodology

1. **Causal input selection:** latest observation whose estimated temporal support ends by the issue time.
2. **Input freshness:** maximum permitted support age of three sols.
3. **Future-only target:** target support must begin after issue time under the centred IWB temporal-window approximation.
4. **Native spatial grid:** native latitude-longitude arrays are retained without interpolation, regridding, gap filling or spatial smoothing.
5. **Frozen model:** one candidate per horizon, with 19 causal input features.
6. **Paired benchmark:** XGBoost and persistence are evaluated on the same valid issue-time and grid-cell pairs.

The independent test years were not used for model training or candidate selection.

## Dashboard

The application provides:

- Interactive MY30 historical replay.
- +3 and +5 sol forecast horizons.
- XGBoost and persistence forecast maps.
- Observed target and absolute-error layers.
- Issue-time navigation and replay controls.
- Spatial coverage diagnostics.
- MY30 validation and MY31–MY33 independent test metrics.
- Research limitations and data provenance.

The locked-test prediction arrays are not embedded in the application. Only their aggregate evaluation evidence is displayed. The interactive maps show MY30 validation predictions.

## Technology

- Python 3.12
- FastAPI
- NumPy
- XGBoost
- HTML, CSS and JavaScript
- Docker
- Render

## Run locally

From the project root:

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

### Run tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

### API endpoints

| Endpoint | Purpose |
|---|---|
| `/api/health` | Application readiness |
| `/api/summary` | Dataset, model and evaluation metadata |
| `/api/times?horizon_sols=3` | Available +3 sol issue times |
| `/api/times?horizon_sols=5` | Available +5 sol issue times |
| `/api/map?issue_index=1&horizon_sols=3` | Forecast and validation map data |

## Repository structure

```text
dustwatch-mars/
├── app/
│   ├── data/
│   │   ├── validation_replay.npz
│   │   ├── validation_replay.json
│   │   ├── xgboost_my30_predictions.npz
│   │   └── xgboost_my30_predictions.json
│   ├── static/
│   └── main.py
├── models/
│   └── xgboost_sensitivity_excluding_MY27/
├── reports/
│   ├── experiment_design/
│   └── models/
├── scripts/
├── tests/
├── Dockerfile
├── render.yaml
└── requirements-app.txt
```

Raw and processed scientific source datasets are intentionally excluded from Git. The application uses precomputed, versioned MY30 replay artifacts.

## Scientific interpretation and limitations

- CDOD targets are retrospective IWB retrieval estimates, not instantaneous ground truth.
- The temporal-support approximation does not establish actual spacecraft downlink availability.
- Instrument provenance is available at Martian-year level, not per grid cell.
- Retrieval uncertainty is not calibrated forecast uncertainty.
- No dust-storm probability or operational warning is generated.
- MY31–MY33 performance is summarized separately from the MY30 interactive replay.
- Results do not establish universal XGBoost superiority.

## Project status

The research pipeline, frozen candidate models, independent test evaluation, MY30 prediction export, API, interactive dashboard and local test suite are complete.

Deployment configuration is provided through `Dockerfile` and `render.yaml`.

**DUSTWATCH MARS — Independent Student Research**
