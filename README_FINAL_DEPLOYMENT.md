# DUSTWATCH MARS — Final application and deployment release

## What this release delivers

This release turns the validated MY30 persistence baseline into a browser-based,
read-only research dashboard with a FastAPI API. It includes:

- An interactive native-grid CDOD replay for MY30 validation.
- +3-sol and +5-sol persistence views.
- Persistence MAE, RMSE and sMAPE from the already completed MY30 validation run.
- Per-issue spatial coverage and input-age diagnostics.
- Explicit provenance, temporal-support caveats and locked-test safeguards.
- A compact NPZ export so the web server does not need the full NetCDF archive.
- Docker and Render deployment configuration.

**This is a functioning historical validation application, not yet a trained ML
forecasting system or live Mars weather service.** The only deployed forecast method
in this release is persistence. Seasonal-naive and machine-learning models are not
claimed to exist until their training and independent evaluation are complete.

## 1. Merge this release into the existing Windows project

Extract the ZIP into:

`C:\Users\HP\Desktop\dustwatch_mars_project01\dustwatch_mars_project01`

Choose **Extract here / merge folders**. Keep the existing `data` folder and all
NetCDF datasets. The release adds `app/`, `tests/`, deployment files, and the exporter.
It also includes the research scripts that have already been run successfully.

Open PowerShell in the project root and confirm:

```powershell
Get-Location
Test-Path .\data\processed\causal_daily\MY30_causal_daily.nc
Test-Path .\data\processed\forecast_sample_masks\MY30_forecast_sample_masks.nc
Test-Path .\reports\experiment_design\experiment_split_manifest.json
Test-Path .\reports\baselines\persistence_validation\persistence_validation_summary.csv
```

All four commands should return `True`.

## 2. Install the application and exporter dependencies

Use the active project virtual environment:

```powershell
python -m pip install -r .\requirements-app.txt
python -m pip install -r .\requirements-research.txt
```

## 3. Export the real MY30 validation maps

This step is required before the dashboard can show data:

```powershell
python -m py_compile .\scripts\export_validation_replay.py
python .\scripts\export_validation_replay.py
```

Expected output files:

```text
app\data\validation_replay.npz
app\data\validation_replay.json
```

The exporter reads only MY30 causal and mask NetCDF files. It checks the experiment
manifest, the MY30 persistence summary, support-time constraints, sample masks,
coordinates and sample counts. It does not open MY31, MY32 or MY33.

Confirm the artifacts exist:

```powershell
Get-Item .\app\data\validation_replay.npz, .\app\data\validation_replay.json |
    Select-Object Name, Length, LastWriteTime
```

## 4. Run the app locally

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

- Dashboard: http://127.0.0.1:8000
- API health: http://127.0.0.1:8000/api/health
- Interactive API docs: http://127.0.0.1:8000/api/docs

Stop the server with `Ctrl+C`.

## 5. Test the application

```powershell
python -m pip install -r .\requirements-dev.txt
python -m pytest -q
```

Tests use synthetic in-memory fixtures only. They do not replace the real-data export
validation and do not read the locked test years.

## 6. Deploy to Render using GitHub

### 6.1 Create a GitHub repository

Create an empty repository named `dustwatch-mars`. Do not upload the raw archive or
processed NetCDF datasets. The compact exported MY30 validation replay is the only
scientific data artifact required by this dashboard.

From the project root, initialise Git if this folder is not already a repository:

```powershell
git status
```

If Git says this is not a repository:

```powershell
git init
git branch -M main
```

Add only the application, compact replay, scripts, requirements and deployment files:

```powershell
git add .\app .\tests .\scripts\export_validation_replay.py .\scripts\audit_seasonal_coverage.py .\scripts\create_experiment_manifest.py .\scripts\run_persistence_baseline.py .\scripts\run_local_app.ps1 .\Dockerfile .\render.yaml .\.dockerignore .\.gitignore .\requirements-app.txt .\requirements-research.txt .\requirements-dev.txt .\README_FINAL_DEPLOYMENT.md
```

Check the staged files carefully. The following must **not** appear in the staged list:

- `data/raw/`
- `data/processed/`
- `.venv/`
- any API key, password, private token or `.env` file

```powershell
git status --short
```

Commit and push (replace the URL with the actual GitHub repository URL):

```powershell
git commit -m "Deploy DUSTWATCH MARS validation replay"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/dustwatch-mars.git
git push -u origin main
```

If `origin` already exists, inspect it with `git remote -v`; do not add a duplicate.

### 6.2 Create the Render service

1. Sign in to Render and connect your GitHub account.
2. Choose **New + → Web Service** and select `dustwatch-mars`.
3. Choose the Docker runtime / Dockerfile build.
4. Select the `main` branch.
5. For a demonstration, choose the Free plan where available. `render.yaml` includes the same service configuration and health-check path.
6. Deploy. Render builds the included Dockerfile and publishes an `onrender.com` URL.
7. Check `https://YOUR-SERVICE.onrender.com/api/health`; `data_ready` must be `true`.
8. Open the root URL and test both forecast horizons, map layers, timeline and replay controls.

The container listens on `0.0.0.0` and reads Render's `PORT` environment variable.
The exported replay is copied into the image at build time. The app is read-only and
therefore does not need a persistent disk for this release.

## 7. Hosting limits and costs

Render's current free web service plan sleeps after 15 minutes without inbound traffic
and typically takes about a minute to wake. Free services have an ephemeral filesystem;
this app avoids depending on runtime file writes by packaging the compact replay in the
Docker image. The free tier is suitable for a demonstration, not an always-on operational
service. Paid Render web services are currently listed from US$7/month; pricing can
change, so verify it in the Render dashboard before purchase.

## 8. Updating the hosted replay

After a new validation artifact is generated locally:

```powershell
python .\scripts\export_validation_replay.py
git add .\app\data\validation_replay.npz .\app\data\validation_replay.json
git commit -m "Update MY30 validation replay artifact"
git push
```

Render rebuilds and redeploys the image. Never replace the validation replay with
locked test-year maps during model development.

## 9. Scientific release gates still open

This app is useful as a real, reproducible software demonstration, but these steps are
still required before claiming a validated predictive AI product:

1. Implement a seasonal-naive baseline using a defensible spatial-alignment strategy.
2. Compare persistence and seasonal-naive on the same MY30 validation masks.
3. Build a leakage-controlled training matrix from MY25-MY29 only; preserve missingness,
   uncertainty, age, season and spatial provenance.
4. Fit an interpretable model (for example, XGBoost) using training years only.
5. Tune on MY30 only. Do not use MY31-MY33 for feature selection or tuning.
6. Freeze model, preprocessing, thresholds and evaluation protocol.
7. Run one final test on MY31-MY33; report MY33 v2.1 separately.
8. Add event labels, calibrated uncertainty and regional-event metrics only after their
   definitions and validation are complete.

A model that fails to beat persistence should be reported honestly; architecture size is
not proof of forecast skill.

## 10. Troubleshooting

**Dashboard says replay data not exported**

Run `python .\scripts\export_validation_replay.py` from the project root and check that
both files appear under `app\data`.

**API returns 503**

The bundle is missing, invalid or built from a different manifest. Rerun the exporter
and inspect its first error. Do not manually edit the JSON or NPZ.

**Render deploy fails on port detection**

Do not change the bind host. The Docker command already binds to `0.0.0.0:${PORT:-10000}`.
Inspect the Render build/runtime logs for missing files or dependencies.

**GitHub rejects a large file**

Do not add `data/raw` or `data/processed`. Remove those paths from the staging area and
push only the files listed in section 6.1. The compact app replay is meant to be small.


## Release 1.1.0 interface improvements

- The replay opens at the median-coverage valid issue time rather than the first non-empty issue time.
- The long issue-time dropdown is replaced by an accessible range slider with compact issue position and coverage readouts.
- Previous/next and autoplay navigation cycle only through valid issue times.
- Selecting sparse issue times displays a prominent spatial-coverage warning.
- The coverage timeline is clickable to select the nearest valid issue time.

The default median-coverage selection is a usability choice, not a scientific filtering rule. All valid issue times remain available in the replay.
