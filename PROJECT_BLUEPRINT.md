# DUSTWATCH MARS — Project 01 Technical Blueprint

## 1. Project identity

**Name:** DUSTWATCH MARS — Martian Atmospheric Dust Intelligence and Early Warning System  
**Type:** Independent student research project  
**Discipline:** Planetary science, scientific data engineering, machine learning, visualization  
**Core output:** Forecast maps of column dust optical depth (CDOD) at +1, +3 and +5 sols, plus calibrated probabilities of dust escalation and candidate regional events.

This is not a NASA-affiliated project and is not an operational Mars weather service.

## 2. Problem statement

Martian airborne dust strongly affects atmospheric radiative heating and can alter the environment experienced by surface missions. Dust opacity observations and atmospheric reanalyses exist, but forecasting remains difficult because observations are sparse, heterogeneous and incomplete, while the most extreme events are rare. The project will build and evaluate a reproducible, uncertainty-aware forecasting workflow that uses archived observations and atmospheric context to estimate future dust opacity and communicate risk.

## 3. Research question

Can a physics-informed, uncertainty-aware machine-learning model forecast the next 1, 3 and 5 sols of Martian column dust optical depth, and identify local or regional dust-event risk on Martian years excluded from training?

### Hypotheses to test

- H1: Recent CDOD history plus seasonal and spatial context can outperform persistence and seasonal-climatology baselines for at least some forecast horizons.
- H2: Thermal precursor features may improve detection of some regional dust-storm developments, subject to independent validation.
- H3: A spatial sequence model may improve forecast-map structure over a grid-cell model, but only if it generalizes to held-out Mars years.
- H4: Calibrated probabilities and explicit uncertainty will provide more useful mission warnings than a single hard class label.

These are hypotheses, not pre-established results.

## 4. Scientific target and outputs

### Primary target

Daily 9.3 μm absorption column dust optical depth (CDOD) from the Montabone Mars dust climatology observation-only product. Keep native metadata and conventions intact.

### Forecast horizons

- +1 sol
- +3 sols
- +5 sols

### Outputs

1. Future CDOD grid/map for each horizon.
2. Predicted CDOD anomaly relative to an appropriate seasonal reference.
3. Probability of rapid dust escalation.
4. Candidate local / regional event footprint with estimated area and duration.
5. Prediction uncertainty and observation-coverage mask.
6. Mission-facing explanation of the factors contributing to a warning.

### Important measurement rule

Do not directly merge 9.3 μm column absorption CDOD, 21.6 μm MCS profile opacity and visible MARCI image brightness as equivalent measurements. They differ in wavelength, retrieval geometry, vertical sensitivity and processing. Use one coherent target product; use auxiliary products only after documenting harmonization, uncertainty and temporal/spatial alignment.

## 5. Data sources

### D-01 — Martian atmospheric dust optical-depth climatology (primary)

- Archive: https://www-mars.lmd.jussieu.fr/mars/dust_climatology/
- Product: observation-only, incomplete-coverage daily irregularly gridded 9.3 μm absorption CDOD maps.
- Coverage listed by the archive: Mars Years 24–36.
- Native map grid varies by Mars year (documented archive resolutions include 6° longitude × 3° latitude and 6° × 5°).
- Daily product: one map per sol; selected MY34–36 products also have 6-hour temporal resolution.
- Files are NetCDF.
- Use the observation-only maps for labels. Preserve missing-data masks. Do not use reconstructed/kriged maps as independent observed truth.

### D-02 — Mars Climate Sounder (MCS)

- Archive: https://pds-atmospheres.nmsu.edu/data_and_services/atmospheres_data/MARS/mcs.html
- MRO instrument observations; derived atmospheric temperature, dust opacity and water-ice opacity profiles.
- Archive page identifies DDR Version 6.2 (September 2025) and states that the version includes column dust/water-ice optical depths and improved surface brightness temperatures.
- The archive page lists data through 31 July 2025 at the time reviewed for this project.
- Treat the profile dust opacity as a different measurement product from the 9.3 μm CDOD target unless a defensible harmonization is performed.

### D-03 — MARCI daily global maps

- PDS bundle: https://pds.nasa.gov/ds-view/pds/viewBundle.jsp?identifier=urn%3Anasa%3Apds%3Amars_mro_marci_dailyglobalmosaics_wang_2023&version=2.0
- Daily global mosaics from the Mars Color Imager on MRO.
- Use for event context, visual quality control and independent manual review. Do not interpret image brightness alone as calibrated CDOD.

### D-04 — OpenMARS

- Repository: https://ordo.open.ac.uk/collections/OpenMARS/_database/4278950
- OpenMARS is a reanalysis combining spacecraft retrievals and a Mars global circulation model; the published record covers 1999–2015 / almost nine Mars years.
- Use atmospheric fields such as temperature and winds as contextual predictors only when their time coverage and lineage are clear.
- A reanalysis is not an independent direct observation. Document this in model cards and evaluation reports.

### D-05 — Mars Climate Database (optional context)

- Access: https://www-mars.lmd.jussieu.fr/mars/access
- A GCM-derived climatological database; its averaging and scenario assumptions mean it should not be treated as a sequence of actual daily observations.
- Use only for climatological context or sensitivity analysis, not as the main observed test truth.

## 6. Feature engineering

Candidate predictors at time t:

- CDOD at t, t−1, t−2, t−3 and t−5 sols (subject to data availability).
- Recent CDOD change, rolling median, rolling variability and local spatial gradient.
- Solar longitude Ls encoded as sin(2πLs/360) and cos(2πLs/360), not as a raw linear angle only.
- Latitude and longitude encoded cyclically; latitude-aware grid-cell area.
- Surface brightness temperature and temperature anomaly, where compatible MCS or reanalysis data are available.
- Atmospheric temperature profile summaries and vertical dust-profile descriptors.
- Wind components and pressure, where consistent reanalysis fields are available.
- Observation mask, uncertainty/quality fields and time since last valid observation.

All features must be available at or before the forecast issue time. Do not leak future observations into input features, interpolation, scaling or thresholds.

## 7. Model development sequence

### Stage A — Baselines

1. Persistence: future CDOD equals the latest valid CDOD.
2. Seasonal climatology: expected CDOD for a location and seasonal bin, computed from training years only.
3. Optional autoregressive linear baseline.

### Stage B — Interpretable tabular model

- XGBoost or scikit-learn HistGradientBoosting.
- One sample per valid grid cell / issue time / horizon.
- Group validation by Mars year and storm event.
- Feature importance and SHAP-style explanations only after leakage checks.

### Stage C — Spatial sequence model

- Compact ConvLSTM or U-Net-style temporal model.
- Input: prior CDOD map sequence, static location/season channels, optional temperature/wind channels and missing-data masks.
- Output: future CDOD maps for multiple horizons.
- Use masked loss so missing pixels do not become artificial zero-dust labels.

### Stage D — Probability and uncertainty

- Ensemble models or quantile/regression intervals for continuous CDOD.
- Calibrate event probabilities on validation data only.
- Report confidence and coverage limitations alongside every warning.

## 8. Event definitions and warning logic

Use explicit, cited criteria and keep the distinction between event detection and forecasting clear.

- A regional storm criterion used in the literature is area of roughly 1.6 × 10^6 km² or greater and duration of at least 3 sols.
- Compute physical area per latitude-dependent grid cell, not by counting pixels as equal-area.
- Use connected components with longitude wrap-around when identifying contiguous storm footprints.
- Derive CDOD anomaly thresholds from training data only; do not tune them on the final test Mars year.
- A global / planet-encircling candidate requires planet-scale spatial coverage evidence. A local opacity threshold cannot establish a global storm.
- The dashboard's low / elevated / high / critical bands must be selected using validation and calibration, not invented in advance as scientific probabilities.

## 9. Validation design

### Leakage-safe split

- Group observations by complete Mars Year and storm event.
- Use a walk-forward or leave-one-Mars-year-out strategy.
- Include event-aware tests around MY25 (2001), MY28 (2007) and MY34 (2018), associated with well-documented global dust storms.
- Run leave-one-global-storm-year-out experiments where data volume permits.
- Keep all temporal frames from one storm event in the same fold.
- Fit scaling, imputation, seasonal climatology and event thresholds on training data only.

### Metrics

Continuous CDOD forecast:
- MAE, RMSE, R².
- Skill score relative to persistence and seasonal climatology.
- Spatial anomaly correlation and error by latitude / season.

Event detection:
- Precision, recall, F1, PR-AUC, critical success index (CSI), probability of detection and false-alarm ratio.
- ROC-AUC may be included but must not be the only metric because major storms are rare.

Probability quality:
- Brier score, reliability diagram and calibration error.

Spatial forecast:
- Intersection-over-union (IoU), Dice score, storm-area error and centroid displacement.

### Minimum standard for a successful result

The ML model must beat at least one simple baseline on a leakage-safe held-out evaluation for a clearly defined metric and horizon. If it does not, report that honestly and investigate why. A sophisticated architecture is not a success by itself.

## 10. Software stack

- Python 3.11 or 3.12
- xarray, netCDF4, numpy, pandas
- scipy, scikit-learn, xgboost
- PyTorch (only for the spatial sequence stage)
- matplotlib, cartopy, plotly
- FastAPI (optional API layer)
- React + TypeScript (dashboard when model outputs are ready)
- Git + GitHub for versioning and reproducibility

A laptop is enough for the data audit and tabular baseline. A GPU is optional for a compact ConvLSTM; it is not required to begin.

## 11. Proposed repository structure

```text
dustwatch-mars/
├── data/
│   ├── raw/                 # downloaded source files; never edit in place
│   ├── interim/             # harmonized intermediate files
│   ├── processed/           # train/validation/test-ready data
│   └── DATA_SOURCES.md
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_cdod_exploration.ipynb
│   └── 03_event_catalog.ipynb
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── features/
│   ├── baselines/
│   ├── models/
│   ├── evaluation/
│   └── risk/
├── dashboard/
├── reports/
│   ├── figures/
│   └── experiment_logs/
├── configs/
├── tests/
├── PROJECT_BLUEPRINT.md
├── requirements.txt
└── README.md
```

## 12. First practical milestone

Do not start by training a deep neural network. First:

1. Download one small sample NetCDF file from D-01.
2. Inspect dimensions, variable names, units, coordinates, fill values and data-quality flags.
3. Plot one daily CDOD map and one time series for a fixed region.
4. Write a data dictionary and preserve the source citation/DOI.
5. Confirm how Mars Year, sol and Ls are represented.
6. Only then create the repeatable download and preprocessing pipeline.

## 13. Key references

1. Montabone et al., *Climatologies of the Martian Atmospheric Dust Optical Depth*, data archive: https://www-mars.lmd.jussieu.fr/mars/dust_climatology/
2. MRO Mars Climate Sounder archive, DDR v6.2: https://pds-atmospheres.nmsu.edu/data_and_services/atmospheres_data/MARS/mcs.html
3. MRO MARCI daily global maps, NASA PDS bundle: https://pds.nasa.gov/ds-view/pds/viewBundle.jsp?identifier=urn%3Anasa%3Apds%3Amars_mro_marci_dailyglobalmosaics_wang_2023&version=2.0
4. Holmes et al. (2020), *OpenMARS: A global record of martian weather from 1999 to 2015*: https://doi.org/10.1016/j.pss.2020.104962
5. *Thermal Precursors to Regional Dust Storms on Mars: Observations With Mars Climate Sounder* (published 9 November 2025): https://doi.org/10.1029/2025JE009216
6. *Temporal and Spatial Prediction of Column Dust Optical Depth Trend on Mars Based on Deep Learning* (2025): https://doi.org/10.3390/rs17081472
7. NASA Science Data Portal, *First Steps in Building a Martian Atmosphere Foundation Model* (updated 7 August 2026): https://science.data.nasa.gov/blog/first-steps-mars-ai-foundation-model
8. Cheon (2026), *Mars-ENS: A lightweight ensemble model for probabilistic weather and dust forecasts on Mars*, arXiv preprint (13 December 2026): https://arxiv.org/abs/2612.20405

---

**Project status:** Research design and website prototype only. No dataset has yet been downloaded or model trained. All future performance claims must be supported by reproducible results.
