# DUSTWATCH MARS — Project 01 website

A static, responsive research-project webpage for the Martian Dust Storm Predictor.

## Run locally on Windows

1. Extract the ZIP file.
2. Open the extracted `dustwatch_mars_project01` folder in VS Code.
3. Open the VS Code terminal (`Terminal` → `New Terminal`).
4. Run:

```powershell
py -m http.server 5500
```

5. Open this address in your browser:

```text
http://localhost:5500
```

To stop the local server, press `Ctrl + C` in the terminal.

## Files

- `index.html` — complete Project 01 webpage.
- `styles.css` — responsive visual design.
- `app.js` — interactive Mars solar-longitude (Ls) season explorer and mobile navigation.
- `PROJECT_BLUEPRINT.md` — scientific scope, data strategy, model plan, validation protocol and repository structure.

## Important status note

This is a project website and research blueprint, not a trained prediction system. It intentionally shows no fabricated forecast probabilities, accuracy scores or live Mars conditions. The NASA/JPL imagery and external scientific data links retain their source attribution.

## Next engineering milestone

Start with the first data-audit notebook. Download a small sample of the observation-only daily CDOD NetCDF files from the Martian dust optical-depth archive, inspect its variables and metadata, and create a reproducible plot before training any model.
