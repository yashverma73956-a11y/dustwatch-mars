# App replay data

Run `python scripts/export_validation_replay.py` from the project root. It creates:

- `validation_replay.npz` — compressed MY30 maps and validity masks.
- `validation_replay.json` — provenance and validation metrics.

These two generated files are required for the dashboard to display data. They are
intentionally not included in the source release because they must be exported from
your verified local NetCDF files and experiment reports.
