#!/usr/bin/env python3
"""DUSTWATCH MARS: temporal-support and provenance audit.

Audits the LMD observation-only CDOD NetCDF files without changing source data,
interpolating missing cells, or applying quality filters.

Outputs (under data/processed/temporal_audit/):
  - temporal_year_summary.csv
  - time_window_distribution.csv
  - seasonal_time_window_coverage.csv
  - earth_time_metadata_summary.csv
  - provenance_register.csv
  - temporal_audit_report.txt

Important scientific notes:
  * cdodtw records the smallest IWB time window used for a valid grid cell.
    The IWB windows are centered on the requested map time and may use
    observations before AND after that nominal time. This matters for forecast
    target construction and leakage control.
  * MY35/MY36 MJD variables document Earth-time support of the observations.
    gridMJDanom is reported as supplied; this script does not infer its sign
    or reconstruct per-cell absolute timestamps without inspecting metadata.
  * Instrument provenance is recorded from a curated MY-specific register,
    not inferred by substring matching. The exact source title is retained.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "lmd_all_years"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "temporal_audit"

CDOD_NAME = "cdod610"
COUNT_NAME = "cdodnum"
TW_NAME = "cdodtw"

# Curated from the MY-specific source descriptions in the LMD archive and
# the Montabone et al. (2015, 2020) methodology. For mixed-source years the
# note is deliberately explicit about partial-year coverage where published.
PROVENANCE = {
    "MY24": ("TES", "TES observations; archive title says data begin around Ls 105° / sol 224."),
    "MY25": ("TES", "TES observations."),
    "MY26": ("TES + THEMIS", "TES and THEMIS observations."),
    "MY27": ("TES + THEMIS", "TES until approximately Ls 80°, then THEMIS."),
    "MY28": ("THEMIS + MCS", "THEMIS and MCS; MCS contribution begins around Ls 111°."),
    "MY29": ("THEMIS + MCS", "THEMIS and MCS observations."),
    "MY30": ("THEMIS + MCS", "THEMIS and MCS observations."),
    "MY31": ("THEMIS + MCS", "THEMIS and MCS observations."),
    "MY32": ("THEMIS + MCS", "THEMIS and MCS observations."),
    "MY33": ("THEMIS + MCS", "THEMIS and MCS; v2.1 reduces the THEMIS contribution relative to MCS."),
    "MY34": ("MCS only", "MCS only; MY34 v2.5 title explicitly states THEMIS is not used."),
    "MY35": ("MCS only", "MCS only; v2.5 title explicitly states THEMIS is not used."),
    "MY36": ("MCS only", "MCS only; v2.5 title explicitly states THEMIS is not used."),
}

EXPECTED_FILES = {
    "MY24": "griddedcdod_MY24_v2-0.nc",
    "MY25": "griddedcdod_MY25_v2-0.nc",
    "MY26": "griddedcdod_MY26_v2-0.nc",
    "MY27": "griddedcdod_MY27_v2-0.nc",
    "MY28": "griddedcdod_MY28_v2-0.nc",
    "MY29": "griddedcdod_MY29_v2-0.nc",
    "MY30": "griddedcdod_MY30_v2-0.nc",
    "MY31": "griddedcdod_MY31_v2-0.nc",
    "MY32": "griddedcdod_MY32_v2-0.nc",
    "MY33": "griddedcdod_MY33_v2-1.nc",
    "MY34": "griddedcdod_MY34_v2-5.nc",
    "MY35": "griddedcdod_MY35_v2-5.nc",
    "MY36": "griddedcdod_MY36_v2-5.nc",
}


def scalar_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return scalar_text(value.item())
        return str(value.tolist())
    return str(value)


def finite_stats(values: np.ndarray) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"n": 0, "min": None, "median": None, "p90": None, "max": None}
    return {
        "n": int(finite.size),
        "min": float(np.min(finite)),
        "median": float(np.median(finite)),
        "p90": float(np.percentile(finite, 90)),
        "max": float(np.max(finite)),
    }


def coordinate_bounds(centres: np.ndarray, latitude: bool) -> np.ndarray:
    """Return bounds for a regularly spaced, monotonic centre coordinate."""
    c = np.asarray(centres, dtype=float)
    if c.ndim != 1 or c.size < 2 or not np.all(np.isfinite(c)):
        raise ValueError("Coordinate must be a finite 1-D array with >=2 points")
    diffs = np.diff(c)
    if not (np.all(diffs > 0) or np.all(diffs < 0)):
        raise ValueError("Coordinate centres must be strictly monotonic")
    mid = (c[:-1] + c[1:]) / 2.0
    edges = np.empty(c.size + 1, dtype=float)
    edges[1:-1] = mid
    edges[0] = c[0] - diffs[0] / 2.0
    edges[-1] = c[-1] + diffs[-1] / 2.0
    if latitude:
        edges = np.clip(edges, -90.0, 90.0)
    return edges


def spherical_cell_area_weights(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Dimensionless spherical area weights for [latitude, longitude].

    For a regular lon/lat grid, cell area is proportional to
    (sin(lat_north)-sin(lat_south)) * delta_lon. The common R^2 factor cancels
    when computing coverage fractions and area-weighted means.
    """
    lat_edges = np.deg2rad(coordinate_bounds(lat, latitude=True))
    lon_edges = np.deg2rad(coordinate_bounds(lon, latitude=False))
    lat_factor = np.abs(np.sin(lat_edges[1:]) - np.sin(lat_edges[:-1]))
    lon_width = np.abs(np.diff(lon_edges))
    weights = lat_factor[:, None] * lon_width[None, :]
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Invalid spherical cell-area weights")
    return weights


def valid_observation_mask(ds: xr.Dataset) -> np.ndarray:
    cdod = np.asarray(ds[CDOD_NAME].values, dtype=float)
    count = np.asarray(ds[COUNT_NAME].values, dtype=float)
    return np.isfinite(cdod) & np.isfinite(count) & (count > 0)


def format_pct(value: float) -> str:
    return f"{value:.3f}%"


def audit_file(year: str, path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[str]]:
    findings: list[str] = []
    tw_rows: list[dict[str, Any]] = []
    seasonal_rows: list[dict[str, Any]] = []
    earth_meta: dict[str, Any] = {"martian_year": year, "file": path.name, "has_mjd_metadata": False}

    if year not in PROVENANCE:
        raise ValueError(f"No curated provenance entry for {year}")

    with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as ds:
        for required in (CDOD_NAME, COUNT_NAME, TW_NAME, "SOY", "Ls", "latitude", "longitude"):
            if required not in ds.variables and required not in ds.coords:
                raise ValueError(f"{year}: required variable/coordinate missing: {required}")

        cdod = np.asarray(ds[CDOD_NAME].values, dtype=float)
        count = np.asarray(ds[COUNT_NAME].values, dtype=float)
        tw = np.asarray(ds[TW_NAME].values, dtype=float)
        soy = np.asarray(ds["SOY"].values, dtype=float)
        ls = np.mod(np.asarray(ds["Ls"].values, dtype=float), 360.0)
        lat = np.asarray(ds["latitude"].values, dtype=float)
        lon = np.asarray(ds["longitude"].values, dtype=float)

        if cdod.ndim != 3:
            raise ValueError(f"{year}: cdod610 expected 3-D [Time, latitude, longitude], got {cdod.shape}")
        if cdod.shape != count.shape or cdod.shape != tw.shape:
            raise ValueError(f"{year}: cdod610, cdodnum and cdodtw shapes differ")
        if cdod.shape[0] != len(soy) or len(soy) != len(ls):
            raise ValueError(f"{year}: time coordinate lengths do not match CDOD time dimension")
        if cdod.shape[1:] != (len(lat), len(lon)):
            raise ValueError(f"{year}: coordinate lengths do not match CDOD spatial dimensions")

        weights = spherical_cell_area_weights(lat, lon)
        total_area = float(weights.sum())
        valid = np.isfinite(cdod) & np.isfinite(count) & (count > 0)
        valid_tw = valid & np.isfinite(tw) & (tw > 0)
        n_time, n_lat, n_lon = cdod.shape
        n_grid = n_lat * n_lon

        daily_rows = []
        all_valid_cdod = cdod[valid]
        all_valid_tw = tw[valid_tw]
        all_tw_values = np.unique(np.round(all_valid_tw, 6)) if all_valid_tw.size else np.array([])

        for t in range(n_time):
            base_mask = valid[t]
            base_coverage = float(weights[base_mask].sum() / total_area * 100.0)
            if not (-1e-8 <= base_coverage <= 100.0 + 1e-8):
                raise AssertionError(f"{year} sol index {t}: coverage outside [0,100]: {base_coverage}")
            n_valid = int(base_mask.sum())
            n_zero_window = int((base_mask & (~np.isfinite(tw[t]) | (tw[t] <= 0))).sum())
            row = {
                "martian_year": year,
                "sol": float(soy[t]),
                "solar_longitude_deg": float(ls[t]),
                "valid_grid_cells": n_valid,
                "area_weighted_coverage_percent": base_coverage,
                "valid_cells_missing_cdodtw": n_zero_window,
            }
            for threshold in (1, 3, 5, 7):
                mask = valid_tw[t] & (tw[t] <= threshold + 1e-6)
                row[f"coverage_cdodtw_le_{threshold}_percent"] = float(weights[mask].sum() / total_area * 100.0)
            daily_rows.append(row)

        # Overall time-window distribution among valid CDOD cells.
        for value in all_tw_values:
            mask = valid_tw & np.isclose(tw, value, rtol=0, atol=1e-5)
            n = int(mask.sum())
            tw_rows.append({
                "martian_year": year,
                "cdodtw_sols": float(value),
                "valid_cells": n,
                "percent_of_valid_cells": float(100.0 * n / max(1, int(valid.sum()))),
            })

        # 30-degree Ls bins, including wrap-around through modulo arithmetic.
        bin_ids = np.floor(ls / 30.0).astype(int)
        for b in range(12):
            tids = np.where(bin_ids == b)[0]
            if tids.size == 0:
                continue
            block_valid = valid[tids]
            block_tw = tw[tids]
            denom_area = float(total_area * len(tids))
            base_area = float(np.sum(block_valid * weights[None, :, :]))
            row = {
                "martian_year": year,
                "ls_bin_start_deg": b * 30,
                "ls_bin_end_deg": (b + 1) * 30,
                "sol_count": int(len(tids)),
                "area_weighted_coverage_percent": float(100.0 * base_area / denom_area),
                "valid_grid_time_cells": int(block_valid.sum()),
            }
            for threshold in (1, 3, 5, 7):
                m = block_valid & np.isfinite(block_tw) & (block_tw > 0) & (block_tw <= threshold + 1e-6)
                row[f"coverage_cdodtw_le_{threshold}_percent"] = float(
                    100.0 * np.sum(m * weights[None, :, :]) / denom_area
                )
            seasonal_rows.append(row)

        daily_df = pd.DataFrame(daily_rows)
        mean_daily_cov = float(daily_df["area_weighted_coverage_percent"].mean())
        median_daily_cov = float(daily_df["area_weighted_coverage_percent"].median())
        zero_cov_sols = int((daily_df["area_weighted_coverage_percent"] <= 1e-10).sum())
        tw_stats = finite_stats(all_valid_tw)
        cdod_stats = finite_stats(all_valid_cdod)

        # MJD metadata in MY35/MY36; report exactly what exists.
        mjd_names = ("minMJD", "aveMJD", "maxMJD", "gridMJDanom")
        present_mjd = [name for name in mjd_names if name in ds.variables]
        earth_meta["has_mjd_metadata"] = len(present_mjd) > 0
        earth_meta["mjd_variables_present"] = ",".join(present_mjd)
        for name in present_mjd:
            var = ds[name]
            earth_meta[f"{name}_dimensions"] = ",".join(var.dims)
            earth_meta[f"{name}_units"] = scalar_text(var.attrs.get("units", ""))
            earth_meta[f"{name}_long_name"] = scalar_text(var.attrs.get("long_name", ""))
            earth_meta[f"{name}_comment"] = scalar_text(var.attrs.get("comment", ""))

        if all(name in ds.variables for name in ("minMJD", "aveMJD", "maxMJD")):
            min_mjd = np.asarray(ds["minMJD"].values, dtype=float)
            ave_mjd = np.asarray(ds["aveMJD"].values, dtype=float)
            max_mjd = np.asarray(ds["maxMJD"].values, dtype=float)
            triple_valid = np.isfinite(min_mjd) & np.isfinite(ave_mjd) & np.isfinite(max_mjd)
            order_ok = triple_valid & (min_mjd <= ave_mjd) & (ave_mjd <= max_mjd)
            span = max_mjd - min_mjd
            earth_meta.update({
                "mjd_triplets_valid": int(triple_valid.sum()),
                "mjd_ordering_pass_count": int(order_ok.sum()),
                "mjd_ordering_fail_count": int((triple_valid & ~order_ok).sum()),
                "mjd_span_days_median": finite_stats(span[triple_valid])["median"],
                "mjd_span_days_p90": finite_stats(span[triple_valid])["p90"],
            })
            if int((triple_valid & ~order_ok).sum()) > 0:
                findings.append(f"{int((triple_valid & ~order_ok).sum())} MJD min/average/max ordering failures")

        if "gridMJDanom" in ds.variables:
            anom = np.asarray(ds["gridMJDanom"].values, dtype=float)
            stats = finite_stats(anom[valid] if anom.shape == valid.shape else anom)
            abs_stats = finite_stats(np.abs(anom[valid]) if anom.shape == valid.shape else np.abs(anom))
            earth_meta.update({
                "gridMJDanom_valid_n_on_valid_cdod": stats["n"],
                "gridMJDanom_median_days": stats["median"],
                "gridMJDanom_abs_median_days": abs_stats["median"],
                "gridMJDanom_abs_p90_days": abs_stats["p90"],
                "gridMJDanom_abs_max_days": abs_stats["max"],
            })

        global_title = scalar_text(ds.attrs.get("title", ""))
        source_instruments, provenance_note = PROVENANCE[year]
        # Explicit consistency warning if the title and curated register disagree.
        if year in {"MY34", "MY35", "MY36"}:
            if "no use of Mars Odyssey" not in global_title and "no use of THEMIS" not in global_title:
                findings.append("Expected explicit MY34-36 THEMIS exclusion phrase not found in global title; review provenance")
            if "MCS" not in global_title:
                findings.append("Curated provenance says MCS only, but MCS not found in global title")

        valid_tw_pct = float(100.0 * valid_tw.sum() / max(1, valid.sum()))
        tw_unique_str = ",".join(f"{v:g}" for v in all_tw_values)
        summary = {
            "martian_year": year,
            "file": path.name,
            "dataset_version": scalar_text(ds.attrs.get("version", "")),
            "source_instruments_curated": source_instruments,
            "provenance_note": provenance_note,
            "global_title": global_title,
            "time_steps": int(n_time),
            "latitude_count": int(n_lat),
            "longitude_count": int(n_lon),
            "valid_grid_time_percent": float(100.0 * valid.sum() / valid.size),
            "mean_area_weighted_daily_coverage_percent": mean_daily_cov,
            "median_daily_area_weighted_coverage_percent": median_daily_cov,
            "minimum_daily_area_weighted_coverage_percent": float(daily_df["area_weighted_coverage_percent"].min()),
            "maximum_daily_area_weighted_coverage_percent": float(daily_df["area_weighted_coverage_percent"].max()),
            "zero_coverage_sols": zero_cov_sols,
            "valid_cells_with_cdodtw_percent": valid_tw_pct,
            "cdodtw_unique_values_sols": tw_unique_str,
            "cdodtw_median_sols": tw_stats["median"],
            "cdodtw_p90_sols": tw_stats["p90"],
            "cdod610_median": cdod_stats["median"],
            "cdod610_p90": cdod_stats["p90"],
            "mjd_metadata_present": earth_meta["has_mjd_metadata"],
            "finding_count": len(findings),
        }

        # Store daily rows globally by writing them to a temporary attribute
        # in the returned summary object, then remove before CSV serialization.
        summary["_daily_rows"] = daily_rows
        summary["_findings"] = findings
        return summary, tw_rows, seasonal_rows, earth_meta, findings


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("DUSTWATCH MARS — TEMPORAL SUPPORT & PROVENANCE AUDIT")
    print("=" * 78)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Input directory: {DATA_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("No interpolation, regridding, filtering, or source-file modification.")
    print("cdodtw interpreted as the IWB time-window length recorded per valid grid cell.")

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Archive directory not found: {DATA_DIR}")

    summary_rows: list[dict[str, Any]] = []
    tw_rows_all: list[dict[str, Any]] = []
    seasonal_rows_all: list[dict[str, Any]] = []
    daily_rows_all: list[dict[str, Any]] = []
    earth_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for year, filename in EXPECTED_FILES.items():
        path = DATA_DIR / filename
        print("\n" + "=" * 78)
        print(f"AUDITING {year}: {filename}")
        print("=" * 78)
        if not path.exists():
            failures.append(f"{year}: missing file {filename}")
            print(f"FAILED: missing file {path}")
            continue
        try:
            summary, tw_rows, seasonal_rows, earth_meta, findings = audit_file(year, path)
            daily_rows = summary.pop("_daily_rows")
            summary_findings = summary.pop("_findings")
            summary_rows.append(summary)
            tw_rows_all.extend(tw_rows)
            seasonal_rows_all.extend(seasonal_rows)
            daily_rows_all.extend(daily_rows)
            earth_rows.append(earth_meta)
            provenance_rows.append({
                "martian_year": year,
                "file": filename,
                "source_instruments_curated": PROVENANCE[year][0],
                "provenance_note": PROVENANCE[year][1],
                "global_title": summary["global_title"],
            })
            print(f"Source instruments: {PROVENANCE[year][0]}")
            print(f"Grid/time: {summary['latitude_count']} x {summary['longitude_count']} x {summary['time_steps']}")
            print(f"Mean daily area coverage: {summary['mean_area_weighted_daily_coverage_percent']:.3f}%")
            print(f"Median daily area coverage: {summary['median_daily_area_weighted_coverage_percent']:.3f}%")
            print(f"Valid CDOD cells with finite positive cdodtw: {summary['valid_cells_with_cdodtw_percent']:.3f}%")
            print(f"cdodtw unique values (sols): {summary['cdodtw_unique_values_sols']}")
            if earth_meta["has_mjd_metadata"]:
                print("Earth-time metadata: present")
                if "mjd_ordering_fail_count" in earth_meta:
                    print(f"MJD ordering failures: {earth_meta['mjd_ordering_fail_count']}")
                if earth_meta.get("gridMJDanom_abs_p90_days") is not None:
                    print(f"|gridMJDanom| P90: {earth_meta['gridMJDanom_abs_p90_days']:.6f} days")
            else:
                print("Earth-time metadata: not present in this product")
            for finding in findings:
                print(f"FINDING: {finding}")
            print("Status: audited")
        except Exception as exc:  # record one file failure, continue other years
            failures.append(f"{year}: {type(exc).__name__}: {exc}")
            print(f"FAILED: {type(exc).__name__}: {exc}")

    if not summary_rows:
        raise RuntimeError("No datasets were successfully audited.")

    summary_df = pd.DataFrame(summary_rows).sort_values("martian_year")
    tw_df = pd.DataFrame(tw_rows_all)
    seasonal_df = pd.DataFrame(seasonal_rows_all)
    daily_df = pd.DataFrame(daily_rows_all)
    earth_df = pd.DataFrame(earth_rows)
    provenance_df = pd.DataFrame(provenance_rows)

    outputs = {
        "temporal_year_summary.csv": summary_df,
        "time_window_distribution.csv": tw_df,
        "seasonal_time_window_coverage.csv": seasonal_df,
        "earth_time_metadata_summary.csv": earth_df,
        "provenance_register.csv": provenance_df,
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)
    daily_df.to_csv(OUTPUT_DIR / "daily_time_window_coverage.csv", index=False)

    report_lines = [
        "DUSTWATCH MARS — TEMPORAL SUPPORT & PROVENANCE AUDIT",
        "=" * 70,
        f"Files audited successfully: {len(summary_rows)} / {len(EXPECTED_FILES)}",
        f"Failures: {len(failures)}",
        "",
        "SCIENTIFIC INTERPRETATION",
        "1. cdodtw records the IWB time-window length used to populate each valid grid cell.",
        "2. IWB windows are centered around the nominal map time; observations can occur before and after that time.",
        "3. A value produced with a 3-, 5-, or 7-sol window is temporally smoothed and must not be treated as an instantaneous measurement.",
        "4. For predictive evaluation, labels with multi-sol support can contain observations later than the nominal target time.",
        "5. MY35/MY36 Earth-time metadata (minMJD, aveMJD, maxMJD, gridMJDanom) should be retained for temporal-alignment analysis.",
        "6. Instrument provenance below is curated per MY and not inferred from naive substring matching.",
        "7. This audit does not establish cross-year homogeneity or authorize model training.",
        "",
        "YEAR SUMMARY",
        summary_df[["martian_year", "source_instruments_curated", "mean_area_weighted_daily_coverage_percent", "valid_cells_with_cdodtw_percent", "cdodtw_unique_values_sols", "mjd_metadata_present"]].to_string(index=False),
        "",
        "FAILURES",
        *(failures if failures else ["None"]),
        "",
        "OUTPUT FILES",
        *[str(OUTPUT_DIR / name) for name in list(outputs) + ["daily_time_window_coverage.csv"]],
    ]
    (OUTPUT_DIR / "temporal_audit_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    print("\n" + "=" * 78)
    print("TEMPORAL SUPPORT AUDIT FINISHED")
    print("=" * 78)
    print(f"Successfully audited: {len(summary_rows)} / {len(EXPECTED_FILES)}")
    print(f"Failures: {len(failures)}")
    print("\nYEAR SUMMARY")
    print(summary_df[[
        "martian_year",
        "source_instruments_curated",
        "mean_area_weighted_daily_coverage_percent",
        "valid_cells_with_cdodtw_percent",
        "cdodtw_unique_values_sols",
        "mjd_metadata_present",
    ]].to_string(index=False))
    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)
    print("\nCRITICAL: inspect cdodtw distributions before defining forecast targets.")
    print("A centered multi-sol IWB window can use observations after the nominal map time.")
    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(" -", failure)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
