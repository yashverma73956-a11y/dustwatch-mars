#!/usr/bin/env python3
"""Audit DUSTWATCH MARS causal daily NetCDF outputs.

Read-only diagnostic. Does not modify generated datasets.

Checks:
- Input support-age freshness at 1/3/5-sol cutoffs and unlimited carry-forward.
- Fraction of nominally available input area that is stale.
- Target-label temporal support: target IWB window must begin at/after issue time
  to qualify as a wholly-future verification label.
- Output dimensions, masks, ranges, coordinate monotonicity and basic causality.

Important:
This script evaluates the existing builder's stored arrays. It does not establish
real-time orbital telemetry/downlink availability or make IWB labels instantaneous.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

HORIZONS = (1, 3, 5)
AGE_CUTOFFS = (1.0, 3.0, 5.0)
TOL = 1e-7


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input-dir", type=Path,
        default=Path("data/processed/causal_daily"),
        help="Directory containing MYxx_causal_daily.nc files.",
    )
    p.add_argument(
        "--output-dir", type=Path,
        default=Path("data/processed/causal_dataset_audit"),
        help="Directory for diagnostic CSV/JSON/TXT outputs.",
    )
    return p.parse_args()


def latitude_band_weights(lat: np.ndarray) -> np.ndarray:
    lat = np.asarray(lat, dtype=np.float64)
    if lat.ndim != 1 or lat.size < 2 or not np.all(np.isfinite(lat)):
        raise ValueError("Invalid latitude coordinate.")
    order = np.argsort(lat)
    s = lat[order]
    if np.any(np.diff(s) <= 0):
        raise ValueError("Latitude centres must be unique.")
    mid = 0.5 * (s[:-1] + s[1:])
    edges = np.empty(s.size + 1, dtype=np.float64)
    edges[1:-1] = mid
    edges[0] = max(-90.0, s[0] - 0.5 * (s[1] - s[0]))
    edges[-1] = min(90.0, s[-1] + 0.5 * (s[-1] - s[-2]))
    w = np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1]))
    if np.any(w <= 0):
        raise ValueError("Non-positive spherical latitude-band area.")
    # Output files produced by the builder sort latitude ascending.
    if not np.array_equal(order, np.arange(lat.size)):
        raise ValueError("Output latitude coordinate is not ascending; unexpected builder output.")
    return w


def area_coverage(mask: np.ndarray, lat_w: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[0] != lat_w.size:
        raise ValueError("Mask shape is incompatible with latitude weights.")
    total = float(lat_w.sum() * mask.shape[1])
    value = 100.0 * float(np.sum(mask * lat_w[:, None])) / total
    if not (-1e-8 <= value <= 100.0 + 1e-8):
        raise ValueError(f"Coverage outside [0,100]: {value}")
    return min(100.0, max(0.0, value))


def weighted_age_percentile(age: np.ndarray, mask: np.ndarray, lat_w: np.ndarray, q: float) -> float:
    """Area-weighted percentile over all issue-time/grid-cell samples."""
    a = np.asarray(age, dtype=np.float64)
    m = np.asarray(mask, dtype=bool) & np.isfinite(a)
    if not m.any():
        return float("nan")
    weights = np.broadcast_to(lat_w[None, :, None], a.shape)[m]
    values = a[m]
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    target = (q / 100.0) * cumulative[-1]
    return float(values[min(np.searchsorted(cumulative, target, side="left"), len(values) - 1)])


def mean_median_coverage(masks: np.ndarray, lat_w: np.ndarray) -> tuple[float, float, float, float]:
    per_issue = np.array([area_coverage(m, lat_w) for m in masks], dtype=np.float64)
    return (
        float(np.mean(per_issue)),
        float(np.median(per_issue)),
        float(np.min(per_issue)),
        float(np.max(per_issue)),
    )


def inspect_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    year = path.name.split("_")[0]
    input_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    warnings: list[str] = []

    with xr.open_dataset(path, decode_times=False) as ds:
        required = [
            "input_valid_mask",
            "input_age_since_latest_support_sols",
            "input_age_since_source_nominal_sols",
            "issue_time",
            "latitude",
            "longitude",
        ]
        missing = [v for v in required if v not in ds.variables and v not in ds.coords]
        if missing:
            raise ValueError(f"{path.name}: missing required variables/coordinates: {missing}")

        issue = np.asarray(ds["issue_time"].values, dtype=np.float64)
        lat = np.asarray(ds["latitude"].values, dtype=np.float64)
        lon = np.asarray(ds["longitude"].values, dtype=np.float64)
        if issue.ndim != 1 or not np.all(np.isfinite(issue)) or np.any(np.diff(issue) <= 0):
            raise ValueError(f"{path.name}: issue_time must be finite and strictly increasing.")
        if lon.ndim != 1 or lon.size < 2:
            raise ValueError(f"{path.name}: invalid longitude coordinate.")
        lon_sorted = np.sort(lon)
        dlon = np.diff(lon_sorted)
        if not np.allclose(dlon, np.median(dlon), atol=1e-5, rtol=0) or not np.isclose(np.median(dlon) * lon.size, 360.0, atol=1e-4):
            raise ValueError(f"{path.name}: longitude is not a regular global grid.")

        lat_w = latitude_band_weights(lat)
        mask = np.asarray(ds["input_valid_mask"].values, dtype=bool)
        age = np.asarray(ds["input_age_since_latest_support_sols"].values, dtype=np.float64)
        nominal_age = np.asarray(ds["input_age_since_source_nominal_sols"].values, dtype=np.float64)
        expected_shape = (issue.size, lat.size, lon.size)
        for name, arr in (("input_valid_mask", mask), ("input_age_since_latest_support_sols", age), ("input_age_since_source_nominal_sols", nominal_age)):
            if arr.shape != expected_shape:
                raise ValueError(f"{path.name}: {name} shape {arr.shape} != {expected_shape}.")

        if np.any(mask & ~np.isfinite(age)):
            warnings.append("input mask contains cells with non-finite support age")
        if np.any(mask & (age < -TOL)):
            raise ValueError("negative input support age detected; causal availability check failed")
        if np.any((~mask) & np.isfinite(age)):
            warnings.append("finite input support ages exist outside input_valid_mask")

        all_cov = mean_median_coverage(mask, lat_w)
        finite_input = mask & np.isfinite(age)
        input_valid_samples = int(mask.sum())
        age_p50 = weighted_age_percentile(age, finite_input, lat_w, 50)
        age_p90 = weighted_age_percentile(age, finite_input, lat_w, 90)
        age_p95 = weighted_age_percentile(age, finite_input, lat_w, 95)
        age_p99 = weighted_age_percentile(age, finite_input, lat_w, 99)

        input_summary: dict[str, Any] = {
            "martian_year": year,
            "file": path.name,
            "issue_times": int(issue.size),
            "native_latitude_count": int(lat.size),
            "native_longitude_count": int(lon.size),
            "unbounded_carry_forward_mean_coverage_percent": all_cov[0],
            "unbounded_carry_forward_median_coverage_percent": all_cov[1],
            "input_valid_cell_time_samples": input_valid_samples,
            "support_age_area_weighted_p50_sols": age_p50,
            "support_age_area_weighted_p90_sols": age_p90,
            "support_age_area_weighted_p95_sols": age_p95,
            "support_age_area_weighted_p99_sols": age_p99,
            "input_negative_age_samples": int((mask & np.isfinite(age) & (age < -TOL)).sum()),
        }

        for cutoff in AGE_CUTOFFS:
            fresh = mask & np.isfinite(age) & (age >= -TOL) & (age <= cutoff + TOL)
            cov = mean_median_coverage(fresh, lat_w)
            stale_area_samples = mask & np.isfinite(age) & (age > cutoff + TOL)
            denom = float(np.sum(np.broadcast_to(lat_w[None, :, None], age.shape)[mask]))
            stale_pct = (
                100.0 * float(np.sum(np.broadcast_to(lat_w[None, :, None], age.shape)[stale_area_samples])) / denom
                if denom > 0 else float("nan")
            )
            input_summary[f"fresh_input_mean_coverage_age_le_{cutoff:g}_sols_percent"] = cov[0]
            input_summary[f"fresh_input_median_coverage_age_le_{cutoff:g}_sols_percent"] = cov[1]
            input_summary[f"share_of_carried_input_area_stale_gt_{cutoff:g}_sols_percent"] = stale_pct
            input_rows.append({
                "martian_year": year,
                "age_cutoff_sols": cutoff,
                "mean_fresh_area_coverage_percent": cov[0],
                "median_fresh_area_coverage_percent": cov[1],
                "minimum_fresh_area_coverage_percent": cov[2],
                "maximum_fresh_area_coverage_percent": cov[3],
                "share_of_carried_input_area_stale_percent": stale_pct,
            })

        # Input freshness distributions are useful for understanding the effect
        # of unbounded carry-forward. Calculate daily rows too.
        for i, t in enumerate(issue):
            row = {
                "martian_year": year,
                "issue_time": float(t),
                "carry_forward_coverage_percent": area_coverage(mask[i], lat_w),
                "median_support_age_sols": float(np.nanmedian(age[i][mask[i]])) if mask[i].any() else np.nan,
            }
            for cutoff in AGE_CUTOFFS:
                fm = mask[i] & np.isfinite(age[i]) & (age[i] <= cutoff + TOL) & (age[i] >= -TOL)
                row[f"fresh_coverage_age_le_{cutoff:g}_sols_percent"] = area_coverage(fm, lat_w)
            # Keep daily data in input_rows? Use a separate CSV by tagging row type.
            input_rows.append({"record_type": "daily", **row})

        # Future-label support audit for each requested horizon.
        for h in HORIZONS:
            vname = f"target_valid_mask_h{h}"
            twname = f"target_cdodtw_sols_h{h}"
            timename = f"target_nominal_time_h{h}"
            missing_target = [n for n in (vname, twname, timename) if n not in ds.variables]
            if missing_target:
                warnings.append(f"horizon +{h}: missing target fields {missing_target}")
                continue
            target_mask = np.asarray(ds[vname].values, dtype=bool)
            target_tw = np.asarray(ds[twname].values, dtype=np.float64)
            target_time = np.asarray(ds[timename].values, dtype=np.float64)
            if target_mask.shape != expected_shape or target_tw.shape != expected_shape or target_time.shape != (issue.size,):
                raise ValueError(f"{path.name}: target +{h} shapes are inconsistent.")

            # Assumes the target IWB window is centered on target nominal time.
            # A label is wholly future relative to issue time only when its
            # earliest contributing time is not before issue time.
            support_start = target_time[:, None, None] - 0.5 * target_tw
            future_only = (
                target_mask
                & np.isfinite(target_tw)
                & np.isfinite(support_start)
                & (support_start >= issue[:, None, None] - TOL)
            )
            target_cov = mean_median_coverage(target_mask, lat_w)
            future_cov = mean_median_coverage(future_only, lat_w)
            target_count = int(target_mask.sum())
            future_count = int(future_only.sum())
            future_pct = 100.0 * future_count / target_count if target_count else float("nan")
            tw_values = target_tw[target_mask & np.isfinite(target_tw)]
            row = {
                "martian_year": year,
                "horizon_sols": h,
                "target_valid_cell_time_samples": target_count,
                "target_mean_area_coverage_percent": target_cov[0],
                "target_median_area_coverage_percent": target_cov[1],
                "wholly_future_target_cell_time_samples": future_count,
                "wholly_future_share_of_target_samples_percent": future_pct,
                "wholly_future_target_mean_area_coverage_percent": future_cov[0],
                "wholly_future_target_median_area_coverage_percent": future_cov[1],
                "target_cdodtw_min_sols": float(np.min(tw_values)) if tw_values.size else np.nan,
                "target_cdodtw_median_sols": float(np.median(tw_values)) if tw_values.size else np.nan,
                "target_cdodtw_max_sols": float(np.max(tw_values)) if tw_values.size else np.nan,
                "target_temporal_support_assumption": "centered target IWB window; start = target nominal time - cdodtw/2",
            }
            target_rows.append(row)

        # Verify target nominal time alignment.
        for h in HORIZONS:
            timename = f"target_nominal_time_h{h}"
            if timename in ds:
                target_time = np.asarray(ds[timename].values, dtype=np.float64)
                expected = np.full(issue.shape, np.nan)
                if h < issue.size:
                    expected[:-h] = issue[h:]
                finite = np.isfinite(expected) & np.isfinite(target_time)
                if np.any(np.abs(expected[finite] - target_time[finite]) > 1e-5):
                    raise ValueError(f"{path.name}: target nominal time alignment mismatch for +{h} sol.")

    return input_summary, input_rows, target_rows, warnings


def main() -> int:
    args = parse_args()
    if not args.input_dir.exists():
        print(f"ERROR: input directory not found: {args.input_dir}", file=sys.stderr)
        return 2
    files = sorted(args.input_dir.glob("MY[0-9][0-9]_causal_daily.nc"))
    if not files:
        print(f"ERROR: no MYxx_causal_daily.nc files found in {args.input_dir}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    input_detail_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    failures: list[str] = []

    print("=" * 78)
    print("DUSTWATCH MARS — CAUSAL DATASET FRESHNESS & TARGET AUDIT")
    print("=" * 78)
    print(f"Input: {args.input_dir.resolve()}")
    print(f"Output: {args.output_dir.resolve()}")
    print("Freshness sensitivities: <=1, <=3, <=5 sols; no cutoff imposed on source files.")
    print("Target test: target IWB support start >= issue time.")
    print("Read-only: existing NetCDF outputs will not be modified.")

    for path in files:
        print(f"\nAuditing {path.name} ...")
        try:
            summary, input_rows, target, warnings = inspect_file(path)
            summary_rows.append(summary)
            input_detail_rows.extend(input_rows)
            target_rows.extend(target)
            for w in warnings:
                findings.append({"file": path.name, "severity": "WARNING", "finding": w})
            print(
                f"  carry-forward mean coverage: {summary['unbounded_carry_forward_mean_coverage_percent']:.2f}% | "
                f"fresh <=1 sol: {summary['fresh_input_mean_coverage_age_le_1_sols_percent']:.2f}% | "
                f"fresh <=3 sols: {summary['fresh_input_mean_coverage_age_le_3_sols_percent']:.2f}% | "
                f"fresh <=5 sols: {summary['fresh_input_mean_coverage_age_le_5_sols_percent']:.2f}%"
            )
            for r in target:
                print(
                    f"  +{r['horizon_sols']} target: wholly-future labels "
                    f"{r['wholly_future_share_of_target_samples_percent']:.2f}% | "
                    f"future-only mean coverage {r['wholly_future_target_mean_area_coverage_percent']:.2f}%"
                )
        except Exception as exc:
            failures.append(f"{path.name}: {type(exc).__name__}: {exc}")
            print(f"  ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(args.output_dir / "causal_input_freshness_summary.csv", index=False)
        pd.DataFrame(input_detail_rows).to_csv(args.output_dir / "causal_input_freshness_detail.csv", index=False)
        pd.DataFrame(target_rows).to_csv(args.output_dir / "causal_target_temporal_validity.csv", index=False)

    report = {
        "audited_files": len(files),
        "successful_files": len(summary_rows),
        "failures": failures,
        "findings": findings,
        "freshness_cutoffs_sols": list(AGE_CUTOFFS),
        "target_wholly_future_rule": "target_nominal_time - target_cdodtw_sols/2 >= issue_time",
        "limitations": [
            "Input snapshots use unbounded last-observation carry-forward; coverage without an age cutoff is historical availability, not fresh coverage.",
            "A target map may contain IWB observations before the forecast issue time; only labels passing the wholly-future temporal-support test qualify for that stricter target definition.",
            "The centered-window support assumption must be checked against source product methodology.",
            "This audit does not establish real-time downlink/processing availability.",
        ],
    }
    (args.output_dir / "causal_dataset_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "DUSTWATCH MARS — CAUSAL DATASET AUDIT",
        "=" * 78,
        f"Files discovered: {len(files)}",
        f"Files audited successfully: {len(summary_rows)}",
        f"Failures: {len(failures)}",
        "",
        "INPUT FRESHNESS SUMMARY (coverage is area-weighted over issue times)",
    ]
    if summary_rows:
        df = pd.DataFrame(summary_rows)
        show = [
            "martian_year",
            "unbounded_carry_forward_mean_coverage_percent",
            "fresh_input_mean_coverage_age_le_1_sols_percent",
            "fresh_input_mean_coverage_age_le_3_sols_percent",
            "fresh_input_mean_coverage_age_le_5_sols_percent",
            "support_age_area_weighted_p50_sols",
            "support_age_area_weighted_p90_sols",
        ]
        lines.extend(df[show].to_string(index=False).splitlines())
    lines.extend(["", "TARGET LABEL TEMPORAL VALIDITY"])
    if target_rows:
        tdf = pd.DataFrame(target_rows)
        show = [
            "martian_year", "horizon_sols",
            "target_mean_area_coverage_percent",
            "wholly_future_share_of_target_samples_percent",
            "wholly_future_target_mean_area_coverage_percent",
        ]
        lines.extend(tdf[show].to_string(index=False).splitlines())
    lines.extend(["", "FAILURES"])
    lines.extend(failures or ["None"])
    lines.extend(["", "FINDINGS"])
    lines.extend([f"{f['file']}: {f['finding']}" for f in findings] or ["None"])
    lines.extend([
        "",
        "INTERPRETATION",
        "- Unbounded carry-forward coverage must not be presented as fresh observation coverage.",
        "- Use freshness sensitivity results before selecting an input staleness policy.",
        "- Target labels whose support begins before issue time are not wholly-future labels under the centered-window assumption.",
        "- No model training is authorized by this audit alone.",
    ])
    (args.output_dir / "causal_dataset_audit_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print("CAUSAL DATASET AUDIT FINISHED")
    print("=" * 78)
    print(f"Successfully audited: {len(summary_rows)} / {len(files)}")
    print(f"Failures: {len(failures)}")
    print("Outputs:")
    for name in (
        "causal_input_freshness_summary.csv",
        "causal_input_freshness_detail.csv",
        "causal_target_temporal_validity.csv",
        "causal_dataset_audit.json",
        "causal_dataset_audit_report.txt",
    ):
        print(f"  {args.output_dir / name}")
    if failures:
        return 1
    print("\nSTATUS: diagnostics completed. Review freshness and future-only target coverage before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
