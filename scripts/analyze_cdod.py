
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# --------------------------------------------------
# DUSTWATCH MARS - MY34 SCIENTIFIC DATA ANALYSIS
# Primary target: cdod610
# --------------------------------------------------

INPUT_FILE = Path(
    "data/raw/griddedcdod_MY34_v2-5.nc"
)

OUTPUT_DATA = Path("data/processed")
OUTPUT_REPORTS = Path("reports")

OUTPUT_DATA.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORTS.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 70)
    print("DUSTWATCH MARS - MY34 CDOD ANALYSIS")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE.resolve()}"
        )

    with xr.open_dataset(
        INPUT_FILE,
        decode_times=False
    ) as ds:

        required = [
            "cdod610",
            "cdodnum",
            "SOY",
            "Ls",
            "latitude",
            "longitude"
        ]

        missing = [
            name for name in required
            if name not in ds.variables
        ]

        if missing:
            raise ValueError(
                f"Missing required variables: {missing}"
            )

        # ------------------------------------------
        # 1. READ SCIENTIFIC VARIABLES
        # ------------------------------------------

        cdod = ds["cdod610"].values.astype(float)
        count = ds["cdodnum"].values.astype(float)

        lat = ds["latitude"].values.astype(float)
        lon = ds["longitude"].values.astype(float)

        soy = ds["SOY"].values.astype(float)
        solar_longitude = ds["Ls"].values.astype(float)

        print("\nDATASET INFORMATION")
        print("-" * 70)

        print("Dataset: MY34")
        print("Target variable: cdod610")
        print("Units:", ds["cdod610"].attrs.get("units"))
        print("Shape:", cdod.shape)
        print("Latitude points:", len(lat))
        print("Longitude points:", len(lon))
        print("Martian sols:", len(soy))

        # ------------------------------------------
        # 2. VALID OBSERVATION MASK
        # ------------------------------------------

        # Retain grid cells with actual observations.
        # No arbitrary reliability threshold is applied yet.

        valid = (
            np.isfinite(cdod)
            & np.isfinite(count)
            & (count > 0)
        )

        valid_values = cdod[valid]

        if valid_values.size == 0:
            raise ValueError(
                "No valid CDOD observations found."
            )

        print("\nOBSERVATION QUALITY")
        print("-" * 70)

        print("Total grid values:", cdod.size)
        print("Valid grid values:", valid.sum())
        print("Missing/invalid values:", (~valid).sum())

        print(
            "Overall valid CDOD minimum:",
            np.min(valid_values)
        )

        print(
            "Overall valid CDOD median:",
            np.median(valid_values)
        )

        print(
            "Overall valid CDOD maximum:",
            np.max(valid_values)
        )

        # ------------------------------------------
        # 3. LATITUDE AREA WEIGHTING
        # ------------------------------------------

        # Grid-cell area is approximately proportional
        # to cos(latitude) for a regular lat/lon grid.

        area_weights = np.cos(
            np.deg2rad(lat)
        ).reshape(1, -1, 1)

        weighted_sum = np.sum(
            np.where(
                valid,
                cdod * area_weights,
                0.0
            ),
            axis=(1, 2)
        )

        valid_area = np.sum(
            np.where(
                valid,
                area_weights,
                0.0
            ),
            axis=(1, 2)
        )

        total_area = (
            area_weights.sum() * len(lon)
        )

        daily_mean = np.divide(
            weighted_sum,
            valid_area,
            out=np.full(len(soy), np.nan),
            where=valid_area > 0
        )

        coverage = (
            valid_area / total_area
        ) * 100.0

        valid_cells = valid.sum(axis=(1, 2))

        # ------------------------------------------
        # 4. DAILY STATISTICS
        # ------------------------------------------

        daily_median = np.full(len(soy), np.nan)
        daily_maximum = np.full(len(soy), np.nan)

        for i in range(len(soy)):

            day_values = cdod[i][valid[i]]

            if day_values.size > 0:
                daily_median[i] = np.median(
                    day_values
                )

                daily_maximum[i] = np.max(
                    day_values
                )

        summary = pd.DataFrame({
            "sol": soy.astype(int),
            "solar_longitude_deg": solar_longitude,
            "area_weighted_mean_cdod610": daily_mean,
            "median_cdod610": daily_median,
            "maximum_cdod610": daily_maximum,
            "valid_grid_cells": valid_cells,
            "area_weighted_coverage_percent": coverage
        })

        csv_path = (
            OUTPUT_DATA / "my34_daily_cdod_summary.csv"
        )

        summary.to_csv(csv_path, index=False)

        print("\nDAILY ANALYSIS")
        print("-" * 70)

        print("CSV saved:", csv_path)

        # ------------------------------------------
        # 5. FIND HIGHEST OBSERVED GLOBAL MEAN
        # ------------------------------------------

        if not np.isfinite(daily_mean).any():
            raise ValueError(
                "No daily mean could be calculated."
            )

        peak_index = int(
            np.nanargmax(daily_mean)
        )

        peak_sol = soy[peak_index]
        peak_ls = solar_longitude[peak_index]
        peak_mean = daily_mean[peak_index]

        peak_map = np.where(
            valid[peak_index],
            cdod[peak_index],
            np.nan
        )

        print("\nHIGHEST OBSERVED AREA-WEIGHTED MEAN")
        print("-" * 70)

        print("Sol:", peak_sol)
        print("Solar longitude:", peak_ls)
        print("Mean CDOD610:", peak_mean)
        print("Coverage (%):", coverage[peak_index])

        # ------------------------------------------
        # 6. GLOBAL MARTIAN DUST MAP
        # ------------------------------------------

        vmax = float(
            np.nanpercentile(valid_values, 99)
        )

        if not np.isfinite(vmax) or vmax <= 0:
            vmax = float(np.max(valid_values))

        fig, ax = plt.subplots(figsize=(15, 7))

        mesh = ax.pcolormesh(
            lon,
            lat,
            peak_map,
            shading="auto",
            cmap="inferno",
            vmin=0,
            vmax=vmax
        )

        fig.colorbar(
            mesh,
            ax=ax,
            label="CDOD610 (Pa/Pa)"
        )

        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)

        ax.set_xlabel("Longitude (degrees)")
        ax.set_ylabel("Latitude (degrees)")

        ax.set_title(
            "MARS MY34 - OBSERVED DUST OPTICAL DEPTH\n"
            f"Sol {peak_sol:.0f} | "
            f"Ls {peak_ls:.2f} degrees"
        )

        ax.grid(
            True,
            alpha=0.25
        )

        ax.text(
            0.01,
            0.02,
            "Blank areas = no valid observation",
            transform=ax.transAxes,
            color="white",
            fontsize=9
        )

        plt.tight_layout()

        map_path = (
            OUTPUT_REPORTS /
            "my34_peak_observed_cdod610_map.png"
        )

        plt.savefig(
            map_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        print("\nDust map saved:", map_path)

        # ------------------------------------------
        # 7. GLOBAL DUST TIME SERIES
        # ------------------------------------------

        fig, ax = plt.subplots(figsize=(14, 6))

        ax.plot(
            soy,
            daily_mean,
            linewidth=1.2,
            label="Area-weighted mean CDOD610"
        )

        ax.scatter(
            peak_sol,
            peak_mean,
            s=50,
            label="Maximum observed daily mean"
        )

        ax.set_xlabel("Martian Sol of Year")
        ax.set_ylabel("CDOD610 (Pa/Pa)")

        ax.set_title(
            "MY34 - GLOBAL AREA-WEIGHTED DUST OPACITY"
        )

        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()

        timeseries_path = (
            OUTPUT_REPORTS /
            "my34_cdod610_global_mean.png"
        )

        plt.savefig(
            timeseries_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        print(
            "Time series saved:",
            timeseries_path
        )

        # ------------------------------------------
        # 8. OBSERVATION COVERAGE GRAPH
        # ------------------------------------------

        fig, ax = plt.subplots(figsize=(14, 5))

        ax.plot(
            soy,
            coverage,
            linewidth=1.1
        )

        ax.set_xlabel("Martian Sol of Year")

        ax.set_ylabel(
            "Area-weighted observed coverage (%)"
        )

        ax.set_title(
            "MY34 - DAILY OBSERVATION COVERAGE"
        )

        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)

        plt.tight_layout()

        coverage_path = (
            OUTPUT_REPORTS /
            "my34_observation_coverage.png"
        )

        plt.savefig(
            coverage_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        # ------------------------------------------
        # 9. FINAL SUMMARY
        # ------------------------------------------

        print("\n" + "=" * 70)
        print("ANALYSIS COMPLETED SUCCESSFULLY")
        print("=" * 70)

        print("\nGENERATED FILES")

        print(csv_path)
        print(map_path)
        print(timeseries_path)
        print(coverage_path)

        print("\nNEXT SCIENTIFIC STEP:")
        print(
            "Study spatial dust evolution and "
            "observation coverage before ML training."
        )


if __name__ == "__main__":
    main()
