
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


FILE = Path("data/raw/griddedcdod_MY34_v2-5.nc")

REPORTS = Path("reports")
PROCESSED = Path("data/processed")

REPORTS.mkdir(exist_ok=True, parents=True)
PROCESSED.mkdir(exist_ok=True, parents=True)

TARGET_LS = [
    181, 186, 193, 197,
    208, 220, 240, 270
]


def main():

    print("=" * 70)
    print("DUSTWATCH MARS - MY34 STORM EVOLUTION")
    print("=" * 70)

    if not FILE.exists():
        raise FileNotFoundError(FILE.resolve())

    with xr.open_dataset(
        FILE,
        decode_times=False
    ) as ds:

        required = [
            "cdod610",
            "cdod610unc",
            "cdodrel",
            "cdodnum",
            "SOY",
            "Ls"
        ]

        missing = [
            v for v in required
            if v not in ds.variables
        ]

        if missing:
            raise ValueError(
                f"Missing variables: {missing}"
            )

        cdod = ds["cdod610"].values.astype(float)
        uncertainty = ds["cdod610unc"].values.astype(float)
        reliability = ds["cdodrel"].values.astype(float)
        count = ds["cdodnum"].values.astype(float)

        lat = ds["latitude"].values.astype(float)
        lon = ds["longitude"].values.astype(float)

        soy = ds["SOY"].values.astype(float)
        ls = ds["Ls"].values.astype(float)

        valid = (
            np.isfinite(cdod)
            & np.isfinite(count)
            & (count > 0)
        )

        if not valid.any():
            raise ValueError("No valid observations.")

        # ---------------------------------------
        # AREA-WEIGHTED DAILY MEAN AND COVERAGE
        # ---------------------------------------

        weights = np.cos(
            np.deg2rad(lat)
        ).reshape(1, -1, 1)

        observed_area = np.sum(
            np.where(valid, weights, 0.0),
            axis=(1, 2)
        )

        total_area = weights.sum() * len(lon)

        coverage = observed_area / total_area * 100

        daily_mean = np.divide(
            np.sum(
                np.where(
                    valid,
                    cdod * weights,
                    0.0
                ),
                axis=(1, 2)
            ),
            observed_area,
            out=np.full(len(soy), np.nan),
            where=observed_area > 0
        )

        # ---------------------------------------
        # SELECT EIGHT ACTUAL SOLS
        # ---------------------------------------

        print("\nSELECTED STORM OBSERVATIONS")
        print("-" * 70)

        selected = []

        for target in TARGET_LS:

            idx = int(
                np.nanargmin(np.abs(ls - target))
            )

            selected.append(idx)

            print(
                f"Target Ls {target:>3}° | "
                f"Actual Ls {ls[idx]:8.3f}° | "
                f"Sol {soy[idx]:6.0f} | "
                f"Coverage {coverage[idx]:6.2f}%"
            )

        # ---------------------------------------
        # EIGHT-PANEL GLOBAL DUST MAP
        # ---------------------------------------

        values = cdod[valid]

        vmax = float(
            np.nanpercentile(values, 99.5)
        )

        cmap = plt.get_cmap("inferno").copy()
        cmap.set_bad("#b8b8b8")

        fig, axes = plt.subplots(
            4, 2,
            figsize=(16, 18)
        )

        image = None

        for ax, idx, target in zip(
            axes.flat,
            selected,
            TARGET_LS
        ):

            day_map = np.where(
                valid[idx],
                cdod[idx],
                np.nan
            )

            image = ax.pcolormesh(
                lon,
                lat,
                day_map,
                cmap=cmap,
                shading="auto",
                vmin=0,
                vmax=vmax
            )

            ax.set_xlim(-180, 180)
            ax.set_ylim(-90, 90)

            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")

            ax.set_title(
                f"Target Ls {target}° | "
                f"Actual Ls {ls[idx]:.2f}° | "
                f"Sol {soy[idx]:.0f}"
            )

        fig.suptitle(
            "MARS MY34 - 2018 GLOBAL DUST STORM EVOLUTION\n"
            "Observed CDOD610 | 9.3 micron",
            fontsize=16
        )

        fig.colorbar(
            image,
            ax=axes.ravel().tolist(),
            label="CDOD610 (Pa/Pa)",
            shrink=0.8
        )

        fig.savefig(
            REPORTS / "my34_storm_evolution_maps.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        # ---------------------------------------
        # DAILY GLOBAL MEAN VS SOLAR LONGITUDE
        # ---------------------------------------

        fig, ax = plt.subplots(figsize=(15, 6))

        ax.plot(
            ls,
            daily_mean,
            linewidth=1.3,
            label="Area-weighted mean CDOD610"
        )

        peak = int(np.nanargmax(daily_mean))

        ax.scatter(
            ls[peak],
            daily_mean[peak],
            s=65,
            label="Maximum observed daily mean"
        )

        ax.axvspan(
            185.2,
            270,
            alpha=0.10,
            label="Broad MY34 global dust-event interval"
        )

        for boundary in [185.2, 193, 197, 208, 270]:
            ax.axvline(
                boundary,
                linestyle="--",
                alpha=0.35
            )

        ax.set_xlabel("Solar longitude Ls (degrees)")
        ax.set_ylabel("CDOD610 (Pa/Pa)")

        ax.set_title(
            "MY34 - MARTIAN DUST STORM PROGRESSION"
        )

        ax.set_xlim(0, 360)
        ax.grid(alpha=0.3)
        ax.legend()

        plt.tight_layout()

        fig.savefig(
            REPORTS / "my34_storm_timeline.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        # ---------------------------------------
        # QUALITY AND UNCERTAINTY ANALYSIS
        # ---------------------------------------

        median_uncertainty = []
        median_reliability = []

        for i in range(len(soy)):

            day_mask = (
                valid[i]
                & np.isfinite(uncertainty[i])
                & np.isfinite(reliability[i])
            )

            u = uncertainty[i][day_mask]
            r = reliability[i][day_mask]

            median_uncertainty.append(
                np.median(u) if u.size else np.nan
            )

            median_reliability.append(
                np.median(r) if r.size else np.nan
            )

        median_uncertainty = np.array(
            median_uncertainty
        )

        median_reliability = np.array(
            median_reliability
        )

        summary = pd.DataFrame({
            "sol": soy,
            "solar_longitude": ls,
            "global_mean_cdod610": daily_mean,
            "coverage_percent": coverage,
            "median_cdod610_uncertainty":
                median_uncertainty,
            "median_cdod_reliability":
                median_reliability
        })

        summary.to_csv(
            PROCESSED / "my34_storm_diagnostics.csv",
            index=False
        )

        # ---------------------------------------
        # QUALITY PLOTS
        # ---------------------------------------

        fig, axes = plt.subplots(
            2, 1,
            figsize=(14, 9)
        )

        axes[0].plot(
            soy,
            median_uncertainty
        )

        axes[0].set_title(
            "Daily Median CDOD610 Uncertainty"
        )

        axes[0].set_ylabel("Pa/Pa")
        axes[0].grid(alpha=0.3)

        axes[1].plot(
            soy,
            median_reliability
        )

        axes[1].set_title(
            "Daily Median CDOD Reliability"
        )

        axes[1].set_xlabel("Martian Sol")
        axes[1].grid(alpha=0.3)

        plt.tight_layout()

        fig.savefig(
            REPORTS / "my34_data_quality.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        # ---------------------------------------
        # FINAL RESULTS
        # ---------------------------------------

        print("\n" + "=" * 70)
        print("STORM EVOLUTION ANALYSIS COMPLETED")
        print("=" * 70)

        print("\nGENERATED FILES:")

        print(
            REPORTS / "my34_storm_evolution_maps.png"
        )

        print(
            REPORTS / "my34_storm_timeline.png"
        )

        print(
            REPORTS / "my34_data_quality.png"
        )

        print(
            PROCESSED / "my34_storm_diagnostics.csv"
        )

        print("\nPeak mean:")
        print("Sol:", soy[peak])
        print("Ls:", ls[peak])
        print("CDOD610:", daily_mean[peak])


if __name__ == "__main__":
    main()
