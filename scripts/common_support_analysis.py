
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# ==========================================================
# DUSTWATCH MARS
# MY34 COMMON SPATIAL SUPPORT ANALYSIS
# Target: cdod610 (Pa/Pa)
# ==========================================================

FILE = Path("data/raw/griddedcdod_MY34_v2-5.nc")

REPORTS = Path("reports")
PROCESSED = Path("data/processed")

REPORTS.mkdir(exist_ok=True, parents=True)
PROCESSED.mkdir(exist_ok=True, parents=True)

TARGET_LS = [181, 186, 193, 197, 208, 220, 240, 270]


def weighted_mean(values, mask, weights):
    """Area-weighted mean over valid grid cells."""

    effective_weights = np.where(mask, weights, 0.0)

    denominator = effective_weights.sum()

    if denominator <= 0:
        return np.nan

    numerator = np.sum(
        np.where(mask, values * weights, 0.0)
    )

    return float(numerator / denominator)


def main():

    print("=" * 72)
    print("DUSTWATCH MARS - COMMON SUPPORT ANALYSIS")
    print("=" * 72)

    if not FILE.exists():
        raise FileNotFoundError(FILE.resolve())

    with xr.open_dataset(
        FILE,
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
                f"Missing variables: {missing}"
            )

        # Load primary scientific variables.

        cdod = ds["cdod610"].values.astype(float)
        count = ds["cdodnum"].values.astype(float)

        lat = ds["latitude"].values.astype(float)
        lon = ds["longitude"].values.astype(float)

        soy = ds["SOY"].values.astype(float)
        ls = ds["Ls"].values.astype(float)

        # A grid point is valid when it has
        # a finite CDOD value and at least one observation.

        valid = (
            np.isfinite(cdod)
            & np.isfinite(count)
            & (count > 0)
        )

        # Latitude correction for grid-cell area.
        # Longitude cells have equal spacing.

        weights = np.cos(
            np.deg2rad(lat)
        ).reshape(-1, 1)

        total_weight = weights.sum() * len(lon)

        # Find the nearest actual observation
        # to each requested solar longitude.

        indices = []

        for target in TARGET_LS:

            idx = int(
                np.nanargmin(np.abs(ls - target))
            )

            indices.append(idx)

        selected_valid = valid[indices]
        selected_cdod = cdod[indices]

        # --------------------------------------------------
        # 1. COMMON SPATIAL SUPPORT
        # --------------------------------------------------

        # Keep only cells with observations at ALL
        # eight selected time points.

        common_mask = np.all(
            selected_valid,
            axis=0
        )

        common_weight = np.where(
            common_mask,
            weights,
            0.0
        ).sum()

        common_coverage = (
            common_weight / total_weight
        ) * 100.0

        print("\nCOMMON SPATIAL SUPPORT")
        print("-" * 72)

        print(
            "Grid cells available at all eight dates:",
            int(common_mask.sum())
        )

        print(
            "Total spatial grid cells:",
            common_mask.size
        )

        print(
            f"Common area-weighted coverage: "
            f"{common_coverage:.2f}%"
        )

        if common_weight <= 0:
            raise ValueError(
                "No common valid spatial support exists."
            )

        # --------------------------------------------------
        # 2. COMPARE DAILY MEANS
        # --------------------------------------------------

        rows = []

        print("\nDAILY MEAN COMPARISON")
        print("-" * 72)

        for i, idx in enumerate(indices):

            observed_mask = valid[idx]
            day_values = cdod[idx]

            observed_mean = weighted_mean(
                day_values,
                observed_mask,
                weights
            )

            common_mean = weighted_mean(
                day_values,
                common_mask,
                weights
            )

            coverage = (
                np.sum(
                    np.where(
                        observed_mask,
                        weights,
                        0.0
                    )
                ) / total_weight
            ) * 100.0

            median = float(
                np.median(
                    day_values[observed_mask]
                )
            )

            rows.append({
                "target_ls_deg": TARGET_LS[i],
                "actual_ls_deg": ls[idx],
                "sol": soy[idx],
                "observed_coverage_percent": coverage,
                "observed_support_mean_cdod610":
                    observed_mean,
                "common_support_mean_cdod610":
                    common_mean,
                "grid_cell_median_cdod610": median,
                "common_valid_cells":
                    int(common_mask.sum())
            })

            print(
                f"Ls {TARGET_LS[i]:3d} | "
                f"Sol {soy[idx]:6.0f} | "
                f"Coverage {coverage:6.2f}% | "
                f"Observed mean {observed_mean:.5f} | "
                f"Common mean {common_mean:.5f}"
            )

        summary = pd.DataFrame(rows)

        summary.to_csv(
            PROCESSED / "my34_common_support_summary.csv",
            index=False
        )

        # --------------------------------------------------
        # 3. CHANGE FROM FIRST SNAPSHOT
        # --------------------------------------------------

        # The first snapshot is a reference observation,
        # NOT an assumed dust-free or pre-storm state.

        reference_idx = indices[0]
        reference_map = cdod[reference_idx]

        reference_mask = valid[reference_idx]

        change_rows = []
        difference_maps = []

        print("\nCHANGE RELATIVE TO REFERENCE OBSERVATION")
        print("-" * 72)

        for i, idx in enumerate(indices):

            pair_mask = (
                reference_mask
                & valid[idx]
            )

            pair_coverage = (
                np.sum(
                    np.where(
                        pair_mask,
                        weights,
                        0.0
                    )
                ) / total_weight
            ) * 100.0

            difference = (
                cdod[idx] - reference_map
            )

            difference = np.where(
                pair_mask,
                difference,
                np.nan
            )

            delta_mean = weighted_mean(
                difference,
                pair_mask,
                weights
            )

            delta_median = float(
                np.nanmedian(difference)
            )

            difference_maps.append(difference)

            change_rows.append({
                "target_ls_deg": TARGET_LS[i],
                "actual_ls_deg": ls[idx],
                "sol": soy[idx],
                "pairwise_overlap_percent":
                    pair_coverage,
                "mean_cdod610_change": delta_mean,
                "median_cdod610_change": delta_median
            })

            print(
                f"Ls {TARGET_LS[i]:3d} | "
                f"Sol {soy[idx]:6.0f} | "
                f"Overlap {pair_coverage:6.2f}% | "
                f"Mean change {delta_mean:+.5f}"
            )

        pd.DataFrame(change_rows).to_csv(
            PROCESSED / "my34_reference_changes.csv",
            index=False
        )

        # --------------------------------------------------
        # 4. SPATIAL CHANGE MAPS
        # --------------------------------------------------

        finite_differences = np.concatenate([
            m[np.isfinite(m)]
            for m in difference_maps
            if np.isfinite(m).any()
        ])

        limit = float(
            np.nanpercentile(
                np.abs(finite_differences),
                98
            )
        )

        if not np.isfinite(limit) or limit == 0:
            limit = 0.1

        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#b8b8b8")

        fig, axes = plt.subplots(
            4, 2,
            figsize=(16, 18)
        )

        image = None

        for i, ax in enumerate(axes.flat):

            idx = indices[i]

            image = ax.pcolormesh(
                lon,
                lat,
                difference_maps[i],
                cmap=cmap,
                shading="auto",
                vmin=-limit,
                vmax=limit
            )

            ax.set_xlim(-180, 180)
            ax.set_ylim(-90, 90)

            ax.set_xlabel("Longitude (degrees)")
            ax.set_ylabel("Latitude (degrees)")

            ax.set_title(
                f"Ls {ls[idx]:.2f}° | "
                f"Sol {soy[idx]:.0f}"
            )

        fig.suptitle(
            "MY34 - CHANGE IN CDOD610 FROM REFERENCE\n"
            "Reference: first selected observation, "
            "Ls 180.947°"
        )

        fig.colorbar(
            image,
            ax=axes.ravel().tolist(),
            label="Change in CDOD610 (Pa/Pa)",
            shrink=0.8
        )

        fig.savefig(
            REPORTS / "my34_common_support_changes.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        # --------------------------------------------------
        # 5. COMMON-SUPPORT TIME SERIES
        # --------------------------------------------------

        fig, ax = plt.subplots(figsize=(13, 6))

        ax.plot(
            summary["actual_ls_deg"],
            summary["observed_support_mean_cdod610"],
            marker="o",
            label="Available-observation mean"
        )

        ax.plot(
            summary["actual_ls_deg"],
            summary["common_support_mean_cdod610"],
            marker="s",
            label="Common-support mean"
        )

        ax.set_xlabel("Solar longitude Ls (degrees)")
        ax.set_ylabel("CDOD610 (Pa/Pa)")

        ax.set_title(
            "MY34 - EFFECT OF SPATIAL OBSERVATION COVERAGE"
        )

        ax.grid(alpha=0.3)
        ax.legend()

        plt.tight_layout()

        fig.savefig(
            REPORTS / "my34_common_support_comparison.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        # --------------------------------------------------
        # 6. FINAL REPORT
        # --------------------------------------------------

        print("\n" + "=" * 72)
        print("COMMON SUPPORT ANALYSIS COMPLETED")
        print("=" * 72)

        print("\nCOMMON COVERAGE:")
        print(f"{common_coverage:.2f}%")

        print("\nGENERATED FILES:")

        print(
            "data/processed/my34_common_support_summary.csv"
        )

        print(
            "data/processed/my34_reference_changes.csv"
        )

        print(
            "reports/my34_common_support_changes.png"
        )

        print(
            "reports/my34_common_support_comparison.png"
        )

        print("\nInterpretation:")
        print(
            "Common-support comparisons use the same grid "
            "cells at all eight selected dates."
        )

        print(
            "The results remain observation-dependent "
            "and are not yet storm classifications."
        )


if __name__ == "__main__":
    main()
