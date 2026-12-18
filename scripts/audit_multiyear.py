
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

FILES = [
    "griddedcdod_MY25_v2-0.nc",
    "griddedcdod_MY28_v2-0.nc",
    "griddedcdod_MY34_v2-5.nc",
]


def spacing(values):
    values = np.asarray(values, dtype=float)

    if len(values) < 2:
        return np.nan

    return float(np.nanmedian(np.abs(np.diff(values))))


def main():

    print("=" * 75)
    print("DUSTWATCH MARS - MULTIYEAR DATA AUDIT")
    print("=" * 75)

    inventory = []

    for filename in FILES:

        path = DATA_DIR / filename

        print("\n" + "=" * 75)
        print(f"FILE: {filename}")
        print("=" * 75)

        if not path.exists():

            print("STATUS: FILE NOT FOUND")
            continue

        with xr.open_dataset(
            path,
            decode_times=False
        ) as ds:

            print("\nGLOBAL METADATA")

            print("Title:", ds.attrs.get("title"))
            print("Version:", ds.attrs.get("version"))
            print("Creation date:", ds.attrs.get("creation_date"))

            print("\nDIMENSIONS")

            for name, size in ds.sizes.items():
                print(f"{name}: {size}")

            print("\nCDOD VARIABLES")

            cdod_variables = [
                name for name in ds.data_vars
                if "cdod" in name.lower()
            ]

            for name in cdod_variables:

                var = ds[name]

                print(f"\n{name}")
                print("Dimensions:", var.dims)
                print("Shape:", var.shape)
                print("Units:", var.attrs.get("units"))
                print(
                    "Description:",
                    var.attrs.get("long_name")
                )

            if "latitude" not in ds.coords:
                print("WARNING: latitude coordinate missing")
                continue

            if "longitude" not in ds.coords:
                print("WARNING: longitude coordinate missing")
                continue

            latitude = ds["latitude"].values
            longitude = ds["longitude"].values

            print("\nGRID INFORMATION")

            print("Latitude count:", len(latitude))
            print("Longitude count:", len(longitude))

            print(
                "Latitude spacing:",
                spacing(latitude),
                "degrees"
            )

            print(
                "Longitude spacing:",
                spacing(longitude),
                "degrees"
            )

            print(
                "Latitude range:",
                float(np.min(latitude)),
                "to",
                float(np.max(latitude))
            )

            print(
                "Longitude range:",
                float(np.min(longitude)),
                "to",
                float(np.max(longitude))
            )

            print("\nTIME INFORMATION")

            if "SOY" in ds.variables:

                soy = ds["SOY"].values

                print("Sols:", len(soy))
                print("First SOY:", float(soy[0]))
                print("Last SOY:", float(soy[-1]))

            if "Ls" in ds.variables:

                ls = ds["Ls"].values

                print("First Ls:", float(ls[0]))
                print("Last Ls:", float(ls[-1]))

            inventory.append({

                "filename": filename,

                "version": ds.attrs.get(
                    "version", "unknown"
                ),

                "file_size_mb": round(
                    path.stat().st_size / (1024 * 1024),
                    2
                ),

                "time_steps": ds.sizes.get("Time", 0),

                "latitude_count": len(latitude),

                "longitude_count": len(longitude),

                "latitude_spacing_deg": spacing(latitude),

                "longitude_spacing_deg": spacing(longitude),

                "has_cdod610": "cdod610" in ds.variables,

                "cdod610_units": (
                    ds["cdod610"].attrs.get("units")
                    if "cdod610" in ds.variables
                    else None
                ),

                "cdod_variables": ", ".join(
                    cdod_variables
                )
            })

    if inventory:

        report = pd.DataFrame(inventory)

        output = OUTPUT_DIR / "multiyear_data_inventory.csv"

        report.to_csv(
            output,
            index=False
        )

        print("\n" + "=" * 75)
        print("MULTIYEAR INVENTORY")
        print("=" * 75)

        print(report.to_string(index=False))

        print("\nSaved:", output)

    else:

        print("\nNo datasets were successfully inspected.")


if __name__ == "__main__":
    main()
