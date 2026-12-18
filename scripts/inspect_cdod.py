
from pathlib import Path
import xarray as xr

FILE = Path("data/raw/griddedcdod_MY34_v2-5.nc")


def main():
    if not FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {FILE.resolve()}"
        )

    print("=" * 70)
    print("DUSTWATCH MARS - CDOD DATA INSPECTOR")
    print("=" * 70)

    print(f"\nDataset: {FILE.resolve()}")
    print(f"File size: {FILE.stat().st_size / (1024 * 1024):.2f} MB")

    with xr.open_dataset(FILE, decode_times=False) as ds:

        print("\n" + "=" * 70)
        print("GLOBAL ATTRIBUTES")
        print("=" * 70)

        for key, value in ds.attrs.items():
            print(f"{key}: {value}")

        print("\n" + "=" * 70)
        print("DIMENSIONS")
        print("=" * 70)

        for name, size in ds.sizes.items():
            print(f"{name}: {size}")

        print("\n" + "=" * 70)
        print("DATA VARIABLES")
        print("=" * 70)

        for name, var in ds.data_vars.items():
            print(f"\nVariable: {name}")
            print(f"Dimensions: {var.dims}")
            print(f"Shape: {var.shape}")
            print(f"Data type: {var.dtype}")
            print(f"Attributes: {var.attrs}")

        print("\n" + "=" * 70)
        print("COORDINATES")
        print("=" * 70)

        for name, coord in ds.coords.items():
            print(f"\nCoordinate: {name}")
            print(f"Shape: {coord.shape}")
            print(f"Values (first 10): {coord.values.ravel()[:10]}")
            print(f"Attributes: {coord.attrs}")

        print("\n" + "=" * 70)
        print("INSPECTION COMPLETED")
        print("=" * 70)


if __name__ == "__main__":
    main()
