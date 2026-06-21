from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from urban_shade.location import load_location_config  # noqa: E402
from urban_shade.thermal_response import load_thermal_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the module_a5 3D ray tracer for configurable 2019 cities."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "thermal_dose_response.yaml",
    )
    parser.add_argument(
        "--city-ids",
        nargs="*",
        type=int,
        help="Optional CityID3280 subset; defaults to all configured cities.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute existing city NetCDF files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_thermal_config(args.config)
    cities = [
        load_location_config(path)
        for path in config.city_config_paths
    ]
    configured_ids = [city.city_id for city in cities]
    city_ids = args.city_ids or configured_ids
    unknown = sorted(set(city_ids) - set(configured_ids))
    if unknown:
        raise ValueError(
            "Requested CityID3280 values are not registered in the thermal "
            f"configuration: {unknown}"
        )
    if not config.module_a_source_directory.exists():
        raise FileNotFoundError(
            f"Module A source directory not found: "
            f"{config.module_a_source_directory}"
        )
    sys.path.insert(0, str(config.module_a_source_directory))
    from batch_runner import BatchConfig, run_batch

    representative = cities[0]
    config.daily_shade_directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CONDA_PREFIX", str(Path(sys.prefix)))
    for key, relative in {
        "GDAL_DATA": ("Library", "share", "gdal"),
        "PROJ_LIB": ("Library", "share", "proj"),
    }.items():
        candidate = Path(sys.prefix).joinpath(*relative)
        if candidate.exists():
            os.environ.setdefault(key, str(candidate))

    batch = BatchConfig(
        city_shp_path=str(representative.paths.city_shapefile),
        lai_tif_path=str(representative.paths.lai_annual),
        vh_tif_path=str(representative.paths.vegetation_height),
        height_tif_path=str(representative.paths.building_height),
        ghsl_built_path=str(representative.paths.ghsl_built_surface),
        ssr_nc_path=str(representative.paths.era5_ssrd),
        fdir_csv_path=str(representative.paths.fdir_csv),
        dem_tif_path=str(representative.paths.dem),
        output_folder=str(config.daily_shade_directory),
        year=config.year,
        voxel_dxy_m=config.daily_shade_voxel_dxy_m,
        voxel_dz_m=config.daily_shade_voxel_dz_m,
        output_res_deg=config.daily_shade_output_resolution_deg,
        city_ids=list(city_ids),
        overwrite=bool(args.overwrite),
        audit_vh_sample=False,
    )
    print("Configured CityID3280:", city_ids)
    print("Daily shade output:", config.daily_shade_directory)
    summary = run_batch(batch)
    print("Module A summary:", summary)
    if int(summary.get("failed", 0)) > 0:
        raise RuntimeError(
            "One or more Module A city runs failed. Inspect "
            f"{config.daily_shade_directory / '_failures.csv'}"
        )


if __name__ == "__main__":
    main()
