from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from urban_shade.lidar_validation import (
    PhoenixLidarPaths,
    prepare_validation_inputs,
    recompute_lidar_reference,
    run_matched_original_model,
    save_validation_outputs,
)
from urban_shade.location import load_location_config


DEFAULT_LOGS = Path(
    os.environ.get("PHOENIX_LIDAR_LOGS", "data/raw/phoenix_lidar/logs")
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate Phoenix Bayer downscaling against matched "
            "point-cloud shadow calculations."
        )
    )
    parser.add_argument("--logs", type=Path, default=DEFAULT_LOGS)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "phoenix_lidar_validation",
    )
    parser.add_argument(
        "--resolutions",
        type=float,
        nargs="+",
        default=(5.0, 25.0, 50.0, 100.0),
    )
    parser.add_argument("--halo-m", type=float, default=1500.0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--recompute-lidar",
        action="store_true",
        help="Rebuild the optically consistent 2 m point-cloud reference.",
    )
    parser.add_argument(
        "--lidar-buffer-m",
        type=float,
        default=240.0,
    )
    parser.add_argument(
        "--lidar-lai-support-m",
        type=float,
        default=20.0,
    )
    parser.add_argument(
        "--lidar-vertical-m",
        type=float,
        default=2.0,
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    cupy_prefix = os.environ.get("CUPY_ENV_PREFIX") or os.environ.get("CONDA_PREFIX")
    if cupy_prefix:
        os.environ.setdefault("CONDA_PREFIX", cupy_prefix)
    location = load_location_config(PROJECT_ROOT / "configs" / "phoenix.yaml")
    lidar_paths = PhoenixLidarPaths(arguments.logs)
    optical_lidar_path = (
        arguments.output / "phoenix_lidar_optical_reference.csv"
    )
    if arguments.recompute_lidar:
        preliminary_samples, preliminary_records, _ = (
            prepare_validation_inputs(
                lidar_paths,
                model_fields_path=(
                    PROJECT_ROOT
                    / "results"
                    / "phoenix"
                    / "phoenix_full_100m_fields.npz"
                ),
            )
        )

        def lidar_progress(index: int, total: int, file_name: str) -> None:
            print(
                f"[LiDAR {index:02d}/{total:02d}] {file_name}",
                flush=True,
            )

        recompute_lidar_reference(
            preliminary_samples,
            preliminary_records,
            output_path=optical_lidar_path,
            cache_directory=arguments.output / "height_grid_cache",
            buffer_m=arguments.lidar_buffer_m,
            vertical_resolution_m=arguments.lidar_vertical_m,
            lai_support_resolution_m=arguments.lidar_lai_support_m,
            progress=lidar_progress,
        )
    lidar_reference = (
        optical_lidar_path
        if optical_lidar_path.exists()
        else (
            arguments.output / "phoenix_lidar_corrected_reference.csv"
            if (
                arguments.output
                / "phoenix_lidar_corrected_reference.csv"
            ).exists()
            else lidar_paths.lidar_shade
        )
    )
    samples, point_cloud, audit = prepare_validation_inputs(
        lidar_paths,
        model_fields_path=(
            PROJECT_ROOT
            / "results"
            / "phoenix"
            / "phoenix_full_100m_fields.npz"
        ),
        lidar_shade_path=lidar_reference,
    )

    def progress(index: int, total: int, file_name: str) -> None:
        print(f"[{index:02d}/{total:02d}] {file_name}", flush=True)

    paired = run_matched_original_model(
        point_cloud,
        location,
        resolutions_m=arguments.resolutions,
        halo_m=arguments.halo_m,
        progress=progress,
    )
    audit.update(
        {
            "model_resolutions_m": list(arguments.resolutions),
            "model_context_halo_m": arguments.halo_m,
            "model_year": 2019,
            "lidar_year": 2020,
            "point_cloud_grid_resolution_m": 2.0,
            "point_cloud_context_buffer_m": (
                arguments.lidar_buffer_m
                if optical_lidar_path.exists()
                else 100.0
            ),
            "point_cloud_reference": lidar_reference.name,
            "building_self_footprint_removed": (
                optical_lidar_path.exists()
            ),
            "lidar_lai_source": (
                "LiDAR pulse gap fraction, independent of model MODIS LAI"
            ),
            "lidar_lai_support_resolution_m": (
                arguments.lidar_lai_support_m
            ),
            "lidar_vertical_resolution_m": arguments.lidar_vertical_m,
            "lidar_optical_extinction_coefficient": 0.5,
            "lidar_optical_clumping_index": 0.9,
            "lidar_optical_crown_fraction": 0.7,
            "primary_city_coverage_threshold": 0.95,
            "primary_solar_elevation_threshold_deg": 35.0,
            "primary_endpoint": (
                "LiDAR optical combined blocked fraction versus model "
                "combined blocked fraction"
            ),
            "secondary_endpoint": (
                "LiDAR building and vegetation optical components versus "
                "matched model components"
            ),
        }
    )
    paths = save_validation_outputs(
        arguments.output,
        samples=samples,
        paired=paired,
        audit=audit,
        bootstrap_repetitions=arguments.bootstrap,
    )
    print("\nSaved:")
    for label, path in paths.items():
        print(f"  {label}: {path}")


if __name__ == "__main__":
    main()
