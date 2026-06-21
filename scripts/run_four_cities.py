from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

prefix = Path(sys.prefix)
gdal_data = prefix / "Library" / "share" / "gdal"
proj_data = prefix / "Library" / "share" / "proj"
if gdal_data.exists():
    os.environ["GDAL_DATA"] = str(gdal_data)
if proj_data.exists():
    os.environ["PROJ_LIB"] = str(proj_data)

from urban_shade.cartography import (  # noqa: E402
    PERIOD_AZIMUTHS,
    aggregate_period_blocking,
    save_wgs84_blocking_map,
)
from urban_shade.city_runner import run_full_city_tiled  # noqa: E402
from urban_shade.config import SolarDirection  # noqa: E402
from urban_shade.location import load_location_config  # noqa: E402
from urban_shade.sankey import (  # noqa: E402
    aggregate_period_contributions,
    save_city_period_sankey,
)
from urban_shade.types import GridSpec, OpticalParameters  # noqa: E402


CONFIG_NAMES = (
    "phoenix.yaml",
    "paris.yaml",
    "new_delhi.yaml",
    "madrid.yaml",
)
COMPLETE_CITY_SUBCELL_M = 25.0
COMPLETE_CITY_EVALUATION_M = 100.0
STANDARD_DIRECTIONS = (
    SolarDirection(azimuth_deg=90.0, elevation_deg=20.0),
    SolarDirection(azimuth_deg=180.0, elevation_deg=20.0),
    SolarDirection(azimuth_deg=270.0, elevation_deg=20.0),
    SolarDirection(azimuth_deg=90.0, elevation_deg=35.0),
    SolarDirection(azimuth_deg=180.0, elevation_deg=35.0),
    SolarDirection(azimuth_deg=270.0, elevation_deg=35.0),
    SolarDirection(azimuth_deg=90.0, elevation_deg=50.0),
    SolarDirection(azimuth_deg=180.0, elevation_deg=50.0),
    SolarDirection(azimuth_deg=270.0, elevation_deg=50.0),
)


def progress(city, current, total, window):
    print(
        f"[{city}] tile {current}/{total}: {window}",
        flush=True,
    )


def main() -> None:
    all_metrics = []
    summaries = []
    for config_name in CONFIG_NAMES:
        config = load_location_config(ROOT / "configs" / config_name)
        model = config.raw["model"]
        grid = GridSpec(
            coarse_resolution_m=model["coarse_resolution_m"],
            subcell_resolution_m=COMPLETE_CITY_SUBCELL_M,
            vertical_resolution_m=model["vertical_resolution_m"],
            evaluation_resolution_m=COMPLETE_CITY_EVALUATION_M,
        )
        physics = OpticalParameters(
            extinction_coefficient=model["extinction_coefficient"],
            clumping_index=model["clumping_index"],
            crown_fraction=model["crown_fraction"],
        )
        result = run_full_city_tiled(
            config,
            grid,
            physics,
            STANDARD_DIRECTIONS,
            core_coarse_cells=20,
            save=True,
            progress=progress,
        )
        all_metrics.append(result.metrics)
        summaries.append(
            {
                "city": config.name,
                "city_id": config.city_id,
                "projected_crs": config.projected_crs,
                "coarse_rows": result.bundle.scene.shape[0],
                "coarse_columns": result.bundle.scene.shape[1],
                "evaluation_rows": result.city_fraction.shape[0],
                "evaluation_columns": result.city_fraction.shape[1],
                "city_area_km2": float(
                    result.city_fraction.sum() * 0.01
                ),
                "halo_coarse_cells": result.halo_coarse_cells,
                "mean_combined_blocked": float(
                    result.metrics["combined_blocked_mean"].mean()
                ),
                "runtime_seconds": result.timings_seconds["total"],
            }
        )
    comparison_dir = ROOT / "results" / "main_four_cities"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(
        comparison_dir / "four_city_direction_metrics.csv",
        index=False,
    )
    pd.DataFrame(summaries).to_csv(
        comparison_dir / "four_city_summary.csv",
        index=False,
    )
    period_metrics = aggregate_period_contributions(metrics)
    period_metrics.to_csv(
        comparison_dir / "four_city_period_shapley.csv",
        index=False,
    )
    for config_name in CONFIG_NAMES:
        config = load_location_config(ROOT / "configs" / config_name)
        save_city_period_sankey(
            period_metrics,
            config.name,
            comparison_dir / f"{config.slug}_period_sankey.png",
        )
        with np.load(
            config.output_directory
            / f"{config.slug}_full_100m_fields.npz"
        ) as data:
            combined_blocked = data["combined_blocked"]
            mean_blocking = combined_blocked.mean(axis=0)
            city_fraction = data["city_fraction"]
            bounds = tuple(data["bounds_projected"].tolist())
            period_fields = aggregate_period_blocking(
                combined_blocked,
                data["azimuth_deg"],
            )
        save_wgs84_blocking_map(
            mean_blocking,
            city_fraction,
            bounds,
            config.name,
            config.projected_crs,
            comparison_dir / f"{config.slug}_shade_map.png",
        )
        for period, values in period_fields.items():
            azimuth = PERIOD_AZIMUTHS[period]
            save_wgs84_blocking_map(
                values,
                city_fraction,
                bounds,
                config.name,
                config.projected_crs,
                comparison_dir
                / f"{config.slug}_{period}_shade_map_wgs84.png",
                period_label=period.capitalize(),
                subtitle=(
                    f"Azimuth {azimuth:.0f} degrees; mean of elevations "
                    "20, 35, and 50 degrees"
                ),
            )
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
