from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from urban_shade.config import SolarDirection
from urban_shade.lidar_validation import voxelize_lidar_reference
from urban_shade.raytrace_gpu import trace_and_aggregate_directions_gpu


OUTPUT = PROJECT_ROOT / "results" / "phoenix_lidar_validation"


def main() -> None:
    cupy_prefix = os.environ.get("CUPY_ENV_PREFIX") or os.environ.get("CONDA_PREFIX")
    if cupy_prefix:
        os.environ.setdefault("CONDA_PREFIX", cupy_prefix)
    reference = pd.read_csv(
        OUTPUT / "phoenix_lidar_optical_reference.csv",
        parse_dates=["time"],
    )
    samples = pd.read_csv(OUTPUT / "sample_audit.csv")
    reference = reference.merge(
        samples[["file", "city_coverage"]],
        on="file",
        how="left",
        validate="many_to_one",
    )
    local_time = reference["time"].dt.tz_convert("America/Phoenix")
    summer = reference.loc[
        (local_time.dt.month == 6)
        & (reference["city_coverage"] >= 0.95)
    ].copy()
    midday = summer.loc[local_time.loc[summer.index].dt.hour == 12]
    target = float(midday["total_optical_blocked_frac"].median())
    selected = midday.iloc[
        np.abs(midday["total_optical_blocked_frac"] - target).argmin()
    ]
    tile = summer.loc[summer["file"].eq(selected["file"])].copy()
    tile_time = tile["time"].dt.tz_convert("America/Phoenix")
    day = tile_time.dt.date.iloc[0]
    tile = tile.loc[tile_time.dt.date == day].copy()
    tile["local_hour"] = tile_time.loc[tile.index].dt.hour
    tile = tile.sort_values("local_hour")
    sample = samples.loc[samples["file"].eq(selected["file"])].iloc[0]
    cache = (
        OUTPUT
        / "height_grid_cache"
        / f"{Path(selected['file']).stem}_height_grids.npz"
    )
    with np.load(cache) as cached:
        grid = {name: cached[name] for name in cached.files}
    voxel = voxelize_lidar_reference(grid)
    directions = tuple(
        SolarDirection(
            azimuth_deg=float(row.solar_azimuth),
            elevation_deg=float(row.solar_elevation),
        )
        for row in tile.itertuples(index=False)
    )
    results, interactions = trace_and_aggregate_directions_gpu(
        voxel,
        directions,
        aggregation_factor=1,
        return_interactions=True,
    )
    resolution = float(grid["grid_resolution_m"])
    x0 = int(
        round((float(sample.core_xmin) - float(grid["xmin"])) / resolution)
    )
    x1 = int(
        round((float(sample.core_xmax) - float(grid["xmin"])) / resolution)
    )
    y0 = int(
        round((float(sample.core_ymin) - float(grid["ymin"])) / resolution)
    )
    y1 = int(
        round((float(sample.core_ymax) - float(grid["ymin"])) / resolution)
    )
    combined = np.stack(
        [
            1.0 - result.combined_transmittance[y0:y1, x0:x1]
            for result in results
        ]
    ).astype(np.float32)
    building = np.stack(
        [
            1.0 - result.building_transmittance[y0:y1, x0:x1]
            for result in results
        ]
    ).astype(np.float32)
    vegetation = np.stack(
        [
            1.0 - result.vegetation_transmittance[y0:y1, x0:x1]
            for result in results
        ]
    ).astype(np.float32)
    overlap = np.stack(
        [
            item["building_vegetation_joint"][y0:y1, x0:x1]
            for item in interactions
        ]
    ).astype(np.float32)
    np.savez_compressed(
        OUTPUT / "representative_optical_maps.npz",
        tile_file=np.asarray(str(selected["file"])),
        local_hours=tile["local_hour"].to_numpy(np.int16),
        solar_elevations=tile["solar_elevation"].to_numpy(np.float32),
        extent=np.asarray(
            [
                sample.core_xmin,
                sample.core_xmax,
                sample.core_ymin,
                sample.core_ymax,
            ],
            dtype=np.float64,
        ),
        lai=np.asarray(grid["lidar_lai_area"])[y0:y1, x0:x1],
        building=building,
        vegetation=vegetation,
        combined=combined,
        overlap=overlap,
    )
    print(OUTPUT / "representative_optical_maps.npz")


if __name__ == "__main__":
    main()
