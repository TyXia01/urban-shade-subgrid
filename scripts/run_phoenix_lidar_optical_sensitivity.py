from __future__ import annotations

import math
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
from urban_shade.lidar_validation import (
    _core_mask,
    voxelize_lidar_reference,
    weighted_validation_metrics,
)
from urban_shade.raytrace_gpu import trace_and_aggregate_directions_gpu


OUTPUT = PROJECT_ROOT / "results" / "phoenix_lidar_validation"
PROJECTION_COEFFICIENTS = (0.45, 0.50, 0.55)


def main() -> None:
    cupy_prefix = os.environ.get("CUPY_ENV_PREFIX") or os.environ.get("CONDA_PREFIX")
    if cupy_prefix:
        os.environ.setdefault("CONDA_PREFIX", cupy_prefix)
    reference = pd.read_csv(
        OUTPUT / "phoenix_lidar_optical_reference.csv",
        parse_dates=["time"],
    )
    samples = pd.read_csv(OUTPUT / "sample_audit.csv")
    rows = []
    groups = list(reference.groupby("file", sort=True))
    for index, (file_name, tile) in enumerate(groups, start=1):
        sample = samples.loc[samples["file"].eq(file_name)].iloc[0]
        core_bounds = (
            float(sample.core_xmin),
            float(sample.core_ymin),
            float(sample.core_xmax),
            float(sample.core_ymax),
        )
        cache = (
            OUTPUT
            / "height_grid_cache"
            / f"{Path(file_name).stem}_height_grids.npz"
        )
        with np.load(cache) as cached:
            base_grid = {name: cached[name] for name in cached.files}
        core = _core_mask(base_grid, core_bounds)
        directions = tuple(
            SolarDirection(
                azimuth_deg=float(row.solar_azimuth),
                elevation_deg=float(row.solar_elevation),
            )
            for row in tile.itertuples(index=False)
        )
        for projection in PROJECTION_COEFFICIENTS:
            grid = dict(base_grid)
            grid["lidar_lai_local"] = (
                np.asarray(base_grid["lidar_lai_local"], dtype=np.float32)
                * (0.50 / projection)
            )
            voxel = voxelize_lidar_reference(grid)
            results = trace_and_aggregate_directions_gpu(
                voxel,
                directions,
                aggregation_factor=1,
            )
            for source, result in zip(
                tile.itertuples(index=False),
                results,
                strict=True,
            ):
                rows.append(
                    {
                        "file": file_name,
                        "time": source.time,
                        "lidar_projection_coefficient": projection,
                        "lidar_total_optical_blocked_frac": float(
                            (
                                1.0
                                - result.combined_transmittance[core]
                            ).mean()
                        ),
                    }
                )
            del voxel, results
        print(f"[{index:02d}/{len(groups):02d}] {file_name}", flush=True)

    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(
        OUTPUT / "optical_parameter_sensitivity_observations.csv",
        index=False,
    )
    paired = pd.read_csv(
        OUTPUT / "phoenix_lidar_paired_predictions.csv",
        parse_dates=["time"],
    )
    model = paired.loc[
        paired["resolution_m"].eq(25.0),
        [
            "file",
            "time",
            "city_coverage",
            "sampling_weight",
            "solar_elevation",
            "model_combined_blocked",
        ],
    ].copy()
    model["time"] = model["time"].astype(str)
    sensitivity["time"] = sensitivity["time"].astype(str)
    analysis = sensitivity.merge(
        model,
        on=["file", "time"],
        how="inner",
        validate="many_to_one",
    )
    analysis = analysis.loc[analysis["city_coverage"] >= 0.95]
    summary_rows = []
    for projection, group in analysis.groupby(
        "lidar_projection_coefficient"
    ):
        metrics = weighted_validation_metrics(
            group,
            reference="lidar_total_optical_blocked_frac",
            estimate="model_combined_blocked",
        )
        weights = (
            group["sampling_weight"].to_numpy(float)
            * np.sin(np.deg2rad(group["solar_elevation"].to_numpy(float)))
        )
        summary_rows.append(
            {
                "lidar_projection_coefficient": projection,
                "lai_scale_relative_to_primary": 0.50 / projection,
                "irradiance_weighted_lidar_dose": float(
                    np.average(
                        group["lidar_total_optical_blocked_frac"],
                        weights=weights,
                    )
                ),
                "irradiance_weighted_model_dose": float(
                    np.average(
                        group["model_combined_blocked"],
                        weights=weights,
                    )
                ),
                **metrics,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUTPUT / "optical_parameter_sensitivity_summary.csv",
        index=False,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
