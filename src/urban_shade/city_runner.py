from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SolarDirection
from .location import (
    LocationConfig,
    SceneBundle,
    city_evaluation_fraction,
    prepare_location_scene,
)
from .raytrace_gpu import trace_and_aggregate_directions_gpu
from .types import CoarseScene, GridSpec, OpticalParameters, RayResult
from .voxel import voxelize_scene


@dataclass(frozen=True)
class FullCityResult:
    config: LocationConfig
    bundle: SceneBundle
    city_fraction: np.ndarray
    ray_results: tuple[RayResult, ...]
    metrics: pd.DataFrame
    halo_coarse_cells: int
    timings_seconds: dict[str, float]
    building_vegetation_joint: np.ndarray | None = None


def _slice_scene(
    scene: CoarseScene,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> CoarseScene:
    fields = {
        field: getattr(scene, field)[y0:y1, x0:x1]
        for field in (
            "built_fraction",
            "building_height_m",
            "canopy_fraction",
            "vegetation_height_m",
            "lai",
            "terrain_height_m",
        )
    }
    return CoarseScene(**fields, name=f"{scene.name}_{y0}_{x0}")


def estimate_halo_coarse_cells(
    bundle: SceneBundle,
    grid: GridSpec,
    directions: tuple[SolarDirection, ...],
) -> int:
    """Conservative shadow halo from relief and tallest local object."""
    valid = bundle.valid_mask
    terrain = bundle.scene.terrain_height_m[valid]
    terrain_relief = float(terrain.max() - terrain.min())
    object_height = float(
        max(
            bundle.scene.building_height_m[valid].max(initial=0.0),
            bundle.scene.vegetation_height_m[valid].max(initial=0.0),
        )
    )
    minimum_elevation = min(item.elevation_deg for item in directions)
    distance = (terrain_relief + object_height) / math.tan(
        math.radians(minimum_elevation)
    )
    return max(2, int(math.ceil(distance / grid.coarse_resolution_m)) + 1)


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(values * weights) / np.sum(weights))


def run_full_city_tiled(
    config: LocationConfig,
    grid: GridSpec,
    physics: OpticalParameters,
    directions: tuple[SolarDirection, ...],
    *,
    core_coarse_cells: int = 20,
    halo_coarse_cells: int | None = None,
    save: bool = True,
    progress=None,
    prepared_bundle: SceneBundle | None = None,
) -> FullCityResult:
    """Run a complete city in haloed tiles and mosaic 100 m results."""
    started = time.perf_counter()
    bundle = (
        prepared_bundle
        if prepared_bundle is not None
        else prepare_location_scene(config, save=save)
    )
    preparation_seconds = time.perf_counter() - started
    city_fraction = city_evaluation_fraction(
        config,
        bundle,
        evaluation_resolution_m=grid.evaluation_resolution_m,
        subcell_resolution_m=grid.subcell_resolution_m,
    )
    if halo_coarse_cells is None:
        halo_coarse_cells = estimate_halo_coarse_cells(
            bundle,
            grid,
            directions,
        )
    evaluation_per_coarse = int(
        round(grid.coarse_resolution_m / grid.evaluation_resolution_m)
    )
    output_shape = (
        bundle.scene.shape[0] * evaluation_per_coarse,
        bundle.scene.shape[1] * evaluation_per_coarse,
    )
    fields = {
        name: np.ones(
            (len(directions), *output_shape),
            dtype=np.float32,
        )
        for name in (
            "building_transmittance",
            "vegetation_transmittance",
            "terrain_transmittance",
            "combined_transmittance",
        )
    }
    shapley_fields = {
        name: np.zeros(
            (len(directions), *output_shape),
            dtype=np.float32,
        )
        for name in (
            "building_shapley",
            "vegetation_shapley",
            "terrain_shapley",
        )
    }
    building_vegetation_joint = np.zeros(
        (len(directions), *output_shape),
        dtype=np.float32,
    )
    ny, nx = bundle.scene.shape
    tiles = [
        (y0, min(y0 + core_coarse_cells, ny),
         x0, min(x0 + core_coarse_cells, nx))
        for y0 in range(0, ny, core_coarse_cells)
        for x0 in range(0, nx, core_coarse_cells)
    ]
    trace_started = time.perf_counter()
    for tile_index, (y0, y1, x0, x1) in enumerate(tiles, start=1):
        ey0 = max(0, y0 - halo_coarse_cells)
        ey1 = min(ny, y1 + halo_coarse_cells)
        ex0 = max(0, x0 - halo_coarse_cells)
        ex1 = min(nx, x1 + halo_coarse_cells)
        tile_scene = _slice_scene(bundle.scene, ey0, ey1, ex0, ex1)
        voxel = voxelize_scene(
            tile_scene,
            grid,
            physics,
            building_method="bayer",
            vegetation_method="bayer",
            building_phase=(0, 0),
            vegetation_phase=(3, 5),
        )
        (
            tile_results,
            tile_shapley,
            tile_interactions,
        ) = trace_and_aggregate_directions_gpu(
            voxel,
            directions,
            aggregation_factor=grid.subcells_per_evaluation,
            return_shapley=True,
            return_interactions=True,
        )
        source_y0 = (y0 - ey0) * evaluation_per_coarse
        source_y1 = source_y0 + (y1 - y0) * evaluation_per_coarse
        source_x0 = (x0 - ex0) * evaluation_per_coarse
        source_x1 = source_x0 + (x1 - x0) * evaluation_per_coarse
        target_y0 = y0 * evaluation_per_coarse
        target_y1 = y1 * evaluation_per_coarse
        target_x0 = x0 * evaluation_per_coarse
        target_x1 = x1 * evaluation_per_coarse
        for direction_index, result in enumerate(tile_results):
            for field in fields:
                fields[field][
                    direction_index,
                    target_y0:target_y1,
                    target_x0:target_x1,
                ] = getattr(result, field)[
                    source_y0:source_y1,
                    source_x0:source_x1,
                ]
            for share_name, share_values in zip(
                shapley_fields,
                tile_shapley[direction_index],
            ):
                shapley_fields[share_name][
                    direction_index,
                    target_y0:target_y1,
                    target_x0:target_x1,
                ] = share_values[
                    source_y0:source_y1,
                    source_x0:source_x1,
                ]
            building_vegetation_joint[
                direction_index,
                target_y0:target_y1,
                target_x0:target_x1,
            ] = tile_interactions[direction_index][
                "building_vegetation_joint"
            ][
                source_y0:source_y1,
                source_x0:source_x1,
            ]
        if progress is not None:
            progress(
                config.name,
                tile_index,
                len(tiles),
                (y0, y1, x0, x1),
            )
        del voxel, tile_results, tile_shapley, tile_interactions
    trace_seconds = time.perf_counter() - trace_started

    ray_results = tuple(
        RayResult(
            building_transmittance=fields["building_transmittance"][index],
            vegetation_transmittance=fields["vegetation_transmittance"][index],
            terrain_transmittance=fields["terrain_transmittance"][index],
            combined_transmittance=fields["combined_transmittance"][index],
            azimuth_deg=direction.azimuth_deg,
            elevation_deg=direction.elevation_deg,
        )
        for index, direction in enumerate(directions)
    )
    rows = []
    for result in ray_results:
        building = 1.0 - result.building_transmittance
        vegetation = 1.0 - result.vegetation_transmittance
        terrain = 1.0 - result.terrain_transmittance
        combined = 1.0 - result.combined_transmittance
        shares = (
            shapley_fields["building_shapley"][len(rows)],
            shapley_fields["vegetation_shapley"][len(rows)],
            shapley_fields["terrain_shapley"][len(rows)],
        )
        rows.append(
            {
                "city": config.name,
                "slug": config.slug,
                "city_id": config.city_id,
                "azimuth_deg": result.azimuth_deg,
                "elevation_deg": result.elevation_deg,
                "direction_label": (
                    f"Az {result.azimuth_deg:.0f}, "
                    f"El {result.elevation_deg:.0f}"
                ),
                "building_blocked_mean": _weighted_mean(
                    building, city_fraction
                ),
                "vegetation_blocked_mean": _weighted_mean(
                    vegetation, city_fraction
                ),
                "terrain_blocked_mean": _weighted_mean(
                    terrain, city_fraction
                ),
                "combined_blocked_mean": _weighted_mean(
                    combined, city_fraction
                ),
                "building_shapley": _weighted_mean(
                    shares[0], city_fraction
                ),
                "vegetation_shapley": _weighted_mean(
                    shares[1], city_fraction
                ),
                "terrain_shapley": _weighted_mean(
                    shares[2], city_fraction
                ),
                "nonadditivity_mean": _weighted_mean(
                    building + vegetation + terrain - combined,
                    city_fraction,
                ),
            }
        )
    metrics = pd.DataFrame(rows)
    timings = {
        "preparation": preparation_seconds,
        "trace_and_mosaic": trace_seconds,
        "total": time.perf_counter() - started,
    }
    result = FullCityResult(
        config=config,
        bundle=bundle,
        city_fraction=city_fraction,
        ray_results=ray_results,
        metrics=metrics,
        halo_coarse_cells=halo_coarse_cells,
        timings_seconds=timings,
        building_vegetation_joint=building_vegetation_joint,
    )
    if save:
        save_full_city_result(result)
    return result


def save_full_city_result(result: FullCityResult) -> None:
    output = result.config.output_directory
    output.mkdir(parents=True, exist_ok=True)
    prefix = result.config.slug
    result.metrics.to_csv(
        output / f"{prefix}_full_direction_metrics.csv",
        index=False,
    )
    fields = {
        "building_blocked": np.stack(
            [1.0 - item.building_transmittance
             for item in result.ray_results]
        ),
        "vegetation_blocked": np.stack(
            [1.0 - item.vegetation_transmittance
             for item in result.ray_results]
        ),
        "terrain_blocked": np.stack(
            [1.0 - item.terrain_transmittance
             for item in result.ray_results]
        ),
        "combined_blocked": np.stack(
            [1.0 - item.combined_transmittance
             for item in result.ray_results]
        ),
        "city_fraction": result.city_fraction,
        "azimuth_deg": np.array(
            [item.azimuth_deg for item in result.ray_results]
        ),
        "elevation_deg": np.array(
            [item.elevation_deg for item in result.ray_results]
        ),
        "bounds_projected": np.array(result.bundle.bounds_projected),
        "bounds_lonlat": np.array(result.bundle.bounds_lonlat),
    }
    if result.building_vegetation_joint is not None:
        fields["building_vegetation_joint"] = (
            result.building_vegetation_joint
        )
    np.savez_compressed(
        output / f"{prefix}_full_100m_fields.npz",
        **fields,
    )
    summary = {
        "city": result.config.name,
        "slug": prefix,
        "city_id": result.config.city_id,
        "spatial_scope": "complete_city_boundary",
        "projected_crs": result.config.projected_crs,
        "bounds_projected": list(result.bundle.bounds_projected),
        "bounds_lonlat": list(result.bundle.bounds_lonlat),
        "coarse_shape": list(result.bundle.scene.shape),
        "evaluation_shape": list(result.city_fraction.shape),
        "evaluation_cells_intersecting_city": int(
            (result.city_fraction > 0).sum()
        ),
        "equivalent_city_area_km2": float(
            result.city_fraction.sum() * 0.01
        ),
        "halo_coarse_cells": result.halo_coarse_cells,
        "halo_distance_m": (
            result.halo_coarse_cells
            * result.config.target_resolution_m
        ),
        "mean_combined_blocked": float(
            result.metrics["combined_blocked_mean"].mean()
        ),
        "timings_seconds": result.timings_seconds,
    }
    (
        output / f"{prefix}_full_run_summary.json"
    ).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
