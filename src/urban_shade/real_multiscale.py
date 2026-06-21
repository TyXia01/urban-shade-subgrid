from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .aggregation import resample_ray_result
from .cartography import save_wgs84_blocking_map
from .config import StudyConfig
from .io import load_scene_npz
from .location import (
    LocationConfig,
    SceneBundle,
    city_evaluation_fraction,
    select_location_tile,
)
from .metrics import regression_metrics
from .raytrace import trace_directions
from .raytrace_gpu import trace_and_aggregate_directions_gpu
from .sensitivity import bayer_multiscale_design
from .types import CoarseScene, GridSpec, RayResult
from .voxel import voxelize_scene


def load_saved_city_bundle(config: LocationConfig) -> SceneBundle:
    """Load a previously prepared complete-city 500 m scene and metadata."""
    scene_path = (
        config.output_directory / f"{config.slug}_full_500m_scene.npz"
    )
    mask_path = (
        config.output_directory / f"{config.slug}_full_valid_mask.npy"
    )
    metadata_path = (
        config.output_directory / f"{config.slug}_full_metadata.json"
    )
    missing = [
        path
        for path in (scene_path, mask_path, metadata_path)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Complete-city preparation outputs are missing: "
            + ", ".join(str(path) for path in missing)
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return SceneBundle(
        scene=load_scene_npz(scene_path, name=f"{config.slug}_full"),
        valid_mask=np.load(mask_path).astype(bool),
        transform=None,
        crs=config.projected_crs,
        bounds_projected=tuple(metadata["bounds_projected"]),
        bounds_lonlat=tuple(metadata["bounds_lonlat"]),
        city_id=config.city_id,
        city_name=config.name,
        metadata=metadata,
    )


def _trace_native(
    voxel,
    config: StudyConfig,
    *,
    use_gpu: bool,
):
    if use_gpu:
        return trace_and_aggregate_directions_gpu(
            voxel,
            config.solar_directions,
            aggregation_factor=1,
        )
    return trace_directions(voxel, config.solar_directions)


def _weighted_statistics(
    values: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    valid = np.isfinite(values) & (weights > 0.0)
    value = np.asarray(values, dtype=np.float64)[valid]
    weight = np.asarray(weights, dtype=np.float64)[valid]
    total = float(weight.sum())
    if total <= 0.0:
        raise ValueError("No positive city-area weights are available.")
    mean = float(np.sum(value * weight) / total)
    variance = float(np.sum(weight * (value - mean) ** 2) / total)
    return {
        "mean_blocking": mean,
        "spatial_sd": float(np.sqrt(max(variance, 0.0))),
        "minimum": float(value.min()),
        "maximum": float(value.max()),
    }


def save_real_city_multiscale_dose_comparison(
    scales: pd.DataFrame,
    path: Path,
) -> Path:
    """Plot area-weighted city-tile shade dose across Bayer scales."""
    figure, axis = plt.subplots(figsize=(10.5, 6.2))
    markers = ("o", "s", "^", "D")
    color_map = plt.get_cmap("tab10")
    for index, (city, frame) in enumerate(
        scales.groupby("city", sort=False)
    ):
        frame = frame.sort_values("nominal_resolution_m")
        axis.plot(
            frame["nominal_resolution_m"],
            frame["mean_blocking"],
            color=color_map(index % color_map.N),
            marker=markers[index % len(markers)],
            markersize=8,
            linewidth=2.2,
            label=city,
        )
    nominal = sorted(scales["nominal_resolution_m"].unique())
    axis.set_xscale("log")
    axis.set_xticks(nominal)
    axis.set_xticklabels([f"{value:g}" for value in nominal])
    axis.set_xlabel("Nominal Bayer subgrid resolution (m)", fontsize=13)
    axis.set_ylabel(
        "Area-weighted mean combined blocked fraction",
        fontsize=13,
    )
    figure.suptitle(
        "Real-city tile shade dose across Bayer scales",
        x=0.14,
        y=0.97,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    figure.text(
        0.14,
        0.91,
        (
            "Common 1 km dense tile, 0.5 km context halo and 100 m "
            "evaluation grid"
        ),
        fontsize=11,
        color="#626A78",
        va="top",
    )
    axis.grid(False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#000000")
    axis.tick_params(labelsize=11)
    axis.legend(frameon=False, fontsize=11, ncol=2)
    figure.subplots_adjust(
        left=0.14,
        right=0.98,
        bottom=0.14,
        top=0.84,
    )
    figure.savefig(path, dpi=600, facecolor="white")
    plt.close(figure)
    return path


def _slice_scene(
    scene: CoarseScene,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    name: str,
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
    return CoarseScene(**fields, name=name)


def _crop_ray_result(
    result: RayResult,
    row_slice: slice,
    column_slice: slice,
) -> RayResult:
    return RayResult(
        building_transmittance=result.building_transmittance[
            row_slice, column_slice
        ],
        vegetation_transmittance=result.vegetation_transmittance[
            row_slice, column_slice
        ],
        terrain_transmittance=result.terrain_transmittance[
            row_slice, column_slice
        ],
        combined_transmittance=result.combined_transmittance[
            row_slice, column_slice
        ],
        azimuth_deg=result.azimuth_deg,
        elevation_deg=result.elevation_deg,
    )


def run_real_city_multiscale(
    city_configs: list[LocationConfig] | tuple[LocationConfig, ...],
    study_config: StudyConfig,
    *,
    tile_size_m: float = 1000.0,
    strategy: str = "dense",
    context_halo_coarse_cells: int = 1,
    use_gpu: bool = True,
    nominal_resolutions_m: tuple[float, ...] | None = None,
    output_subdirectory: str = "real_city_multiscale",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Bayer calculations at common scales on objective real-city tiles.

    Ray tracing includes a surrounding coarse-grid context halo. Only the
    central tile is retained for mapping and statistics.
    """
    if context_halo_coarse_cells < 0:
        raise ValueError("context_halo_coarse_cells must be non-negative.")
    output = study_config.output_directory / output_subdirectory
    output.mkdir(parents=True, exist_ok=True)
    multiscale = study_config.raw.get("multiscale", {})
    nominal_resolutions = (
        tuple(float(value) for value in nominal_resolutions_m)
        if nominal_resolutions_m is not None
        else tuple(
            float(value)
            for value in multiscale.get(
                "nominal_resolutions_m",
                [1.0, 5.0, 10.0, 30.0],
            )
        )
    )
    design = bayer_multiscale_design(
        coarse_resolution_m=study_config.grid.coarse_resolution_m,
        nominal_resolutions_m=nominal_resolutions,
    )

    tile_rows: list[dict[str, float | int | str]] = []
    scale_rows: list[dict[str, float | int | str]] = []
    pairwise_rows: list[dict[str, float | int | str]] = []
    for city_config in city_configs:
        full_bundle = load_saved_city_bundle(city_config)
        tile = select_location_tile(
            full_bundle,
            tile_size_m=tile_size_m,
            resolution_m=study_config.grid.coarse_resolution_m,
            strategy=strategy,
        )
        city_fraction = city_evaluation_fraction(
            city_config,
            tile,
            evaluation_resolution_m=study_config.grid.evaluation_resolution_m,
            subcell_resolution_m=10.0,
        )
        tile_metadata = tile.metadata
        y0, y1, x0, x1 = (
            int(value)
            for value in tile_metadata["tile_indices_internal"]
        )
        full_height, full_width = full_bundle.scene.shape
        context_y0 = max(0, y0 - context_halo_coarse_cells)
        context_y1 = min(
            full_height,
            y1 + context_halo_coarse_cells,
        )
        context_x0 = max(0, x0 - context_halo_coarse_cells)
        context_x1 = min(
            full_width,
            x1 + context_halo_coarse_cells,
        )
        context_scene = _slice_scene(
            full_bundle.scene,
            context_y0,
            context_y1,
            context_x0,
            context_x1,
            name=f"{city_config.slug}_{strategy}_context",
        )
        evaluation_per_coarse = int(
            round(
                study_config.grid.coarse_resolution_m
                / study_config.grid.evaluation_resolution_m
            )
        )
        core_row_start = (y0 - context_y0) * evaluation_per_coarse
        core_row_stop = core_row_start + city_fraction.shape[0]
        core_column_start = (x0 - context_x0) * evaluation_per_coarse
        core_column_stop = core_column_start + city_fraction.shape[1]
        core_rows = slice(core_row_start, core_row_stop)
        core_columns = slice(core_column_start, core_column_stop)
        tile_rows.append(
            {
                "city": city_config.name,
                "slug": city_config.slug,
                "city_id": city_config.city_id,
                "selection_strategy": strategy,
                "tile_size_m": tile_size_m,
                "context_halo_coarse_cells": (
                    context_halo_coarse_cells
                ),
                "context_halo_m": (
                    context_halo_coarse_cells
                    * study_config.grid.coarse_resolution_m
                ),
                "context_coarse_rows": context_y1 - context_y0,
                "context_coarse_columns": context_x1 - context_x0,
                "projected_crs": city_config.projected_crs,
                "west_projected": tile.bounds_projected[0],
                "south_projected": tile.bounds_projected[1],
                "east_projected": tile.bounds_projected[2],
                "north_projected": tile.bounds_projected[3],
                "west_lon": tile.bounds_lonlat[0],
                "south_lat": tile.bounds_lonlat[1],
                "east_lon": tile.bounds_lonlat[2],
                "north_lat": tile.bounds_lonlat[3],
                "valid_fraction": tile_metadata["tile_valid_fraction"],
                "built_fraction_mean": (
                    tile_metadata["tile_built_fraction_mean"]
                ),
                "building_height_mean_m": (
                    tile_metadata["tile_building_height_mean_m"]
                ),
                "canopy_fraction_mean": (
                    tile_metadata["tile_canopy_fraction_mean"]
                ),
            }
        )

        mean_fields: dict[float, np.ndarray] = {}
        for setting in design.itertuples(index=False):
            nominal = float(setting.nominal_resolution_m)
            effective = float(setting.effective_resolution_m)
            grid = GridSpec(
                coarse_resolution_m=study_config.grid.coarse_resolution_m,
                subcell_resolution_m=effective,
                vertical_resolution_m=study_config.grid.vertical_resolution_m,
                evaluation_resolution_m=effective,
            )
            started = perf_counter()
            voxel = voxelize_scene(
                context_scene,
                grid,
                study_config.physics,
                building_method="bayer",
                vegetation_method="bayer",
                building_phase=study_config.occupancy.building_phase,
                vegetation_phase=study_config.occupancy.vegetation_phase,
                rng=np.random.default_rng(study_config.random_seed),
            )
            native = _trace_native(
                voxel,
                study_config,
                use_gpu=use_gpu,
            )
            estimates = [
                _crop_ray_result(
                    resample_ray_result(
                        item,
                        source_resolution_m=effective,
                        target_resolution_m=(
                            study_config.grid.evaluation_resolution_m
                        ),
                    ),
                    core_rows,
                    core_columns,
                )
                for item in native
            ]
            runtime_s = perf_counter() - started
            mean_blocking = np.mean(
                [item.combined_blocked for item in estimates],
                axis=0,
            ).astype(np.float32)
            mean_fields[nominal] = mean_blocking
            statistics = _weighted_statistics(
                mean_blocking,
                city_fraction,
            )
            scale_rows.append(
                {
                    "city": city_config.name,
                    "slug": city_config.slug,
                    "city_id": city_config.city_id,
                    "nominal_resolution_m": nominal,
                    "effective_resolution_m": effective,
                    "resolution_deviation_pct": float(
                        setting.resolution_deviation_pct
                    ),
                    "subcells_per_coarse": int(
                        setting.subcells_per_coarse
                    ),
                    "native_receivers": int(voxel.ny * voxel.nx),
                    "voxel_memory_mb": (
                        voxel.terrain.nbytes
                        + voxel.building.nbytes
                        + voxel.vegetation_tau.nbytes
                        + voxel.ground_top_index.nbytes
                        + voxel.receiver_top_index.nbytes
                    )
                    / (1024.0**2),
                    "runtime_s": runtime_s,
                    **statistics,
                }
            )
            np.savez_compressed(
                output
                / f"{city_config.slug}_{nominal:g}m_100m_fields.npz",
                combined_blocked=np.stack(
                    [item.combined_blocked for item in estimates]
                ),
                mean_combined_blocked=mean_blocking,
                city_fraction=city_fraction,
                bounds_projected=np.asarray(
                    tile.bounds_projected,
                    dtype=np.float64,
                ),
                nominal_resolution_m=nominal,
                effective_resolution_m=effective,
                evaluation_resolution_m=(
                    study_config.grid.evaluation_resolution_m
                ),
                azimuth_deg=np.asarray(
                    [item.azimuth_deg for item in estimates],
                    dtype=np.float32,
                ),
                elevation_deg=np.asarray(
                    [item.elevation_deg for item in estimates],
                    dtype=np.float32,
                ),
            )
            save_wgs84_blocking_map(
                mean_blocking,
                city_fraction,
                tile.bounds_projected,
                f"{city_config.name} real-data tile",
                city_config.projected_crs,
                output
                / f"{city_config.slug}_{nominal:g}m_bayer_wgs84.png",
                period_label=f"{nominal:g} m Bayer",
                subtitle=(
                    f"Objective {tile_size_m / 1000:g} km dense tile; "
                    f"{effective:.2f} m effective grid; "
                    f"{context_halo_coarse_cells * 0.5:g} km context halo; "
                    "mean of nine standardized directions"
                ),
                interpolation="nearest",
                draw_boundary=False,
            )
            del voxel, native, estimates

        scales = sorted(mean_fields)
        for left_index, left_scale in enumerate(scales):
            for right_scale in scales[left_index + 1 :]:
                left_values = mean_fields[left_scale]
                right_values = mean_fields[right_scale]
                valid = city_fraction > 0.0
                metrics = regression_metrics(
                    left_values[valid],
                    right_values[valid],
                )
                pairwise_rows.append(
                    {
                        "city": city_config.name,
                        "slug": city_config.slug,
                        "reference_scale_m": left_scale,
                        "comparison_scale_m": right_scale,
                        **metrics,
                    }
                )

    tiles = pd.DataFrame(tile_rows)
    scales = pd.DataFrame(scale_rows)
    pairwise = pd.DataFrame(pairwise_rows)
    tiles.to_csv(
        output / "real_city_multiscale_tiles.csv",
        index=False,
    )
    scales.to_csv(
        output / "real_city_multiscale_scale_metrics.csv",
        index=False,
    )
    pairwise.to_csv(
        output / "real_city_multiscale_pairwise.csv",
        index=False,
    )
    save_real_city_multiscale_dose_comparison(
        scales,
        output / "real_city_multiscale_dose_comparison.png",
    )
    return tiles, scales, pairwise
