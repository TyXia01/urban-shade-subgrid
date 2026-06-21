from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .aggregation import aggregate_ray_result
from .config import StudyConfig
from .experiment import _metrics_rows
from .raytrace import trace_directions
from .synthetic import coarsen_fine_scene, generate_fine_scene
from .types import GridSpec, RayResult, VoxelScene
from .voxel import voxelize_scene


def _aggregate(results: list[RayResult], factor: int) -> list[RayResult]:
    return [aggregate_ray_result(result, factor) for result in results]


def _reference_and_coarse(
    config: StudyConfig,
    morphology: str,
    seed: int,
):
    synthetic_cfg = config.raw.get("synthetic", {})
    domain_size_m = float(synthetic_cfg.get("domain_size_m", 1000.0))
    reference_resolution_m = float(
        synthetic_cfg.get("reference_resolution_m", 10.0)
    )
    reference_vertical_m = float(
        synthetic_cfg.get("reference_vertical_resolution_m", 5.0)
    )
    fine = generate_fine_scene(
        morphology,
        domain_size_m=domain_size_m,
        resolution_m=reference_resolution_m,
        rng=np.random.default_rng(seed),
    )
    coarse = coarsen_fine_scene(
        fine,
        fine_resolution_m=reference_resolution_m,
        coarse_resolution_m=config.grid.coarse_resolution_m,
    )
    reference_grid = GridSpec(
        coarse_resolution_m=reference_resolution_m,
        subcell_resolution_m=reference_resolution_m,
        vertical_resolution_m=reference_vertical_m,
        evaluation_resolution_m=config.grid.evaluation_resolution_m,
    )
    reference_voxel = voxelize_scene(
        fine,
        reference_grid,
        replace(config.physics, lai_is_area_mean=False),
        rng=np.random.default_rng(seed),
    )
    reference = _aggregate(
        trace_directions(reference_voxel, config.solar_directions),
        int(round(config.grid.evaluation_resolution_m / reference_resolution_m)),
    )
    return reference, coarse


def _result_with_combined(
    source: RayResult,
    combined_transmittance: np.ndarray,
    *,
    vegetation_transmittance: np.ndarray | None = None,
) -> RayResult:
    return RayResult(
        building_transmittance=source.building_transmittance,
        vegetation_transmittance=(
            source.vegetation_transmittance
            if vegetation_transmittance is None
            else vegetation_transmittance
        ),
        terrain_transmittance=source.terrain_transmittance,
        combined_transmittance=np.asarray(
            combined_transmittance, dtype=np.float32
        ),
        azimuth_deg=source.azimuth_deg,
        elevation_deg=source.elevation_deg,
    )


def run_component_ablation(config: StudyConfig) -> pd.DataFrame:
    """Run vegetation and post-aggregation joint-attenuation ablations."""
    output = config.output_directory / "component_ablation"
    output.mkdir(parents=True, exist_ok=True)
    morphologies = list(
        config.raw.get("synthetic", {}).get(
            "morphologies", ["highrise", "compact", "green", "arid"]
        )
    )
    rows: list[dict[str, float | str]] = []

    for index, morphology in enumerate(morphologies):
        reference, coarse = _reference_and_coarse(
            config, morphology, config.random_seed + index
        )
        voxel = voxelize_scene(
            coarse,
            config.grid,
            config.physics,
            building_method="bayer",
            vegetation_method="bayer",
            building_phase=config.occupancy.building_phase,
            vegetation_phase=config.occupancy.vegetation_phase,
            rng=np.random.default_rng(config.random_seed),
        )
        factor = config.grid.subcells_per_evaluation

        full_native = trace_directions(voxel, config.solar_directions)
        full = _aggregate(full_native, factor)

        no_vegetation_voxel = replace(
            voxel, vegetation_tau=np.zeros_like(voxel.vegetation_tau)
        )
        no_vegetation = _aggregate(
            trace_directions(no_vegetation_voxel, config.solar_directions),
            factor,
        )

        opaque_tau = np.where(voxel.vegetation_tau > 0.0, 50.0, 0.0).astype(
            np.float32
        )
        opaque_voxel = replace(voxel, vegetation_tau=opaque_tau)
        opaque = _aggregate(
            trace_directions(opaque_voxel, config.solar_directions), factor
        )

        homogeneous: list[RayResult] = []
        independent: list[RayResult] = []
        additive: list[RayResult] = []
        cells_per_coarse = int(
            round(
                config.grid.coarse_resolution_m
                / config.grid.evaluation_resolution_m
            )
        )
        for result in full:
            sin_elevation = max(
                np.sin(np.deg2rad(result.elevation_deg)), 1e-6
            )
            vegetation_coarse = np.exp(
                -config.physics.extinction_coefficient
                * config.physics.clumping_index
                * coarse.lai
                / sin_elevation
            )
            vegetation_uniform = np.repeat(
                np.repeat(
                    vegetation_coarse,
                    cells_per_coarse,
                    axis=0,
                ),
                cells_per_coarse,
                axis=1,
            ).astype(np.float32)
            homogeneous.append(
                _result_with_combined(
                    result,
                    result.building_transmittance
                    * result.terrain_transmittance
                    * vegetation_uniform,
                    vegetation_transmittance=vegetation_uniform,
                )
            )

            independent_combined = (
                result.building_transmittance
                * result.terrain_transmittance
                * result.vegetation_transmittance
            )
            independent.append(
                _result_with_combined(result, independent_combined)
            )
            additive_blocked = np.clip(
                (1.0 - result.building_transmittance)
                + (1.0 - result.terrain_transmittance)
                + (1.0 - result.vegetation_transmittance),
                0.0,
                1.0,
            )
            additive.append(
                _result_with_combined(result, 1.0 - additive_blocked)
            )

        variants = {
            "full": full,
            "no_vegetation": no_vegetation,
            "opaque_vegetation": opaque,
            "homogeneous_vegetation": homogeneous,
            "independent_after_aggregation": independent,
            "additive_no_overlap_correction": additive,
        }
        for name, results in variants.items():
            rows.extend(
                _metrics_rows(
                    morphology,
                    name,
                    reference,
                    results,
                    runtime_s=float("nan"),
                )
            )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "component_direction_metrics.csv", index=False)
    summary = (
        metrics.groupby(["morphology", "method"], as_index=False)
        .agg(
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            bias=("bias", "mean"),
            fss_3=("fss_3", "mean"),
        )
    )
    summary.to_csv(output / "component_summary.csv", index=False)
    return summary


def run_horizontal_overlap_ablation(
    config: StudyConfig,
    *,
    use_gpu: bool = True,
) -> pd.DataFrame:
    """Test the effect of forbidding canopy-building horizontal co-location."""
    from .sensitivity import _trace_aggregate

    output = config.output_directory / "horizontal_overlap_ablation"
    output.mkdir(parents=True, exist_ok=True)
    synthetic_cfg = config.raw.get("synthetic", {})
    morphologies = list(
        synthetic_cfg.get(
            "morphologies",
            ["highrise", "compact", "green", "arid"],
        )
    )
    domain_size_m = float(
        synthetic_cfg.get("domain_size_m", 2000.0)
    )
    reference_resolution_m = float(
        synthetic_cfg.get("reference_resolution_m", 10.0)
    )
    reference_vertical_m = float(
        synthetic_cfg.get("reference_vertical_resolution_m", 5.0)
    )
    rows: list[dict[str, float | str]] = []
    for index, morphology in enumerate(morphologies):
        seed = config.random_seed + index * 1000 + 77
        fine = generate_fine_scene(
            morphology,
            domain_size_m=domain_size_m,
            resolution_m=reference_resolution_m,
            rng=np.random.default_rng(seed),
            allow_canopy_building_overlap=True,
        )
        coarse = coarsen_fine_scene(
            fine,
            fine_resolution_m=reference_resolution_m,
            coarse_resolution_m=config.grid.coarse_resolution_m,
        )
        coarsening_factor = int(
            round(
                config.grid.coarse_resolution_m
                / reference_resolution_m
            )
        )
        fine_overlap = (
            (fine.built_fraction > 0.5)
            & (fine.canopy_fraction > 0.5)
        ).astype(np.float32)
        coarse_overlap = fine_overlap.reshape(
            coarse.shape[0],
            coarsening_factor,
            coarse.shape[1],
            coarsening_factor,
        ).mean(axis=(1, 3))
        reference_grid = GridSpec(
            coarse_resolution_m=reference_resolution_m,
            subcell_resolution_m=reference_resolution_m,
            vertical_resolution_m=reference_vertical_m,
            evaluation_resolution_m=config.grid.evaluation_resolution_m,
        )
        reference_voxel = voxelize_scene(
            fine,
            reference_grid,
            replace(config.physics, lai_is_area_mean=False),
            canopy_avoid_buildings=False,
            rng=np.random.default_rng(seed),
        )
        reference = _trace_aggregate(
            reference_voxel,
            config,
            aggregation_factor=reference_grid.subcells_per_evaluation,
            use_gpu=use_gpu,
        )
        for name, avoid, overlap_fraction in (
            ("horizontal_exclusion", True, None),
            (
                "reference_calibrated_overlap",
                False,
                coarse_overlap,
            ),
        ):
            voxel = voxelize_scene(
                coarse,
                config.grid,
                config.physics,
                building_method="bayer",
                vegetation_method="bayer",
                building_phase=config.occupancy.building_phase,
                vegetation_phase=config.occupancy.vegetation_phase,
                canopy_avoid_buildings=avoid,
                canopy_building_overlap_fraction=overlap_fraction,
                rng=np.random.default_rng(seed),
            )
            estimate = _trace_aggregate(
                voxel,
                config,
                aggregation_factor=config.grid.subcells_per_evaluation,
                use_gpu=use_gpu,
            )
            rows.extend(
                _metrics_rows(
                    morphology,
                    name,
                    reference,
                    estimate,
                    runtime_s=float("nan"),
                )
            )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(
        output / "horizontal_overlap_direction_metrics.csv",
        index=False,
    )
    summary = (
        metrics.groupby(["morphology", "method"], as_index=False)
        .agg(
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            bias=("bias", "mean"),
            fss_3=("fss_3", "mean"),
        )
    )
    summary.to_csv(
        output / "horizontal_overlap_summary.csv",
        index=False,
    )
    return summary


def run_bayer_phase_ablation(
    config: StudyConfig,
    *,
    max_phases: int = 64,
) -> pd.DataFrame:
    """Quantify shading sensitivity to translations of the 8x8 Bayer matrix."""
    output = config.output_directory / "bayer_phase_ablation"
    output.mkdir(parents=True, exist_ok=True)
    morphology = str(
        config.raw.get("synthetic", {}).get(
            "phase_morphology",
            config.raw.get("synthetic", {})
            .get("morphologies", ["compact"])[0],
        )
    )
    reference, coarse = _reference_and_coarse(
        config, morphology, config.random_seed
    )
    rows: list[dict[str, float | str]] = []
    phases = [(y, x) for y in range(8) for x in range(8)][: int(max_phases)]
    for phase_y, phase_x in phases:
        voxel = voxelize_scene(
            coarse,
            config.grid,
            config.physics,
            building_method="bayer",
            vegetation_method=config.occupancy.vegetation_method,
            building_phase=(phase_y, phase_x),
            vegetation_phase=config.occupancy.vegetation_phase,
            rng=np.random.default_rng(config.random_seed),
        )
        estimate = _aggregate(
            trace_directions(voxel, config.solar_directions),
            config.grid.subcells_per_evaluation,
        )
        phase_rows = _metrics_rows(
            morphology,
            "bayer",
            reference,
            estimate,
            runtime_s=float("nan"),
        )
        for row in phase_rows:
            row["phase_y"] = phase_y
            row["phase_x"] = phase_x
        rows.extend(phase_rows)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "phase_direction_metrics.csv", index=False)
    summary = (
        metrics.groupby(["phase_y", "phase_x"], as_index=False)
        .agg(rmse=("rmse", "mean"), bias=("bias", "mean"), fss_3=("fss_3", "mean"))
    )
    summary.to_csv(output / "phase_summary.csv", index=False)
    return summary
