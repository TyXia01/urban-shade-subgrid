from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .aggregation import aggregate_ray_result
from .baselines import continuous_fraction_baseline
from .config import StudyConfig
from .metrics import fractions_skill_score, regression_metrics
from .raytrace import trace_directions
from .synthetic import coarsen_fine_scene, generate_fine_scene
from .types import GridSpec, RayResult
from .voxel import voxelize_scene
from .io import load_scene_npz


def _mean_results(results: list[list[RayResult]]) -> list[RayResult]:
    if not results:
        raise ValueError("At least one result realization is required.")
    direction_count = len(results[0])
    averaged: list[RayResult] = []
    for direction_index in range(direction_count):
        items = [realization[direction_index] for realization in results]
        first = items[0]
        mean = lambda name: np.mean(
            [getattr(item, name) for item in items], axis=0
        ).astype(np.float32)
        averaged.append(
            RayResult(
                building_transmittance=mean("building_transmittance"),
                vegetation_transmittance=mean("vegetation_transmittance"),
                terrain_transmittance=mean("terrain_transmittance"),
                combined_transmittance=mean("combined_transmittance"),
                azimuth_deg=first.azimuth_deg,
                elevation_deg=first.elevation_deg,
            )
        )
    return averaged


def _aggregate_results(results: list[RayResult], factor: int) -> list[RayResult]:
    return [aggregate_ray_result(result, factor) for result in results]


def _run_voxel_method(
    config: StudyConfig,
    coarse_scene,
    method: str,
    *,
    rng: np.random.Generator,
) -> list[RayResult]:
    voxel = voxelize_scene(
        coarse_scene,
        config.grid,
        config.physics,
        building_method=method,
        vegetation_method=config.occupancy.vegetation_method,
        building_phase=config.occupancy.building_phase,
        vegetation_phase=config.occupancy.vegetation_phase,
        rng=rng,
    )
    traced = trace_directions(voxel, config.solar_directions)
    return _aggregate_results(traced, config.grid.subcells_per_evaluation)


def _continuous_results(config: StudyConfig, coarse_scene) -> list[RayResult]:
    cells_per_coarse = int(
        round(
            config.grid.coarse_resolution_m
            / config.grid.evaluation_resolution_m
        )
    )
    return [
        continuous_fraction_baseline(
            coarse_scene,
            config.physics,
            azimuth_deg=direction.azimuth_deg,
            elevation_deg=direction.elevation_deg,
            cells_per_coarse_side=cells_per_coarse,
        )
        for direction in config.solar_directions
    ]


def _metrics_rows(
    morphology: str,
    method: str,
    reference: list[RayResult],
    estimate: list[RayResult],
    runtime_s: float,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for reference_result, estimate_result in zip(reference, estimate, strict=True):
        reference_blocked = reference_result.combined_blocked
        estimate_blocked = estimate_result.combined_blocked
        metrics = regression_metrics(reference_blocked, estimate_blocked)
        metrics.update(
            {
                "morphology": morphology,
                "method": method,
                "azimuth_deg": reference_result.azimuth_deg,
                "elevation_deg": reference_result.elevation_deg,
                "fss_1": fractions_skill_score(
                    reference_blocked, estimate_blocked, neighborhood=1
                ),
                "fss_3": fractions_skill_score(
                    reference_blocked, estimate_blocked, neighborhood=3
                ),
                "runtime_s": runtime_s,
            }
        )
        rows.append(metrics)
    return rows


def _save_example_map(
    output_directory: Path,
    morphology: str,
    reference: RayResult,
    estimates: dict[str, RayResult],
) -> None:
    methods = ["reference", *estimates.keys()]
    figure, axes = plt.subplots(
        1,
        len(methods),
        figsize=(3.2 * len(methods), 3.1),
        constrained_layout=True,
    )
    maps = {"reference": reference.combined_blocked}
    maps.update({name: result.combined_blocked for name, result in estimates.items()})
    for axis, method in zip(np.atleast_1d(axes), methods, strict=True):
        image = axis.imshow(maps[method], vmin=0.0, vmax=1.0, cmap="magma")
        axis.set_title(method)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.colorbar(image, ax=np.atleast_1d(axes), label="Blocked fraction")
    figure.suptitle(
        f"{morphology}: az={reference.azimuth_deg:.0f}, "
        f"el={reference.elevation_deg:.0f}"
    )
    figure.savefig(output_directory / f"{morphology}_example_maps.png", dpi=180)
    plt.close(figure)


def _save_summary_figure(output_directory: Path, metrics: pd.DataFrame) -> None:
    summary = (
        metrics.groupby(["morphology", "method"], as_index=False)["rmse"]
        .mean()
        .sort_values(["morphology", "rmse"])
    )
    morphologies = list(summary["morphology"].drop_duplicates())
    methods = list(summary["method"].drop_duplicates())
    x = np.arange(len(morphologies))
    width = 0.8 / max(1, len(methods))
    figure, axis = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for index, method in enumerate(methods):
        subset = summary[summary["method"] == method].set_index("morphology")
        values = [subset.loc[item, "rmse"] for item in morphologies]
        axis.bar(
            x + (index - (len(methods) - 1) / 2) * width,
            values,
            width=width,
            label=method,
        )
    axis.set_xticks(x, morphologies)
    axis.set_ylabel("RMSE of blocked fraction")
    axis.set_xlabel("Synthetic urban morphology")
    axis.legend(frameon=False, ncol=min(5, len(methods)))
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output_directory / "rmse_by_morphology.png", dpi=180)
    plt.close(figure)


def run_synthetic_benchmark(config: StudyConfig) -> pd.DataFrame:
    synthetic_cfg = config.raw.get("synthetic", {})
    domain_size_m = float(synthetic_cfg.get("domain_size_m", 1000.0))
    reference_resolution_m = float(
        synthetic_cfg.get("reference_resolution_m", 10.0)
    )
    reference_vertical_m = float(
        synthetic_cfg.get("reference_vertical_resolution_m", 5.0)
    )
    morphologies = list(
        synthetic_cfg.get(
            "morphologies", ["highrise", "compact", "green", "arid"]
        )
    )
    repeats = int(synthetic_cfg.get("bernoulli_repeats", 5))
    output_directory = config.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | str]] = []
    root_rng = np.random.default_rng(config.random_seed)

    for morphology in morphologies:
        fine_rng = np.random.default_rng(root_rng.integers(0, 2**32 - 1))
        fine_scene = generate_fine_scene(
            morphology,
            domain_size_m=domain_size_m,
            resolution_m=reference_resolution_m,
            rng=fine_rng,
        )
        coarse_scene = coarsen_fine_scene(
            fine_scene,
            fine_resolution_m=reference_resolution_m,
            coarse_resolution_m=config.grid.coarse_resolution_m,
        )

        reference_grid = GridSpec(
            coarse_resolution_m=reference_resolution_m,
            subcell_resolution_m=reference_resolution_m,
            vertical_resolution_m=reference_vertical_m,
            evaluation_resolution_m=config.grid.evaluation_resolution_m,
        )
        reference_physics = replace(config.physics, lai_is_area_mean=False)
        reference_voxel = voxelize_scene(
            fine_scene,
            reference_grid,
            reference_physics,
            building_method="bayer",
            vegetation_method="bayer",
            rng=np.random.default_rng(config.random_seed),
        )
        start = perf_counter()
        reference_native = trace_directions(
            reference_voxel, config.solar_directions
        )
        reference_runtime = perf_counter() - start
        reference_factor = int(
            round(
                config.grid.evaluation_resolution_m
                / reference_resolution_m
            )
        )
        reference = _aggregate_results(reference_native, reference_factor)

        method_results: dict[str, list[RayResult]] = {}
        runtimes: dict[str, float] = {}
        for method in ("bayer", "threshold"):
            start = perf_counter()
            method_results[method] = _run_voxel_method(
                config,
                coarse_scene,
                method,
                rng=np.random.default_rng(config.random_seed),
            )
            runtimes[method] = perf_counter() - start

        bernoulli_realizations: list[list[RayResult]] = []
        start = perf_counter()
        for repeat in range(repeats):
            bernoulli_realizations.append(
                _run_voxel_method(
                    config,
                    coarse_scene,
                    "bernoulli",
                    rng=np.random.default_rng(config.random_seed + repeat + 1),
                )
            )
        method_results["bernoulli_ensemble"] = _mean_results(
            bernoulli_realizations
        )
        runtimes["bernoulli_ensemble"] = perf_counter() - start

        start = perf_counter()
        method_results["continuous"] = _continuous_results(config, coarse_scene)
        runtimes["continuous"] = perf_counter() - start

        for method, estimate in method_results.items():
            rows.extend(
                _metrics_rows(
                    morphology,
                    method,
                    reference,
                    estimate,
                    runtimes[method],
                )
            )

        first_estimates = {
            method: results[0] for method, results in method_results.items()
        }
        if bool(config.raw.get("output", {}).get("save_maps", True)):
            _save_example_map(
                output_directory, morphology, reference[0], first_estimates
            )
        np.savez_compressed(
            output_directory / f"{morphology}_fields.npz",
            reference=np.stack(
                [item.combined_blocked for item in reference], axis=0
            ),
            **{
                method: np.stack(
                    [item.combined_blocked for item in results], axis=0
                )
                for method, results in method_results.items()
            },
        )
        metadata = {
            "morphology": morphology,
            "reference_runtime_s": reference_runtime,
            "coarse_shape": coarse_scene.shape,
            "reference_shape": fine_scene.shape,
        }
        (output_directory / f"{morphology}_metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_directory / "direction_metrics.csv", index=False)
    summary = (
        metrics.groupby(["morphology", "method"], as_index=False)
        .agg(
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            bias=("bias", "mean"),
            correlation=("correlation", "mean"),
            wasserstein=("wasserstein", "mean"),
            fss_1=("fss_1", "mean"),
            fss_3=("fss_3", "mean"),
            runtime_s=("runtime_s", "mean"),
        )
    )
    summary.to_csv(output_directory / "summary_metrics.csv", index=False)
    _save_summary_figure(output_directory, metrics)
    return summary


def _resolve_config_path(config: StudyConfig, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (config.source_path.parent.parent / path).resolve()


def run_npz_validation(config: StudyConfig) -> pd.DataFrame:
    """Validate one real tile represented by coarse and fine NPZ scene files."""
    input_cfg = config.raw.get("input", {})
    coarse = load_scene_npz(
        _resolve_config_path(config, str(input_cfg["coarse_npz"])),
        name="coarse_public_product",
    )
    fine = load_scene_npz(
        _resolve_config_path(config, str(input_cfg["reference_npz"])),
        name="fine_reference",
    )
    reference_resolution_m = float(input_cfg["reference_resolution_m"])
    reference_vertical_m = float(
        input_cfg.get(
            "reference_vertical_resolution_m",
            config.grid.vertical_resolution_m,
        )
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
        rng=np.random.default_rng(config.random_seed),
    )
    reference = _aggregate_results(
        trace_directions(reference_voxel, config.solar_directions),
        int(round(config.grid.evaluation_resolution_m / reference_resolution_m)),
    )

    methods: dict[str, list[RayResult]] = {}
    for method in ("bayer", "threshold"):
        methods[method] = _run_voxel_method(
            config,
            coarse,
            method,
            rng=np.random.default_rng(config.random_seed),
        )
    methods["continuous"] = _continuous_results(config, coarse)

    rows: list[dict[str, float | str]] = []
    for method, estimate in methods.items():
        rows.extend(
            _metrics_rows(
                fine.name,
                method,
                reference,
                estimate,
                runtime_s=float("nan"),
            )
        )
    output = config.output_directory
    output.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "npz_direction_metrics.csv", index=False)
    summary = (
        metrics.groupby("method", as_index=False)
        .agg(
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            bias=("bias", "mean"),
            correlation=("correlation", "mean"),
            fss_3=("fss_3", "mean"),
        )
    )
    summary.to_csv(output / "npz_summary_metrics.csv", index=False)
    if bool(config.raw.get("output", {}).get("save_maps", True)):
        _save_example_map(
            output,
            fine.name,
            reference[0],
            {method: results[0] for method, results in methods.items()},
        )
    return summary
