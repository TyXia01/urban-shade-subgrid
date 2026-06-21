from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .aggregation import aggregate_ray_result, resample_ray_result
from .config import SolarDirection, StudyConfig
from .experiment import _continuous_results, _mean_results, _metrics_rows
from .figure_style import (
    METHOD_COLORS,
    METHOD_LABELS,
    MUTED_TEXT_COLOR,
    apply_nature_style,
    save_figure_bundle,
)
from .raytrace import trace_directions
from .raytrace_gpu import trace_and_aggregate_directions_gpu
from .synthetic import coarsen_fine_scene, generate_fine_scene
from .types import GridSpec
from .voxel import voxelize_scene


def bayer_multiscale_design(
    *,
    coarse_resolution_m: float = 500.0,
    nominal_resolutions_m: tuple[float, ...] = (1.0, 5.0, 10.0, 30.0),
) -> pd.DataFrame:
    """Map nominal scales to integer subdivisions of each coarse cell."""
    rows = []
    for nominal in nominal_resolutions_m:
        subdivisions = max(1, int(round(coarse_resolution_m / nominal)))
        effective = coarse_resolution_m / subdivisions
        rows.append(
            {
                "nominal_resolution_m": float(nominal),
                "subcells_per_coarse": subdivisions,
                "effective_resolution_m": effective,
                "resolution_deviation_pct": (
                    (effective - nominal) / nominal * 100.0
                ),
            }
        )
    return pd.DataFrame(rows)


def bayer_sensitivity_design(
    *,
    building_phase: tuple[int, int] = (0, 0),
    vegetation_phase: tuple[int, int] = (3, 5),
    subcell_resolutions_m: tuple[float, ...] = (10.0, 20.0, 25.0, 50.0),
) -> pd.DataFrame:
    """Return the three-factor Bayer settings sensitivity design."""
    phases = [(y, x) for y in range(8) for x in range(8)]
    relative = (
        (vegetation_phase[0] - building_phase[0]) % 8,
        (vegetation_phase[1] - building_phase[1]) % 8,
    )
    rows: list[dict[str, float | int | str]] = []
    for phase_y, phase_x in phases:
        rows.append(
            {
                "experiment": "common_translation",
                "setting": f"phase_{phase_y}_{phase_x}",
                "building_phase_y": phase_y,
                "building_phase_x": phase_x,
                "vegetation_phase_y": (phase_y + relative[0]) % 8,
                "vegetation_phase_x": (phase_x + relative[1]) % 8,
                "subcell_resolution_m": np.nan,
            }
        )
    for phase_y, phase_x in phases:
        rows.append(
            {
                "experiment": "relative_vegetation_phase",
                "setting": f"offset_{phase_y}_{phase_x}",
                "building_phase_y": building_phase[0],
                "building_phase_x": building_phase[1],
                "vegetation_phase_y": phase_y,
                "vegetation_phase_x": phase_x,
                "subcell_resolution_m": np.nan,
            }
        )
    for resolution in subcell_resolutions_m:
        rows.append(
            {
                "experiment": "subcell_resolution",
                "setting": f"{resolution:g}_m",
                "building_phase_y": building_phase[0],
                "building_phase_x": building_phase[1],
                "vegetation_phase_y": vegetation_phase[0],
                "vegetation_phase_x": vegetation_phase[1],
                "subcell_resolution_m": float(resolution),
            }
        )
    return pd.DataFrame(rows)


def _trace_aggregate(
    voxel,
    config: StudyConfig,
    *,
    aggregation_factor: int,
    use_gpu: bool,
):
    if use_gpu:
        return trace_and_aggregate_directions_gpu(
            voxel,
            config.solar_directions,
            aggregation_factor=aggregation_factor,
        )
    return [
        aggregate_ray_result(item, aggregation_factor)
        for item in trace_directions(voxel, config.solar_directions)
    ]


def _equivalence_test(
    values: np.ndarray,
    margin: float,
    *,
    alpha: float = 0.05,
) -> dict[str, float | int | bool]:
    """Two one-sided t tests against a symmetric equivalence margin."""
    from scipy.stats import t

    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    if len(sample) < 2:
        return {
            "n": int(len(sample)),
            "mean": float(np.nanmean(sample)) if len(sample) else np.nan,
            "standard_error": np.nan,
            "ci90_low": np.nan,
            "ci90_high": np.nan,
            "p_lower_bound": np.nan,
            "p_upper_bound": np.nan,
            "p_equivalence": np.nan,
            "equivalent_at_0_05": False,
        }
    mean = float(np.mean(sample))
    standard_error = float(
        np.std(sample, ddof=1) / np.sqrt(len(sample))
    )
    if standard_error <= 1e-15:
        p_lower = 0.0 if mean > -margin else 1.0
        p_upper = 0.0 if mean < margin else 1.0
        half_width = 0.0
    else:
        degrees_freedom = len(sample) - 1
        lower_statistic = (mean + margin) / standard_error
        upper_statistic = (mean - margin) / standard_error
        p_lower = float(t.sf(lower_statistic, degrees_freedom))
        p_upper = float(t.cdf(upper_statistic, degrees_freedom))
        half_width = float(
            t.ppf(1.0 - alpha, degrees_freedom) * standard_error
        )
    return {
        "n": int(len(sample)),
        "mean": mean,
        "standard_error": standard_error,
        "ci90_low": mean - half_width,
        "ci90_high": mean + half_width,
        "p_lower_bound": p_lower,
        "p_upper_bound": p_upper,
        "p_equivalence": max(p_lower, p_upper),
        "equivalent_at_0_05": bool(
            p_lower < alpha and p_upper < alpha
        ),
    }


def _below_margin_test(
    values: np.ndarray,
    margin: float,
    *,
    alpha: float = 0.05,
) -> dict[str, float | int | bool]:
    """One-sided test that the mean non-negative error is below margin."""
    from scipy.stats import t

    sample = np.abs(np.asarray(values, dtype=float))
    sample = sample[np.isfinite(sample)]
    if len(sample) < 2:
        return {
            "n": int(len(sample)),
            "mean_absolute_error": (
                float(np.nanmean(sample)) if len(sample) else np.nan
            ),
            "absolute_error_standard_error": np.nan,
            "absolute_error_upper95": np.nan,
            "p_absolute_error_below_margin": np.nan,
            "accurate_at_0_05": False,
        }
    mean = float(np.mean(sample))
    standard_error = float(
        np.std(sample, ddof=1) / np.sqrt(len(sample))
    )
    if standard_error <= 1e-15:
        p_value = 0.0 if mean < margin else 1.0
        upper = mean
    else:
        degrees_freedom = len(sample) - 1
        statistic = (mean - margin) / standard_error
        p_value = float(t.cdf(statistic, degrees_freedom))
        upper = float(
            mean
            + t.ppf(1.0 - alpha, degrees_freedom)
            * standard_error
        )
    return {
        "n": int(len(sample)),
        "mean_absolute_error": mean,
        "absolute_error_standard_error": standard_error,
        "absolute_error_upper95": upper,
        "p_absolute_error_below_margin": p_value,
        "accurate_at_0_05": bool(p_value < alpha),
    }


def _reference_and_coarse(
    config: StudyConfig,
    morphology: str,
    *,
    use_gpu: bool,
):
    synthetic = config.raw.get("synthetic", {})
    domain_size_m = float(synthetic.get("domain_size_m", 2000.0))
    reference_resolution_m = float(
        synthetic.get("reference_resolution_m", 10.0)
    )
    reference_vertical_m = float(
        synthetic.get("reference_vertical_resolution_m", 5.0)
    )
    fine = generate_fine_scene(
        morphology,
        domain_size_m=domain_size_m,
        resolution_m=reference_resolution_m,
        rng=np.random.default_rng(config.random_seed),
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
        building_phase=config.occupancy.building_phase,
        vegetation_phase=config.occupancy.vegetation_phase,
        rng=np.random.default_rng(config.random_seed),
    )
    reference = _trace_aggregate(
        reference_voxel,
        config,
        aggregation_factor=reference_grid.subcells_per_evaluation,
        use_gpu=use_gpu,
    )
    return reference, coarse


def _save_sensitivity_figure(summary: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(15.5, 4.8),
        constrained_layout=True,
    )
    experiments = (
        ("common_translation", "Common Bayer translation"),
        ("relative_vegetation_phase", "Vegetation phase relative to building"),
    )
    phase_values = summary[
        summary["experiment"].isin([item[0] for item in experiments])
    ]["rmse"]
    phase_min = float(phase_values.min())
    phase_max = float(phase_values.max())
    image = None
    for axis, (experiment, title) in zip(axes[:2], experiments, strict=True):
        subset = summary[summary["experiment"] == experiment]
        matrix = np.full((8, 8), np.nan, dtype=float)
        if experiment == "common_translation":
            y_field, x_field = "building_phase_y", "building_phase_x"
        else:
            y_field, x_field = "vegetation_phase_y", "vegetation_phase_x"
        for row in subset.itertuples(index=False):
            matrix[int(getattr(row, y_field)), int(getattr(row, x_field))] = (
                float(row.rmse)
            )
        image = axis.imshow(
            matrix,
            cmap="viridis",
            origin="upper",
            vmin=phase_min,
            vmax=phase_max,
        )
        axis.set_title(title)
        axis.set_xlabel("Phase x")
        axis.set_ylabel("Phase y")
        axis.set_xticks(range(8))
        axis.set_yticks(range(8))
    if image is not None:
        figure.colorbar(
            image,
            ax=axes[:2],
            label="Mean RMSE of blocked fraction",
            shrink=0.82,
        )

    resolution = summary[
        summary["experiment"] == "subcell_resolution"
    ].sort_values("subcell_resolution_m")
    axis = axes[2]
    axis.plot(
        resolution["subcell_resolution_m"],
        resolution["rmse"],
        color="#2E4780",
        marker="o",
        label="RMSE",
    )
    axis.plot(
        resolution["subcell_resolution_m"],
        resolution["mae"],
        color="#CC6F47",
        marker="s",
        label="MAE",
    )
    axis.set_title("Horizontal subcell resolution")
    axis.set_xlabel("Subcell resolution (m)")
    axis.set_ylabel("Blocked-fraction error")
    axis.grid(False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#000000")
    axis.tick_params(colors="#000000")
    axis.legend(frameon=False)
    figure.suptitle(
        "Bayer-setting sensitivity under a controlled compact-city scene",
        fontsize=15,
        fontweight="bold",
    )
    figure.savefig(path, dpi=600, facecolor="white")
    plt.close(figure)


def run_bayer_settings_sensitivity(
    config: StudyConfig,
    *,
    use_gpu: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run phase-origin, relative-phase, and resolution sensitivity tests."""
    output = config.output_directory / "bayer_settings_sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    sensitivity_cfg = config.raw.get("sensitivity", {})
    resolutions = tuple(
        float(value)
        for value in sensitivity_cfg.get(
            "subcell_resolutions_m",
            [10.0, 20.0, 25.0, 50.0],
        )
    )
    design = bayer_sensitivity_design(
        building_phase=config.occupancy.building_phase,
        vegetation_phase=config.occupancy.vegetation_phase,
        subcell_resolutions_m=resolutions,
    )
    design.to_csv(output / "bayer_setting_design.csv", index=False)
    morphology = str(
        config.raw.get("synthetic", {}).get(
            "phase_morphology",
            "compact",
        )
    )
    reference, coarse = _reference_and_coarse(
        config,
        morphology,
        use_gpu=use_gpu,
    )
    rows: list[dict[str, float | int | str]] = []
    for setting in design.itertuples(index=False):
        resolution = (
            config.grid.subcell_resolution_m
            if np.isnan(setting.subcell_resolution_m)
            else float(setting.subcell_resolution_m)
        )
        grid = GridSpec(
            coarse_resolution_m=config.grid.coarse_resolution_m,
            subcell_resolution_m=resolution,
            vertical_resolution_m=config.grid.vertical_resolution_m,
            evaluation_resolution_m=config.grid.evaluation_resolution_m,
        )
        started = perf_counter()
        voxel = voxelize_scene(
            coarse,
            grid,
            config.physics,
            building_method="bayer",
            vegetation_method="bayer",
            building_phase=(
                int(setting.building_phase_y),
                int(setting.building_phase_x),
            ),
            vegetation_phase=(
                int(setting.vegetation_phase_y),
                int(setting.vegetation_phase_x),
            ),
            rng=np.random.default_rng(config.random_seed),
        )
        estimate = _trace_aggregate(
            voxel,
            config,
            aggregation_factor=grid.subcells_per_evaluation,
            use_gpu=use_gpu,
        )
        setting_rows = _metrics_rows(
            morphology,
            "bayer",
            reference,
            estimate,
            runtime_s=perf_counter() - started,
        )
        for row in setting_rows:
            row.update(
                {
                    "experiment": setting.experiment,
                    "setting": setting.setting,
                    "building_phase_y": int(setting.building_phase_y),
                    "building_phase_x": int(setting.building_phase_x),
                    "vegetation_phase_y": int(setting.vegetation_phase_y),
                    "vegetation_phase_x": int(setting.vegetation_phase_x),
                    "subcell_resolution_m": resolution,
                }
            )
        rows.extend(setting_rows)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "bayer_setting_direction_metrics.csv", index=False)
    summary = (
        metrics.groupby(
            [
                "experiment",
                "setting",
                "building_phase_y",
                "building_phase_x",
                "vegetation_phase_y",
                "vegetation_phase_x",
                "subcell_resolution_m",
            ],
            as_index=False,
        )
        .agg(
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            bias=("bias", "mean"),
            correlation=("correlation", "mean"),
            wasserstein=("wasserstein", "mean"),
            fss_3=("fss_3", "mean"),
            runtime_s=("runtime_s", "mean"),
        )
    )
    summary.to_csv(output / "bayer_setting_summary.csv", index=False)
    ranges = (
        summary.groupby("experiment", as_index=False)
        .agg(
            settings=("setting", "count"),
            rmse_mean=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
            rmse_min=("rmse", "min"),
            rmse_max=("rmse", "max"),
            fss_3_mean=("fss_3", "mean"),
            fss_3_min=("fss_3", "min"),
            fss_3_max=("fss_3", "max"),
        )
    )
    ranges.to_csv(output / "bayer_sensitivity_ranges.csv", index=False)
    _save_sensitivity_figure(
        summary,
        output / "bayer_settings_sensitivity.png",
    )
    return summary, ranges


def _save_multiscale_metrics_figure(
    summary: pd.DataFrame,
    path: Path,
) -> None:
    sns.set_theme(
        style="white",
        rc={
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "axes.grid": False,
        },
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    figure.patch.set_facecolor("#FCFCFD")
    for axis in axes:
        axis.set_facecolor("#FFFFFF")

    long_metrics = summary.melt(
        id_vars=["nominal_resolution_m"],
        value_vars=["rmse", "mae"],
        var_name="metric",
        value_name="error",
    )
    palette = {"rmse": "#2E4780", "mae": "#CC6F47"}
    sns.lineplot(
        data=long_metrics,
        x="nominal_resolution_m",
        y="error",
        hue="metric",
        style="metric",
        markers={"rmse": "o", "mae": "s"},
        dashes=False,
        palette=palette,
        linewidth=1.8,
        markersize=8,
        ax=axes[0],
    )
    axes[0].set_xscale("log")
    axes[0].set_xticks(summary["nominal_resolution_m"])
    axes[0].set_xticklabels(
        [f"{value:g}" for value in summary["nominal_resolution_m"]]
    )
    axes[0].set_xlabel("Nominal Bayer resolution (m)")
    axes[0].set_ylabel("Blocked-fraction error")
    axes[0].legend(title="", frameon=False)
    for metric, color in (("rmse", "#2E4780"), ("mae", "#CC6F47")):
        deviation_field = f"{metric}_sd"
        if deviation_field in summary.columns:
            axes[0].errorbar(
                summary["nominal_resolution_m"],
                summary[metric],
                yerr=summary[deviation_field].fillna(0.0),
                fmt="none",
                ecolor=color,
                elinewidth=1.0,
                capsize=3,
                alpha=0.75,
            )

    sns.lineplot(
        data=summary,
        x="nominal_resolution_m",
        y="runtime_s",
        color="#A3BEFA",
        marker="o",
        markeredgecolor="#2E4780",
        markerfacecolor="#A3BEFA",
        linewidth=1.8,
        markersize=8,
        ax=axes[1],
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xticks(summary["nominal_resolution_m"])
    axes[1].set_xticklabels(
        [f"{value:g}" for value in summary["nominal_resolution_m"]]
    )
    axes[1].set_xlabel("Nominal Bayer resolution (m)")
    axes[1].set_ylabel("Runtime for nine directions (s)")
    for row in summary.itertuples(index=False):
        axes[1].annotate(
            f"{row.runtime_s:.3f} s",
            (row.nominal_resolution_m, row.runtime_s),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color="#464C55",
        )

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#000000")
        axis.tick_params(colors="#000000")
        axis.grid(False)
    figure.text(
        0.075,
        0.965,
        "Bayer multi-scale comparison",
        fontsize=16,
        fontweight="bold",
        color="#1F2430",
        va="top",
    )
    figure.text(
        0.075,
        0.91,
        "Mean and cross-morphology SD for high-rise, compact, green and arid "
        "scenes; 30 m uses 17 subdivisions per 500 m cell (29.41 m actual).",
        fontsize=10.5,
        color="#6F768A",
        va="top",
    )
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.18,
        top=0.80,
        wspace=0.28,
    )
    figure.savefig(path, dpi=600, facecolor=figure.get_facecolor())
    plt.close(figure)


def _save_multiscale_maps_figure(
    reference: list,
    estimates: dict[float, list],
    effective_resolutions: dict[float, float],
    reference_resolution_m: float,
    path: Path,
) -> None:
    target_azimuth = 180.0
    target_elevation = 35.0
    index = min(
        range(len(reference)),
        key=lambda item: (
            abs(reference[item].azimuth_deg - target_azimuth)
            + abs(reference[item].elevation_deg - target_elevation)
        ),
    )
    reference_map = reference[index].combined_blocked
    nominal_scales = sorted(estimates)
    column_count = len(nominal_scales) + 1
    figure, axes = plt.subplots(
        2,
        column_count,
        figsize=(3.45 * column_count, 7.0),
        constrained_layout=False,
        squeeze=False,
    )
    figure.patch.set_facecolor("#FCFCFD")
    maps = [reference_map] + [
        estimates[scale][index].combined_blocked
        for scale in nominal_scales
    ]
    titles = [f"{reference_resolution_m:g} m explicit reference"] + [
        (
            f"{scale:g} m nominal Bayer\n"
            f"({effective_resolutions[scale]:.2f} m actual)"
        )
        for scale in nominal_scales
    ]
    image = None
    for axis, values, title in zip(axes[0], maps, titles, strict=True):
        image = axis.imshow(values, vmin=0.0, vmax=1.0, cmap="magma")
        axis.set_title(title, fontsize=10.5)
        axis.set_xticks([])
        axis.set_yticks([])
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0.02,
        0.92,
        "Signed error maps",
        fontsize=13,
        fontweight="bold",
        color="#1F2430",
        transform=axes[1, 0].transAxes,
    )
    axes[1, 0].text(
        0.02,
        0.75,
        "Estimate minus reference\nat the common 100 m grid.",
        fontsize=10.5,
        color="#6F768A",
        transform=axes[1, 0].transAxes,
        va="top",
    )
    max_error = max(
        float(np.max(np.abs(values - reference_map)))
        for values in maps[1:]
    )
    error_image = None
    for axis, scale, values in zip(
        axes[1, 1:],
        nominal_scales,
        maps[1:],
        strict=True,
    ):
        error_image = axis.imshow(
            values - reference_map,
            vmin=-max_error,
            vmax=max_error,
            cmap="coolwarm",
        )
        axis.set_title(f"{scale:g} m signed error", fontsize=10.5)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.text(
        0.055,
        0.975,
        "Spatial response across Bayer resolutions",
        fontsize=16,
        fontweight="bold",
        color="#1F2430",
        va="top",
    )
    figure.text(
        0.055,
        0.93,
        "Compact-city example; standardized direction: azimuth 180°, "
        "elevation 35°.",
        fontsize=10.5,
        color="#6F768A",
        va="top",
    )
    figure.subplots_adjust(
        left=0.055,
        right=0.89,
        bottom=0.06,
        top=0.86,
        wspace=0.16,
        hspace=0.28,
    )
    if image is not None:
        top_colorbar_axis = figure.add_axes([0.915, 0.55, 0.012, 0.27])
        figure.colorbar(
            image,
            cax=top_colorbar_axis,
            label="Combined blocked fraction",
        )
    if error_image is not None:
        error_colorbar_axis = figure.add_axes([0.915, 0.12, 0.012, 0.27])
        figure.colorbar(
            error_image,
            cax=error_colorbar_axis,
            label="Signed blocked-fraction error",
        )
    figure.savefig(path, dpi=600, facecolor=figure.get_facecolor())
    plt.close(figure)


def run_bayer_multiscale_comparison(
    config: StudyConfig,
    *,
    use_gpu: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare nominal 1, 5, 10 and 30 m Bayer grids at common 100 m."""
    output = config.output_directory / "bayer_multiscale"
    output.mkdir(parents=True, exist_ok=True)
    multiscale = config.raw.get("multiscale", {})
    nominal_resolutions = tuple(
        float(value)
        for value in multiscale.get(
            "nominal_resolutions_m",
            [1.0, 5.0, 10.0, 30.0],
        )
    )
    domain_size_m = float(multiscale.get("domain_size_m", 1000.0))
    reference_resolution_m = float(
        multiscale.get("reference_resolution_m", 5.0)
    )
    morphologies = tuple(
        str(value)
        for value in multiscale.get(
            "morphologies",
            ["highrise", "compact", "green", "arid"],
        )
    )
    display_morphology = str(
        multiscale.get("display_morphology", "compact")
    )
    if display_morphology not in morphologies:
        raise ValueError(
            "display_morphology must be included in multiscale.morphologies."
        )
    design = bayer_multiscale_design(
        coarse_resolution_m=config.grid.coarse_resolution_m,
        nominal_resolutions_m=nominal_resolutions,
    )
    design.to_csv(output / "bayer_multiscale_design.csv", index=False)

    reference_grid = GridSpec(
        coarse_resolution_m=reference_resolution_m,
        subcell_resolution_m=reference_resolution_m,
        vertical_resolution_m=config.grid.vertical_resolution_m,
        evaluation_resolution_m=config.grid.evaluation_resolution_m,
    )
    rows: list[dict[str, float | int | str]] = []
    display_reference = None
    display_estimates: dict[float, list] = {}
    effective_resolutions: dict[float, float] = {}
    for morphology_index, morphology in enumerate(morphologies):
        morphology_seed = config.random_seed + morphology_index * 1000
        fine = generate_fine_scene(
            morphology,
            domain_size_m=domain_size_m,
            resolution_m=reference_resolution_m,
            rng=np.random.default_rng(morphology_seed),
        )
        coarse = coarsen_fine_scene(
            fine,
            fine_resolution_m=reference_resolution_m,
            coarse_resolution_m=config.grid.coarse_resolution_m,
        )
        reference_voxel = voxelize_scene(
            fine,
            reference_grid,
            replace(config.physics, lai_is_area_mean=False),
            building_phase=config.occupancy.building_phase,
            vegetation_phase=config.occupancy.vegetation_phase,
            rng=np.random.default_rng(morphology_seed),
        )
        reference = _trace_aggregate(
            reference_voxel,
            config,
            aggregation_factor=reference_grid.subcells_per_evaluation,
            use_gpu=use_gpu,
        )
        if morphology == display_morphology:
            display_reference = reference

        for setting in design.itertuples(index=False):
            effective = float(setting.effective_resolution_m)
            grid = GridSpec(
                coarse_resolution_m=config.grid.coarse_resolution_m,
                subcell_resolution_m=effective,
                vertical_resolution_m=config.grid.vertical_resolution_m,
                evaluation_resolution_m=effective,
            )
            started = perf_counter()
            voxel = voxelize_scene(
                coarse,
                grid,
                config.physics,
                building_method="bayer",
                vegetation_method="bayer",
                building_phase=config.occupancy.building_phase,
                vegetation_phase=config.occupancy.vegetation_phase,
                rng=np.random.default_rng(morphology_seed),
            )
            native = _trace_aggregate(
                voxel,
                config,
                aggregation_factor=1,
                use_gpu=use_gpu,
            )
            estimate = [
                resample_ray_result(
                    item,
                    source_resolution_m=effective,
                    target_resolution_m=config.grid.evaluation_resolution_m,
                )
                for item in native
            ]
            runtime_s = perf_counter() - started
            nominal = float(setting.nominal_resolution_m)
            effective_resolutions[nominal] = effective
            if morphology == display_morphology:
                display_estimates[nominal] = estimate
            setting_rows = _metrics_rows(
                morphology,
                f"bayer_{nominal:g}m",
                reference,
                estimate,
                runtime_s=runtime_s,
            )
            native_receivers = int(voxel.ny * voxel.nx)
            voxel_memory_mb = (
                voxel.terrain.nbytes
                + voxel.building.nbytes
                + voxel.vegetation_tau.nbytes
                + voxel.ground_top_index.nbytes
                + voxel.receiver_top_index.nbytes
            ) / (1024.0**2)
            for row in setting_rows:
                row.update(
                    {
                        "nominal_resolution_m": nominal,
                        "effective_resolution_m": effective,
                        "resolution_deviation_pct": float(
                            setting.resolution_deviation_pct
                        ),
                        "subcells_per_coarse": int(
                            setting.subcells_per_coarse
                        ),
                        "native_receivers": native_receivers,
                        "voxel_memory_mb": voxel_memory_mb,
                    }
                )
            rows.extend(setting_rows)
            np.savez_compressed(
                output / (
                    f"{morphology}_bayer_{nominal:g}m_100m_fields.npz"
                ),
                combined_blocked=np.stack(
                    [item.combined_blocked for item in estimate]
                ),
                morphology=morphology,
                nominal_resolution_m=nominal,
                effective_resolution_m=effective,
                evaluation_resolution_m=config.grid.evaluation_resolution_m,
                azimuth_deg=np.array(
                    [item.azimuth_deg for item in estimate],
                    dtype=np.float32,
                ),
                elevation_deg=np.array(
                    [item.elevation_deg for item in estimate],
                    dtype=np.float32,
                ),
            )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(
        output / "bayer_multiscale_direction_metrics.csv",
        index=False,
    )
    morphology_summary = (
        metrics.groupby(
            [
                "morphology",
                "nominal_resolution_m",
                "effective_resolution_m",
                "resolution_deviation_pct",
                "subcells_per_coarse",
                "native_receivers",
                "voxel_memory_mb",
            ],
            as_index=False,
        )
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
        .sort_values("nominal_resolution_m")
    )
    morphology_summary.to_csv(
        output / "bayer_multiscale_morphology_summary.csv",
        index=False,
    )
    summary = (
        morphology_summary.groupby(
            [
                "nominal_resolution_m",
                "effective_resolution_m",
                "resolution_deviation_pct",
                "subcells_per_coarse",
                "native_receivers",
            ],
            as_index=False,
        )
        .agg(
            morphology_count=("morphology", "count"),
            voxel_memory_mb=("voxel_memory_mb", "mean"),
            voxel_memory_max_mb=("voxel_memory_mb", "max"),
            mae=("mae", "mean"),
            mae_sd=("mae", "std"),
            rmse=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
            bias=("bias", "mean"),
            correlation=("correlation", "mean"),
            wasserstein=("wasserstein", "mean"),
            fss_1=("fss_1", "mean"),
            fss_3=("fss_3", "mean"),
            runtime_s=("runtime_s", "mean"),
            runtime_sd=("runtime_s", "std"),
        )
        .sort_values("nominal_resolution_m")
    )
    summary.to_csv(
        output / "bayer_multiscale_summary.csv",
        index=False,
    )
    _save_multiscale_metrics_figure(
        summary,
        output / "bayer_multiscale_metrics.png",
    )
    if display_reference is None or len(display_estimates) != len(design):
        raise RuntimeError("Display morphology results were not generated.")
    _save_multiscale_maps_figure(
        display_reference,
        display_estimates,
        effective_resolutions,
        reference_resolution_m,
        output / "bayer_multiscale_maps.png",
    )
    return metrics, summary


def _save_total_dose_accuracy_figure(
    summary: pd.DataFrame,
    margin: float,
    path: Path,
) -> None:
    """Plot city-scale dose error by method and nominal resolution."""
    apply_nature_style(font_size=8.0)
    figure, axis = plt.subplots(figsize=(7.2, 3.75))
    method_order = [
        "bayer",
        "blue_noise",
        "threshold",
        "bernoulli_ensemble",
        "continuous",
    ]
    styles = {
        "bayer": ("o", "-"),
        "blue_noise": ("X", "--"),
        "threshold": ("s", ":"),
        "bernoulli_ensemble": ("P", "-."),
        "continuous": ("D", (0, (5, 2))),
    }
    for method in method_order:
        frame = (
            summary[summary["method"] == method]
            .sort_values("resolution_m")
        )
        marker, line_style = styles[method]
        axis.plot(
            frame["resolution_m"],
            frame["mean_absolute_total_dose_error"],
            color=METHOD_COLORS[method],
            marker=marker,
            linestyle=line_style,
            linewidth=1.55,
            markersize=5.0,
            markeredgecolor="white",
            markeredgewidth=0.55,
            label=METHOD_LABELS[method],
        )
    axis.axhline(
        margin,
        color=MUTED_TEXT_COLOR,
        linestyle="--",
        linewidth=1.0,
        label=f"Accuracy margin ({margin:.2f})",
    )
    axis.set_xticks(sorted(summary["resolution_m"].unique()))
    axis.set_xlabel("Subgrid resolution (m)")
    axis.set_ylabel("Mean absolute city-wide shade-dose error")
    axis.set_title(
        "City-wide shade-dose reconstruction error",
        loc="left",
        fontweight="bold",
        pad=7,
    )
    axis.set_ylim(
        0.0,
        float(summary["mean_absolute_total_dose_error"].max()) * 1.08,
    )
    axis.grid(False)
    axis.tick_params(direction="out")
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=3,
        handlelength=2.4,
        columnspacing=1.25,
    )
    figure.subplots_adjust(
        left=0.11,
        right=0.99,
        bottom=0.17,
        top=0.76,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure_bundle(figure, path, dpi=600)
    plt.close(figure)


def run_total_dose_accuracy_benchmark(
    config: StudyConfig,
    *,
    use_gpu: bool = True,
    render_figure: bool = True,
) -> dict[str, pd.DataFrame]:
    """Test city-wide shade-dose accuracy at 5, 25, 50 and 100 m.

    The primary unit is one morphology after averaging the pre-specified
    solar directions. Pixel-scale metrics remain secondary diagnostics.
    """
    from scipy.stats import wilcoxon

    output = config.output_directory / "total_dose_accuracy"
    output.mkdir(parents=True, exist_ok=True)
    settings = config.raw.get("total_dose_accuracy", {})
    resolutions = tuple(
        float(value)
        for value in settings.get(
            "resolutions_m",
            [5.0, 25.0, 50.0, 100.0],
        )
    )
    if resolutions != (5.0, 25.0, 50.0, 100.0):
        raise ValueError(
            "The confirmatory total-dose benchmark requires "
            "5, 25, 50 and 100 m resolutions in that order."
        )
    domain_size_m = float(settings.get("domain_size_m", 1000.0))
    reference_resolution_m = float(
        settings.get("reference_resolution_m", 5.0)
    )
    if reference_resolution_m > min(resolutions):
        raise ValueError(
            "The high-resolution reference cannot be coarser than the "
            "finest confirmatory subgrid resolution."
        )
    morphologies = tuple(
        str(value)
        for value in settings.get(
            "morphologies",
            ["highrise", "compact", "green", "arid"],
        )
    )
    replicates = int(settings.get("replicates_per_morphology", 8))
    if replicates < 1:
        raise ValueError(
            "replicates_per_morphology must be at least one."
        )
    repeats = int(settings.get("bernoulli_repeats", 20))
    margin = float(
        settings.get("equivalence_margin_absolute", 0.02)
    )
    if margin <= 0.0:
        raise ValueError("The equivalence margin must be positive.")

    reference_grid = GridSpec(
        coarse_resolution_m=reference_resolution_m,
        subcell_resolution_m=reference_resolution_m,
        vertical_resolution_m=config.grid.vertical_resolution_m,
        evaluation_resolution_m=config.grid.evaluation_resolution_m,
    )
    direction_rows: list[dict[str, float | int | str]] = []
    for morphology_index, morphology in enumerate(morphologies):
        for replicate_index in range(replicates):
            morphology_seed = (
                config.random_seed
                + morphology_index * 10_000
                + replicate_index * 100
            )
            simulated_city_id = (
                f"{morphology}_{replicate_index + 1:02d}"
            )
            fine = generate_fine_scene(
                morphology,
                domain_size_m=domain_size_m,
                resolution_m=reference_resolution_m,
                rng=np.random.default_rng(morphology_seed),
            )
            coarse = coarsen_fine_scene(
                fine,
                fine_resolution_m=reference_resolution_m,
                coarse_resolution_m=config.grid.coarse_resolution_m,
            )
            reference_voxel = voxelize_scene(
                fine,
                reference_grid,
                replace(config.physics, lai_is_area_mean=False),
                building_method="bayer",
                vegetation_method="bayer",
                building_phase=config.occupancy.building_phase,
                vegetation_phase=config.occupancy.vegetation_phase,
                rng=np.random.default_rng(morphology_seed),
            )
            reference = _trace_aggregate(
                reference_voxel,
                config,
                aggregation_factor=(
                    reference_grid.subcells_per_evaluation
                ),
                use_gpu=use_gpu,
            )

            for resolution in resolutions:
                grid = GridSpec(
                    coarse_resolution_m=(
                        config.grid.coarse_resolution_m
                    ),
                    subcell_resolution_m=resolution,
                    vertical_resolution_m=(
                        config.grid.vertical_resolution_m
                    ),
                    evaluation_resolution_m=(
                        config.grid.evaluation_resolution_m
                    ),
                )
                setting_config = replace(config, grid=grid)
                estimates: dict[str, list] = {}
                runtimes: dict[str, float] = {}
                for method in ("bayer", "blue_noise", "threshold"):
                    started = perf_counter()
                    voxel = voxelize_scene(
                        coarse,
                        grid,
                        config.physics,
                        building_method=method,
                        vegetation_method=method,
                        building_phase=(
                            config.occupancy.building_phase
                        ),
                        vegetation_phase=(
                            config.occupancy.vegetation_phase
                        ),
                        rng=np.random.default_rng(morphology_seed),
                    )
                    estimates[method] = _trace_aggregate(
                        voxel,
                        setting_config,
                        aggregation_factor=(
                            grid.subcells_per_evaluation
                        ),
                        use_gpu=use_gpu,
                    )
                    runtimes[method] = perf_counter() - started

                started = perf_counter()
                realizations = []
                for repeat_index in range(repeats):
                    voxel = voxelize_scene(
                        coarse,
                        grid,
                        config.physics,
                        building_method="bernoulli",
                        vegetation_method="bernoulli",
                        building_phase=(
                            config.occupancy.building_phase
                        ),
                        vegetation_phase=(
                            config.occupancy.vegetation_phase
                        ),
                        rng=np.random.default_rng(
                            morphology_seed + repeat_index + 1
                        ),
                    )
                    realizations.append(
                        _trace_aggregate(
                            voxel,
                            setting_config,
                            aggregation_factor=(
                                grid.subcells_per_evaluation
                            ),
                            use_gpu=use_gpu,
                        )
                    )
                estimates["bernoulli_ensemble"] = _mean_results(
                    realizations
                )
                runtimes["bernoulli_ensemble"] = (
                    perf_counter() - started
                )

                started = perf_counter()
                estimates["continuous"] = _continuous_results(
                    setting_config,
                    coarse,
                )
                runtimes["continuous"] = perf_counter() - started

                for method, estimate in estimates.items():
                    method_rows = _metrics_rows(
                        morphology,
                        method,
                        reference,
                        estimate,
                        runtime_s=runtimes[method],
                    )
                    for row, reference_result, estimate_result in zip(
                        method_rows,
                        reference,
                        estimate,
                        strict=True,
                    ):
                        reference_dose = float(
                            np.mean(
                                reference_result.combined_blocked
                            )
                        )
                        estimated_dose = float(
                            np.mean(
                                estimate_result.combined_blocked
                            )
                        )
                        row.update(
                            {
                                "simulated_city_id": (
                                    simulated_city_id
                                ),
                                "replicate": replicate_index + 1,
                                "resolution_m": resolution,
                                "reference_total_dose": (
                                    reference_dose
                                ),
                                "estimated_total_dose": (
                                    estimated_dose
                                ),
                                "total_dose_error": (
                                    estimated_dose
                                    - reference_dose
                                ),
                                "absolute_total_dose_error": abs(
                                    estimated_dose
                                    - reference_dose
                                ),
                            }
                        )
                    direction_rows.extend(method_rows)

    direction_metrics = pd.DataFrame(direction_rows)
    direction_metrics.to_csv(
        output / "total_dose_direction_metrics.csv",
        index=False,
    )
    integrated = (
        direction_metrics.groupby(
            [
                "simulated_city_id",
                "morphology",
                "replicate",
                "resolution_m",
                "method",
            ],
            as_index=False,
        )
        .agg(
            direction_count=("azimuth_deg", "size"),
            reference_total_dose=("reference_total_dose", "mean"),
            estimated_total_dose=("estimated_total_dose", "mean"),
            pixel_mae=("mae", "mean"),
            pixel_rmse=("rmse", "mean"),
            pixel_fss_3=("fss_3", "mean"),
            runtime_s=("runtime_s", "mean"),
        )
    )
    integrated["total_dose_error"] = (
        integrated["estimated_total_dose"]
        - integrated["reference_total_dose"]
    )
    integrated["absolute_total_dose_error"] = integrated[
        "total_dose_error"
    ].abs()
    integrated.to_csv(
        output / "total_dose_integrated_metrics.csv",
        index=False,
    )

    accuracy = (
        integrated.groupby(["resolution_m", "method"], as_index=False)
        .agg(
            n_city_scenes=("simulated_city_id", "size"),
            mean_total_dose_error=("total_dose_error", "mean"),
            mean_absolute_total_dose_error=(
                "absolute_total_dose_error",
                "mean",
            ),
            maximum_absolute_total_dose_error=(
                "absolute_total_dose_error",
                "max",
            ),
            mean_pixel_rmse=("pixel_rmse", "mean"),
            mean_pixel_fss_3=("pixel_fss_3", "mean"),
        )
        .sort_values(["resolution_m", "method"])
    )
    accuracy["within_margin_fraction"] = (
        integrated.assign(
            within=lambda frame: (
                frame["absolute_total_dose_error"] <= margin
            )
        )
        .groupby(["resolution_m", "method"])["within"]
        .mean()
        .reindex(
            pd.MultiIndex.from_frame(
                accuracy[["resolution_m", "method"]]
            )
        )
        .to_numpy()
    )
    accuracy["equivalence_margin_absolute"] = margin
    accuracy.to_csv(
        output / "total_dose_accuracy_summary.csv",
        index=False,
    )

    equivalence_rows = []
    for (resolution, method), frame in integrated.groupby(
        ["resolution_m", "method"],
        sort=False,
    ):
        result = _equivalence_test(
            frame["total_dose_error"].to_numpy(),
            margin,
        )
        accuracy_result = _below_margin_test(
            frame["absolute_total_dose_error"].to_numpy(),
            margin,
        )
        equivalence_rows.append(
            {
                "resolution_m": resolution,
                "method": method,
                "equivalence_margin_absolute": margin,
                **result,
                **{
                    key: value
                    for key, value in accuracy_result.items()
                    if key != "n"
                },
            }
        )
    equivalence = pd.DataFrame(equivalence_rows)
    equivalence.to_csv(
        output / "total_dose_equivalence_tests.csv",
        index=False,
    )

    comparison_rows = []
    baselines = (
        "blue_noise",
        "threshold",
        "bernoulli_ensemble",
        "continuous",
    )
    scopes: list[tuple[str, float | str, pd.DataFrame]] = [
        (f"{resolution:g}m", resolution, frame)
        for resolution, frame in integrated.groupby(
            "resolution_m",
            sort=True,
        )
    ]
    scopes.append(("pooled_resolutions", "pooled", integrated))
    for scope, resolution, frame in scopes:
        wide = frame.pivot(
            index=["simulated_city_id", "resolution_m"],
            columns="method",
            values="absolute_total_dose_error",
        )
        for baseline in baselines:
            advantage = wide[baseline] - wide["bayer"]
            nonzero = advantage[np.abs(advantage) > 1e-12]
            p_value = (
                float(
                    wilcoxon(
                        nonzero,
                        alternative="greater",
                        zero_method="wilcox",
                    ).pvalue
                )
                if len(nonzero)
                else 1.0
            )
            comparison_rows.append(
                {
                    "scope": scope,
                    "resolution_m": resolution,
                    "baseline": baseline,
                    "n_paired_units": len(advantage),
                    "bayer_mean_absolute_error": float(
                        wide["bayer"].mean()
                    ),
                    "baseline_mean_absolute_error": float(
                        wide[baseline].mean()
                    ),
                    "median_bayer_advantage": float(
                        advantage.median()
                    ),
                    "bayer_win_rate": float(
                        np.mean(advantage > 1e-12)
                    ),
                    "p_bayer_better": p_value,
                    "supports_bayer_superiority_at_0_05": bool(
                        advantage.median() > 0.0 and p_value < 0.05
                    ),
                }
            )
    comparisons = pd.DataFrame(comparison_rows)
    comparisons.to_csv(
        output / "total_dose_method_comparisons.csv",
        index=False,
    )

    scale_decisions = (
        comparisons[comparisons["resolution_m"] != "pooled"]
        .groupby("resolution_m", as_index=False)
        .agg(
            baseline_count=("baseline", "size"),
            baselines_supported=(
                "supports_bayer_superiority_at_0_05",
                "sum",
            ),
            supports_h1_at_scale=(
                "supports_bayer_superiority_at_0_05",
                "all",
            ),
        )
        .sort_values("resolution_m")
    )
    scale_decisions["required_baseline_count"] = len(baselines)
    overall_support = bool(
        len(scale_decisions) == len(resolutions)
        and scale_decisions["supports_h1_at_scale"].all()
    )
    h1_decision = pd.concat(
        [
            scale_decisions.assign(scope="resolution"),
            pd.DataFrame(
                [
                    {
                        "resolution_m": "all_scales",
                        "baseline_count": int(
                            scale_decisions["baseline_count"].sum()
                        ),
                        "baselines_supported": int(
                            scale_decisions[
                                "baselines_supported"
                            ].sum()
                        ),
                        "supports_h1_at_scale": overall_support,
                        "required_baseline_count": (
                            len(baselines) * len(resolutions)
                        ),
                        "scope": "intersection_union_h1",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    h1_decision.to_csv(
        output / "total_dose_h1_decision.csv",
        index=False,
    )

    bayer = integrated[integrated["method"] == "bayer"].pivot(
        index="simulated_city_id",
        columns="resolution_m",
        values="absolute_total_dose_error",
    )
    robustness_rows = []
    from itertools import combinations

    for lower, upper in combinations(resolutions, 2):
        difference = bayer[upper] - bayer[lower]
        result = _equivalence_test(difference.to_numpy(), margin)
        robustness_rows.append(
            {
                "lower_resolution_m": lower,
                "upper_resolution_m": upper,
                "contrast": (
                    "upper minus lower absolute total-dose error"
                ),
                "equivalence_margin_absolute": margin,
                **result,
            }
        )
    robustness = pd.DataFrame(robustness_rows)
    robustness.to_csv(
        output / "total_dose_resolution_robustness.csv",
        index=False,
    )
    if render_figure:
        _save_total_dose_accuracy_figure(
            accuracy,
            margin,
            output / "total_dose_accuracy.png",
        )
    return {
        "direction_metrics": direction_metrics,
        "integrated": integrated,
        "accuracy": accuracy,
        "equivalence": equivalence,
        "comparisons": comparisons,
        "h1_decision": h1_decision,
        "robustness": robustness,
    }


def _directional_anisotropy_metrics(
    azimuth_deg: np.ndarray,
    reference_dose: np.ndarray,
    estimated_dose: np.ndarray,
) -> dict[str, float]:
    """Summarize excess fourfold anisotropy against a matched reference."""
    azimuth = np.asarray(azimuth_deg, dtype=float)
    reference = np.asarray(reference_dose, dtype=float)
    estimate = np.asarray(estimated_dose, dtype=float)
    if not (
        len(azimuth) == len(reference) == len(estimate)
        and len(azimuth) >= 8
    ):
        raise ValueError("Directional arrays must share at least 8 values.")

    def harmonic_ratio(values: np.ndarray) -> float:
        centered = values - np.mean(values)
        power = np.abs(np.fft.rfft(centered)) ** 2
        frequencies = np.arange(len(power))
        valid = frequencies >= 1
        target = valid & (frequencies % 4 == 0)
        denominator = float(power[valid].sum())
        return (
            float(power[target].sum() / denominator)
            if denominator > 1e-15
            else 0.0
        )

    def axis_diagonal_contrast(values: np.ndarray) -> float:
        axis = np.isclose(np.mod(azimuth, 90.0), 0.0)
        diagonal = np.isclose(np.mod(azimuth - 45.0, 90.0), 0.0)
        return float(np.mean(values[axis]) - np.mean(values[diagonal]))

    error = estimate - reference
    reference_ar = harmonic_ratio(reference)
    estimate_ar = harmonic_ratio(estimate)
    reference_ad = axis_diagonal_contrast(reference)
    estimate_ad = axis_diagonal_contrast(estimate)
    return {
        "reference_ar": reference_ar,
        "estimated_ar": estimate_ar,
        "delta_ar": estimate_ar - reference_ar,
        "error_harmonic_ratio": harmonic_ratio(error),
        "reference_ad": reference_ad,
        "estimated_ad": estimate_ad,
        "delta_ad": estimate_ad - reference_ad,
        "direction_rmse": float(np.sqrt(np.mean(error**2))),
        "direction_mae": float(np.mean(np.abs(error))),
        "maximum_absolute_direction_error": float(np.max(np.abs(error))),
    }


def _save_directional_anisotropy_figure(
    summary: pd.DataFrame,
    path: Path,
) -> None:
    sns.set_theme(
        style="white",
        rc={
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "axes.grid": False,
        },
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    palette = {"bayer": "#2E4780", "blue_noise": "#17807E"}
    for axis, metric, label in (
        (
            axes[0],
            "mean_absolute_delta_ar",
            "Mean absolute excess fourfold anisotropy",
        ),
        (
            axes[1],
            "mean_direction_rmse",
            "Directional shade-dose RMSE",
        ),
    ):
        sns.lineplot(
            data=summary,
            x="resolution_m",
            y=metric,
            hue="method",
            style="method",
            markers=True,
            dashes=False,
            palette=palette,
            linewidth=2.2,
            markersize=8,
            ax=axis,
        )
        axis.set_xlabel("Subgrid resolution (m)")
        axis.set_ylabel(label)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#000000")
        axis.tick_params(colors="#000000")
        axis.grid(False)
        axis.legend(frameon=False)
    axes[0].set_title("A  Periodic-direction artifact", loc="left")
    axes[1].set_title("B  Directional reconstruction error", loc="left")
    figure.suptitle(
        "Directional anisotropy diagnostic at 35° solar elevation",
        fontsize=16,
        fontweight="bold",
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=600, facecolor="white")
    plt.close(figure)


def run_directional_anisotropy_benchmark(
    config: StudyConfig,
    *,
    use_gpu: bool = True,
) -> dict[str, pd.DataFrame]:
    """Compare Bayer and blue-noise directional artifacts at 5° azimuths."""
    from scipy.stats import wilcoxon

    output = config.output_directory / "directional_anisotropy"
    output.mkdir(parents=True, exist_ok=True)
    settings = config.raw.get("directional_anisotropy", {})
    elevation_deg = float(settings.get("elevation_deg", 35.0))
    step_deg = float(settings.get("azimuth_step_deg", 5.0))
    resolutions = tuple(
        float(value)
        for value in settings.get(
            "resolutions_m",
            [25.0, 50.0, 100.0],
        )
    )
    morphologies = tuple(
        str(value)
        for value in settings.get(
            "morphologies",
            ["highrise", "compact", "green", "arid"],
        )
    )
    replicates = int(settings.get("replicates_per_morphology", 8))
    domain_size_m = float(settings.get("domain_size_m", 1000.0))
    reference_resolution_m = float(
        settings.get("reference_resolution_m", 10.0)
    )
    azimuths = np.arange(0.0, 360.0, step_deg)
    directions = tuple(
        SolarDirection(float(value), elevation_deg)
        for value in azimuths
    )
    dense_config = replace(config, solar_directions=directions)
    reference_grid = GridSpec(
        coarse_resolution_m=reference_resolution_m,
        subcell_resolution_m=reference_resolution_m,
        vertical_resolution_m=config.grid.vertical_resolution_m,
        evaluation_resolution_m=config.grid.evaluation_resolution_m,
    )
    direction_rows: list[dict[str, float | int | str]] = []
    metric_rows: list[dict[str, float | int | str]] = []
    for morphology_index, morphology in enumerate(morphologies):
        for replicate_index in range(replicates):
            seed = (
                config.random_seed
                + morphology_index * 10_000
                + replicate_index * 100
            )
            simulated_city_id = f"{morphology}_{replicate_index + 1:02d}"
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
            reference_voxel = voxelize_scene(
                fine,
                reference_grid,
                replace(config.physics, lai_is_area_mean=False),
                rng=np.random.default_rng(seed),
            )
            reference_results = _trace_aggregate(
                reference_voxel,
                dense_config,
                aggregation_factor=reference_grid.subcells_per_evaluation,
                use_gpu=use_gpu,
            )
            reference_dose = np.asarray(
                [
                    float(np.mean(item.combined_blocked))
                    for item in reference_results
                ]
            )
            for resolution in resolutions:
                grid = GridSpec(
                    coarse_resolution_m=config.grid.coarse_resolution_m,
                    subcell_resolution_m=resolution,
                    vertical_resolution_m=config.grid.vertical_resolution_m,
                    evaluation_resolution_m=config.grid.evaluation_resolution_m,
                )
                setting_config = replace(dense_config, grid=grid)
                for method in ("bayer", "blue_noise"):
                    voxel = voxelize_scene(
                        coarse,
                        grid,
                        config.physics,
                        building_method=method,
                        vegetation_method=method,
                        building_phase=config.occupancy.building_phase,
                        vegetation_phase=config.occupancy.vegetation_phase,
                        rng=np.random.default_rng(seed),
                    )
                    estimated_results = _trace_aggregate(
                        voxel,
                        setting_config,
                        aggregation_factor=grid.subcells_per_evaluation,
                        use_gpu=use_gpu,
                    )
                    estimated_dose = np.asarray(
                        [
                            float(np.mean(item.combined_blocked))
                            for item in estimated_results
                        ]
                    )
                    metrics = _directional_anisotropy_metrics(
                        azimuths,
                        reference_dose,
                        estimated_dose,
                    )
                    metric_rows.append(
                        {
                            "simulated_city_id": simulated_city_id,
                            "morphology": morphology,
                            "replicate": replicate_index + 1,
                            "resolution_m": resolution,
                            "method": method,
                            **metrics,
                        }
                    )
                    for azimuth, reference_value, estimated_value in zip(
                        azimuths,
                        reference_dose,
                        estimated_dose,
                        strict=True,
                    ):
                        direction_rows.append(
                            {
                                "simulated_city_id": simulated_city_id,
                                "morphology": morphology,
                                "replicate": replicate_index + 1,
                                "resolution_m": resolution,
                                "method": method,
                                "azimuth_deg": azimuth,
                                "elevation_deg": elevation_deg,
                                "reference_total_dose": reference_value,
                                "estimated_total_dose": estimated_value,
                                "direction_error": (
                                    estimated_value - reference_value
                                ),
                            }
                        )
    direction_frame = pd.DataFrame(direction_rows)
    metrics_frame = pd.DataFrame(metric_rows)
    direction_frame.to_csv(
        output / "directional_anisotropy_curves.csv",
        index=False,
    )
    metrics_frame.to_csv(
        output / "directional_anisotropy_metrics.csv",
        index=False,
    )
    summary = (
        metrics_frame.assign(
            absolute_delta_ar=lambda frame: frame["delta_ar"].abs(),
            absolute_delta_ad=lambda frame: frame["delta_ad"].abs(),
        )
        .groupby(["resolution_m", "method"], as_index=False)
        .agg(
            n_city_scenes=("simulated_city_id", "size"),
            mean_delta_ar=("delta_ar", "mean"),
            mean_absolute_delta_ar=("absolute_delta_ar", "mean"),
            mean_error_harmonic_ratio=("error_harmonic_ratio", "mean"),
            mean_delta_ad=("delta_ad", "mean"),
            mean_absolute_delta_ad=("absolute_delta_ad", "mean"),
            mean_direction_rmse=("direction_rmse", "mean"),
            mean_maximum_absolute_direction_error=(
                "maximum_absolute_direction_error",
                "mean",
            ),
        )
    )
    summary.to_csv(
        output / "directional_anisotropy_summary.csv",
        index=False,
    )
    comparisons = []
    for resolution, frame in metrics_frame.groupby(
        "resolution_m",
        sort=True,
    ):
        wide = frame.pivot(
            index="simulated_city_id",
            columns="method",
            values=["direction_rmse", "delta_ar"],
        )
        for metric in ("direction_rmse", "delta_ar"):
            bayer = (
                wide[(metric, "bayer")].abs()
                if metric == "delta_ar"
                else wide[(metric, "bayer")]
            )
            blue = (
                wide[(metric, "blue_noise")].abs()
                if metric == "delta_ar"
                else wide[(metric, "blue_noise")]
            )
            difference = bayer - blue
            nonzero = difference[np.abs(difference) > 1e-12]
            p_value = (
                float(
                    wilcoxon(
                        nonzero,
                        alternative="greater",
                        zero_method="wilcox",
                    ).pvalue
                )
                if len(nonzero)
                else 1.0
            )
            comparisons.append(
                {
                    "resolution_m": resolution,
                    "metric": metric,
                    "contrast": "absolute Bayer minus blue noise",
                    "mean_difference": float(difference.mean()),
                    "median_difference": float(difference.median()),
                    "p_bayer_worse": p_value,
                    "bayer_significantly_worse_at_0_05": bool(
                        difference.median() > 0.0 and p_value < 0.05
                    ),
                }
            )
    comparison_frame = pd.DataFrame(comparisons)
    comparison_frame.to_csv(
        output / "directional_anisotropy_comparisons.csv",
        index=False,
    )
    _save_directional_anisotropy_figure(
        summary,
        output / "directional_anisotropy.png",
    )
    return {
        "directions": direction_frame,
        "metrics": metrics_frame,
        "summary": summary,
        "comparisons": comparison_frame,
    }
