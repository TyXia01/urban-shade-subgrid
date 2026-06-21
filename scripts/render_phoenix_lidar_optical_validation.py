from __future__ import annotations

import html
import json
import math
import shutil
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
import tifffile
from PIL import Image
from scipy.stats import gaussian_kde


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from urban_shade.config import SolarDirection
from urban_shade.figure_style import apply_nature_style
from urban_shade.lidar_validation import voxelize_lidar_reference
from urban_shade.raytrace_gpu import trace_and_aggregate_directions_gpu


OUTPUT = PROJECT_ROOT / "results" / "phoenix_lidar_validation"
PNG_DIRECTORY = OUTPUT / "figures_png"
TIF_DIRECTORY = OUTPUT / "figures_tif"
PNG_DIRECTORY.mkdir(parents=True, exist_ok=True)
TIF_DIRECTORY.mkdir(parents=True, exist_ok=True)

COLORS = {
    "blue": "#5477C4",
    "blue_light": "#A3BEFA",
    "olive": "#71B436",
    "olive_light": "#A3D576",
    "orange": "#CC6F47",
    "orange_light": "#F0986E",
    "pink": "#BD569B",
    "gold": "#B8A037",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "surface": "#FCFCFD",
}

POINTCLOUD_CACHE = OUTPUT / "phoenix_lidar_pointcloud_inset_samples.npz"
POINTCLOUD_INDEX = OUTPUT / "phoenix_lidar_pointcloud_inset_samples.csv"
POINTCLOUD_CACHE_VERSION = 2
FOUR_SAMPLE_COMPONENT_CACHE = OUTPUT / "phoenix_lidar_four_sample_component_maps.npz"

INSET_STRATA = [
    ("B_high_V_high", "High building + high vegetation"),
    ("B_high_V_low", "High building + low vegetation"),
    ("B_low_V_high", "Low building + high vegetation"),
    ("B_low_V_low", "Low building + low vegetation"),
]

POINT_GROUP_LABELS = {
    0: "Ground",
    1: "Building",
    2: "Vegetation",
    3: "Other",
}

POINT_GROUP_COLORS = {
    0: "#8E8378",
    1: "#C65F4A",
    2: "#4C9A5A",
    3: "#B8BEC8",
}

POINT_GROUP_ALPHAS = {
    0: 0.46,
    1: 0.72,
    2: 0.66,
    3: 0.24,
}


def add_header(fig, title: str, subtitle: str) -> None:
    fig.text(
        0.075,
        0.985,
        textwrap.fill(title, width=82),
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        color=COLORS["ink"],
    )
    fig.text(
        0.075,
        0.935,
        textwrap.fill(subtitle, width=116),
        ha="left",
        va="top",
        fontsize=9.2,
        color=COLORS["muted"],
    )


def panel_label(axis, label: str) -> None:
    axis.text(
        -0.13,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        color=COLORS["ink"],
    )


def save_dual(figure, stem: str) -> list[Path]:
    png = PNG_DIRECTORY / f"{stem}.png"
    tif = TIF_DIRECTORY / f"{stem}.tif"
    figure.savefig(
        png,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    with Image.open(png) as image:
        pixels = np.asarray(image.convert("RGB"))
    tifffile.imwrite(
        tif,
        pixels,
        photometric="rgb",
        compression="deflate",
        resolution=(600, 600),
        resolutionunit="INCH",
    )
    return [png, tif]


def metric_row(
    metrics: pd.DataFrame,
    *,
    subset: str,
    endpoint: str,
    resolution_m: float,
) -> pd.Series:
    return metrics.loc[
        metrics["subset"].eq(subset)
        & metrics["endpoint"].eq(endpoint)
        & metrics["resolution_m"].eq(resolution_m)
    ].iloc[0]


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not valid.any():
        return float("nan")
    return float(np.average(values[valid], weights=weights[valid]))


def stratified_tile_bootstrap_ci(
    frame: pd.DataFrame,
    values: np.ndarray,
    weights: np.ndarray,
    *,
    repetitions: int = 1000,
    seed: int = 20260621,
) -> tuple[float, float]:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    analysis = frame.loc[valid, ["file", "stratum"]].reset_index(drop=True)
    values = np.asarray(values[valid], dtype=float)
    weights = np.asarray(weights[valid], dtype=float)
    rng = np.random.default_rng(seed)
    tile_rows = analysis[["file", "stratum"]].drop_duplicates()
    row_lookup = {
        file_name: np.flatnonzero(analysis["file"].to_numpy() == file_name)
        for file_name in tile_rows["file"]
    }
    strata = {
        stratum: group["file"].to_numpy()
        for stratum, group in tile_rows.groupby("stratum", sort=False)
    }
    boot = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        sampled_parts = []
        for files in strata.values():
            selected = rng.choice(files, size=len(files), replace=True)
            sampled_parts.extend(row_lookup[file_name] for file_name in selected)
        indices = np.concatenate(sampled_parts)
        boot[repetition] = weighted_mean(values[indices], weights[indices])
    return tuple(np.nanquantile(boot, [0.025, 0.975]))


def figure1_uncertainty_tables(
    paired: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    complete = paired.loc[paired["city_coverage"] >= 0.95].copy()
    dose_rows = []
    component_rows = []
    component_specs = {
        "building_shadow_primary": (
            "building_shadow_frac",
            "model_building_blocked",
        ),
        "vegetation_optical_primary": (
            "vegetation_optical_blocked_frac",
            "model_vegetation_blocked",
        ),
        "combined_optical_primary": (
            "total_optical_blocked_frac",
            "model_combined_blocked",
        ),
    }
    for resolution, scale in complete.groupby("resolution_m", sort=True):
        irradiance_weights = scale["sampling_weight"].to_numpy(float) * np.sin(
            np.deg2rad(scale["solar_elevation"].to_numpy(float))
        )
        for series, value_column, seed_offset in (
            ("model_combined_dose", "model_combined_blocked", 11),
            ("lidar_total_optical_dose", "total_optical_blocked_frac", 17),
        ):
            values = scale[value_column].to_numpy(float)
            ci_low, ci_high = stratified_tile_bootstrap_ci(
                scale,
                values,
                irradiance_weights,
                seed=20260621 + int(resolution) * 100 + seed_offset,
            )
            dose_rows.append(
                {
                    "resolution_m": float(resolution),
                    "series": series,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
        equal_weights = scale["sampling_weight"].to_numpy(float)
        for endpoint, (reference, estimate) in component_specs.items():
            values = (
                scale[estimate].to_numpy(float)
                - scale[reference].to_numpy(float)
            )
            ci_low, ci_high = stratified_tile_bootstrap_ci(
                scale,
                values,
                equal_weights,
                seed=20260621 + int(resolution) * 100 + len(endpoint),
            )
            component_rows.append(
                {
                    "resolution_m": float(resolution),
                    "endpoint": endpoint,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    dose_ci = pd.DataFrame(dose_rows)
    component_ci = pd.DataFrame(component_rows)
    dose_ci.to_csv(OUTPUT / "figure1_dose_bootstrap_ci.csv", index=False)
    component_ci.to_csv(
        OUTPUT / "figure1_component_bias_bootstrap_ci.csv",
        index=False,
    )
    return dose_ci, component_ci


def scatter_density(
    axis,
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    weight: str | None = None,
    cmap: str = "YlGnBu",
    size: float = 13,
):
    columns = [x, y] + ([weight] if weight is not None else [])
    clean = data[columns].dropna()
    x_values = clean[x].to_numpy(float)
    y_values = clean[y].to_numpy(float)
    weights = (
        clean[weight].to_numpy(float)
        if weight is not None
        else np.ones(len(clean), dtype=float)
    )
    valid = (
        np.isfinite(x_values)
        & np.isfinite(y_values)
        & np.isfinite(weights)
        & (weights > 0.0)
    )
    x_values = x_values[valid]
    y_values = y_values[valid]
    weights = weights[valid]
    try:
        density = gaussian_kde(
            np.vstack([x_values, y_values]),
            weights=weights / weights.sum(),
        )(np.vstack([x_values, y_values]))
    except Exception:
        hist, x_edges, y_edges = np.histogram2d(
            x_values,
            y_values,
            bins=42,
            weights=weights,
        )
        x_bins = np.clip(np.digitize(x_values, x_edges) - 1, 0, hist.shape[0] - 1)
        y_bins = np.clip(np.digitize(y_values, y_edges) - 1, 0, hist.shape[1] - 1)
        density = hist[x_bins, y_bins]
    order = np.argsort(density)
    return axis.scatter(
        x_values[order],
        y_values[order],
        c=density[order],
        cmap=cmap,
        s=size,
        edgecolors="none",
        alpha=0.88,
        rasterized=True,
    )


def render_main_validation(
    paired: pd.DataFrame,
    metrics: pd.DataFrame,
    doses: pd.DataFrame,
) -> list[Path]:
    apply_nature_style(font_size=9.2)
    sns.set_style("white", {"axes.edgecolor": "#000000"})
    figure, axes = plt.subplots(2, 2, figsize=(7.5, 6.4))
    figure.subplots_adjust(
        left=0.09,
        right=0.98,
        bottom=0.09,
        top=0.84,
        hspace=0.50,
        wspace=0.38,
    )
    add_header(
        figure,
        "Independent LiDAR optics provide a direct test of total urban shade",
        (
            "Phoenix, 65 complete-city plots, 12 matched solar positions and "
            "stratified population weights. LiDAR effective LAI is estimated "
            "from pulse gap fraction and is independent of model MODIS LAI."
        ),
    )
    complete_25 = paired.loc[
        (paired["city_coverage"] >= 0.95)
        & paired["resolution_m"].eq(25.0)
    ].copy()
    primary_25 = metric_row(
        metrics,
        subset="complete_all_sun",
        endpoint="combined_optical_primary",
        resolution_m=25.0,
    )
    dose_ci, component_ci = figure1_uncertainty_tables(paired)

    axis = axes[0, 0]
    density_artist = scatter_density(
        axis,
        complete_25,
        x="total_optical_blocked_frac",
        y="model_combined_blocked",
        weight="sampling_weight",
    )
    limit = max(
        0.8,
        float(
            complete_25[
                ["total_optical_blocked_frac", "model_combined_blocked"]
            ].max().max()
        )
        * 1.03,
    )
    axis.plot(
        [0, limit],
        [0, limit],
        color=COLORS["ink"],
        linestyle=":",
        linewidth=1.0,
    )
    axis.set(xlim=(0, limit), ylim=(0, limit))
    axis.set_xlabel("LiDAR optical total shade ratio")
    axis.set_ylabel("Model combined shade ratio")
    axis.text(
        0.04,
        0.96,
        (
            f"$r$ = {primary_25.pearson_r:.2f}\n"
            f"bias = {primary_25.bias:+.3f}\n"
            f"MAE = {primary_25.mae:.3f}"
        ),
        transform=axis.transAxes,
        va="top",
        fontsize=8.5,
        color=COLORS["ink"],
    )
    colorbar = figure.colorbar(
        density_artist,
        ax=axis,
        fraction=0.045,
        pad=0.02,
    )
    colorbar.set_label("Point density", fontsize=7.4)
    colorbar.ax.tick_params(labelsize=7.0, length=2.5)
    panel_label(axis, "a")

    axis = axes[0, 1]
    dose = doses.loc[
        doses["weighting_scheme"].eq(
            "all_sun_horizontal_irradiance_proxy"
        )
    ].sort_values("resolution_m")
    positions = np.arange(len(dose))
    model_ci = (
        dose_ci.loc[dose_ci["series"].eq("model_combined_dose")]
        .set_index("resolution_m")
        .loc[dose["resolution_m"]]
        .reset_index()
    )
    lidar_ci = (
        dose_ci.loc[dose_ci["series"].eq("lidar_total_optical_dose")]
        .set_index("resolution_m")
        .loc[dose["resolution_m"]]
        .reset_index()
    )
    model_y = dose["model_combined_dose"].to_numpy(float)
    lidar_y = dose["lidar_total_optical_dose"].to_numpy(float)
    axis.errorbar(
        positions,
        model_y,
        yerr=np.vstack(
            [
                model_y - model_ci["ci_low"].to_numpy(float),
                model_ci["ci_high"].to_numpy(float) - model_y,
            ]
        ),
        color=COLORS["blue"],
        marker="o",
        markersize=5,
        linewidth=1.2,
        capsize=2.5,
        elinewidth=0.9,
        label="Bayer model",
    )
    axis.errorbar(
        positions,
        lidar_y,
        yerr=np.vstack(
            [
                lidar_y - lidar_ci["ci_low"].to_numpy(float),
                lidar_ci["ci_high"].to_numpy(float) - lidar_y,
            ]
        ),
        color=COLORS["olive"],
        marker="s",
        markersize=4.5,
        linewidth=1.1,
        linestyle="--",
        capsize=2.5,
        elinewidth=0.9,
        label="LiDAR optical reference",
    )
    axis.set_xticks(positions, [f"{value:g}" for value in dose.resolution_m])
    axis.set_xlabel("Bayer subgrid resolution (m)")
    axis.set_ylabel("Irradiance-weighted total dose")
    axis.legend(loc="best", fontsize=7.6)
    dose_label_tops = []
    for index, (x, row) in enumerate(
        zip(positions, dose.itertuples(index=False), strict=True)
    ):
        label_y = max(
            float(model_ci["ci_high"].iloc[index]),
            float(lidar_ci["ci_high"].iloc[index]),
            row.model_combined_dose,
            row.lidar_total_optical_dose,
        ) + 0.009
        dose_label_tops.append(label_y)
        axis.text(
            x,
            label_y,
            f"{row.model_combined_dose - row.lidar_total_optical_dose:+.3f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=COLORS["ink"],
        )
    axis.set_ylim(
        bottom=min(model_ci["ci_low"].min(), lidar_ci["ci_low"].min()) - 0.012,
        top=max(dose_label_tops) + 0.02,
    )
    panel_label(axis, "b")

    axis = axes[1, 0]
    endpoint_colors = {
        "building_shadow_primary": COLORS["blue"],
        "vegetation_optical_primary": COLORS["olive"],
        "combined_optical_primary": COLORS["orange"],
    }
    endpoint_labels = {
        "building_shadow_primary": "Building",
        "vegetation_optical_primary": "Vegetation",
        "combined_optical_primary": "Combined",
    }
    comparison = metrics.loc[
        metrics["subset"].eq("complete_all_sun")
        & metrics["endpoint"].isin(endpoint_colors)
    ].sort_values("resolution_m")
    comparison = comparison.merge(
        component_ci,
        on=["endpoint", "resolution_m"],
        how="left",
    )
    for endpoint, part in comparison.groupby("endpoint"):
        x_values = part["resolution_m"].to_numpy(float)
        y_values = part["bias"].to_numpy(float)
        axis.errorbar(
            x_values,
            y_values,
            yerr=np.vstack(
                [
                    y_values - part["ci_low"].to_numpy(float),
                    part["ci_high"].to_numpy(float) - y_values,
                ]
            ),
            color=endpoint_colors[endpoint],
            marker="o",
            markersize=4.5,
            linewidth=1.1,
            capsize=2.4,
            elinewidth=0.85,
            label=endpoint_labels[endpoint],
        )
    axis.axhline(0.0, color=COLORS["ink"], linestyle=":", linewidth=1.0)
    axis.set_xscale("log")
    axis.set_xticks([5, 25, 50, 100], ["5", "25", "50", "100"])
    axis.set_xlabel("Bayer subgrid resolution (m)")
    axis.set_ylabel("Weighted bias (model - LiDAR)")
    axis.legend(loc="best", fontsize=7.5)
    panel_label(axis, "c")

    axis = axes[1, 1]
    errors = complete_25.assign(
        elevation_bin=lambda data: pd.cut(
            data["solar_elevation"],
            bins=[10, 20, 30, 40, 50, 60, 70, 80],
            include_lowest=True,
        )
    )
    binned = (
        errors.groupby("elevation_bin", observed=True)
        .apply(
            lambda group: pd.Series(
                {
                    "elevation": np.average(
                        group["solar_elevation"],
                        weights=group["sampling_weight"],
                    ),
                    "error": np.average(
                        group["combined_optical_error"],
                        weights=group["sampling_weight"],
                    ),
                    "q25": group["combined_optical_error"].quantile(0.25),
                    "q75": group["combined_optical_error"].quantile(0.75),
                }
            ),
            include_groups=False,
        )
        .reset_index(drop=True)
    )
    axis.axhline(0.0, color=COLORS["ink"], linestyle=":", linewidth=1.0)
    axis.fill_between(
        binned["elevation"],
        binned["q25"],
        binned["q75"],
        color=COLORS["orange_light"],
        alpha=0.38,
        linewidth=0,
    )
    axis.plot(
        binned["elevation"],
        binned["error"],
        color=COLORS["orange"],
        marker="o",
        markersize=4.5,
        linewidth=1.1,
    )
    axis.set_xlabel("Solar elevation (degrees)")
    axis.set_ylabel("25 m combined optical error")
    panel_label(axis, "d")
    for axis in axes.flat:
        axis.grid(False)
        sns.despine(ax=axis)
    outputs = save_dual(figure, "Figure1_Phoenix_optical_validation")
    plt.close(figure)
    return outputs


def render_distributions(reference: pd.DataFrame) -> list[Path]:
    apply_nature_style(font_size=9.4)
    figure, axes = plt.subplots(1, 2, figsize=(7.5, 3.9))
    figure.subplots_adjust(
        left=0.09,
        right=0.98,
        bottom=0.16,
        top=0.76,
        wspace=0.34,
    )
    add_header(
        figure,
        "LiDAR separates geometric building shade from optical vegetation shade",
        (
            "Plot-time distributions use 864 Phoenix observations. Effective "
            "LAI is inferred at 20 m support and propagated through the 2 m "
            "LiDAR crown geometry."
        ),
    )
    axis = axes[0]
    distributions = [
        ("Building", "building_shadow_frac", COLORS["blue"]),
        (
            "Vegetation optical",
            "vegetation_optical_blocked_frac",
            COLORS["olive"],
        ),
        (
            "Building-vegetation overlap",
            "building_vegetation_optical_overlap_frac",
            COLORS["orange"],
        ),
    ]
    for label, column, color in distributions:
        sns.kdeplot(
            data=reference,
            x=column,
            color=color,
            fill=True,
            alpha=0.16,
            linewidth=1.35,
            common_norm=False,
            clip=(0, 1),
            ax=axis,
            label=label,
        )
        axis.axvline(
            float(reference[column].median()),
            color=color,
            linestyle=":",
            linewidth=1.0,
        )
    axis.set_xlim(0, 0.9)
    axis.set_xlabel("Shade ratio of the 500 m plot")
    axis.set_ylabel("Probability density")
    axis.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    axis.legend(loc="best", fontsize=7.4)
    panel_label(axis, "a")

    axis = axes[1]
    density_artist = scatter_density(
        axis,
        reference,
        x="lidar_lai_area_mean",
        y="vegetation_optical_blocked_frac",
        cmap="YlGn",
        size=14,
    )
    sns.regplot(
        data=reference,
        x="lidar_lai_area_mean",
        y="vegetation_optical_blocked_frac",
        scatter=False,
        lowess=True,
        color=COLORS["olive"],
        line_kws={"linewidth": 1.3},
        ax=axis,
    )
    axis.set_xlabel("LiDAR effective area LAI")
    colorbar = figure.colorbar(
        density_artist,
        ax=axis,
        fraction=0.046,
        pad=0.02,
    )
    colorbar.set_label("Point density", fontsize=7.4)
    colorbar.ax.tick_params(labelsize=7.0, length=2.5)
    axis.set_ylabel("Vegetation optical shade ratio")
    panel_label(axis, "b")
    for axis in axes:
        axis.grid(False)
        sns.despine(ax=axis)
    outputs = save_dual(figure, "Figure2_LiDAR_optical_distributions")
    plt.close(figure)
    return outputs


def _representative_inset_samples(samples: pd.DataFrame) -> pd.DataFrame:
    frame = samples.loc[
        samples["status"].eq("ok")
        & samples["city_coverage"].ge(0.95)
        & samples["classified_laz_exists"].astype(bool)
    ].copy()
    selected: list[pd.Series] = []
    for stratum, label in INSET_STRATA:
        subset = frame.loc[frame["stratum"].eq(stratum)].copy()
        if subset.empty:
            continue
        building_sd = float(subset["building_pct"].std(ddof=0) or 1.0)
        vegetation_sd = float(subset["veg_pct"].std(ddof=0) or 1.0)
        subset["_representative_score"] = (
            (subset["building_pct"] - subset["building_pct"].median()).abs()
            / max(building_sd, 1.0)
            + (subset["veg_pct"] - subset["veg_pct"].median()).abs()
            / max(vegetation_sd, 1.0)
        )
        row = subset.sort_values(
            ["_representative_score", "sampling_weight", "file"],
            ascending=[True, False, True],
        ).iloc[0].copy()
        row["inset_label"] = chr(ord("A") + len(selected))
        row["inset_description"] = label
        selected.append(row)
    if len(selected) < 4:
        remaining = frame.loc[
            ~frame["file"].isin([row["file"] for row in selected])
        ].copy()
        remaining = remaining.sort_values(
            ["sampling_weight", "city_coverage", "file"],
            ascending=[False, False, True],
        )
        for _, row in remaining.head(4 - len(selected)).iterrows():
            row = row.copy()
            row["inset_label"] = chr(ord("A") + len(selected))
            row["inset_description"] = str(row["stratum"]).replace("_", " ")
            selected.append(row)
    return pd.DataFrame(selected).reset_index(drop=True)


def _classification_groups(classification: np.ndarray) -> np.ndarray:
    classes = np.asarray(classification, dtype=np.uint8)
    groups = np.full(classes.shape, 3, dtype=np.uint8)
    groups[np.isin(classes, [2])] = 0
    groups[np.isin(classes, [6])] = 1
    groups[np.isin(classes, [3, 4, 5])] = 2
    return groups


def _downsample_grouped_points(
    points: np.ndarray,
    rng: np.random.Generator,
    caps: dict[int, int],
) -> np.ndarray:
    selected = []
    for group_id, cap in caps.items():
        group_index = np.flatnonzero(points[:, 4].astype(np.uint8) == group_id)
        if group_index.size == 0:
            continue
        if group_index.size > cap:
            group_index = rng.choice(group_index, size=cap, replace=False)
        selected.append(points[group_index])
    if not selected:
        return points[:0]
    result = np.vstack(selected)
    order = rng.permutation(result.shape[0])
    return result[order].astype(np.float32, copy=False)


def _normalise_point_coordinates(
    points: np.ndarray,
    row: pd.Series,
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    if points.size == 0:
        return points.astype(np.float32)
    result = points.astype(np.float32, copy=True)
    ground = result[result[:, 4].astype(np.uint8) == 0, 2]
    if ground.size:
        z0 = float(np.nanpercentile(ground, 2.0))
    else:
        z0 = float(np.nanpercentile(result[:, 2], 2.0))
    result[:, 0] -= bounds[0]
    result[:, 1] -= bounds[1]
    result[:, 2] = np.clip(result[:, 2] - z0, -3.0, 70.0)
    return result


def _inset_plot_bounds(row: pd.Series) -> tuple[float, float, float, float]:
    if {"tile_xmin", "tile_xmax", "tile_ymin", "tile_ymax"}.issubset(row.index):
        return (
            float(row["tile_xmin"]),
            float(row["tile_xmax"]),
            float(row["tile_ymin"]),
            float(row["tile_ymax"]),
        )
    return (
        float(row["core_xmin"]),
        float(row["core_xmax"]),
        float(row["core_ymin"]),
        float(row["core_ymax"]),
    )


def _sample_laz_inset_points(row: pd.Series, rng: np.random.Generator) -> np.ndarray:
    try:
        import laspy
    except ModuleNotFoundError as exc:
        raise RuntimeError("laspy is not available") from exc

    path = Path(str(row["classified_laz_path"]))
    if not path.exists():
        raise FileNotFoundError(path)

    xmin, xmax, ymin, ymax = _inset_plot_bounds(row)
    chunk_caps = {0: 1400, 1: 1800, 2: 1800, 3: 700}
    buckets: dict[int, list[np.ndarray]] = {key: [] for key in chunk_caps}

    with laspy.open(path) as reader:
        for chunk in reader.chunk_iterator(1_000_000):
            x = np.asarray(chunk.x)
            y = np.asarray(chunk.y)
            inside = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
            if not inside.any():
                continue
            x = x[inside]
            y = y[inside]
            z = np.asarray(chunk.z)[inside]
            classes = np.asarray(chunk.classification, dtype=np.uint8)[inside]
            groups = _classification_groups(classes)
            for group_id, cap in chunk_caps.items():
                index = np.flatnonzero(groups == group_id)
                if index.size == 0:
                    continue
                if index.size > cap:
                    index = rng.choice(index, size=cap, replace=False)
                buckets[group_id].append(
                    np.column_stack(
                        [
                            x[index],
                            y[index],
                            z[index],
                            classes[index],
                            np.full(index.size, group_id, dtype=np.uint8),
                        ]
                    ).astype(np.float32)
                )

    arrays = [np.vstack(parts) for parts in buckets.values() if parts]
    if not arrays:
        raise RuntimeError(f"No points found inside inset tile for {path.name}")
    points = np.vstack(arrays)
    points = _normalise_point_coordinates(points, row, (xmin, xmax, ymin, ymax))
    return _downsample_grouped_points(
        points,
        rng,
        {0: 11000, 1: 14000, 2: 14000, 3: 4500},
    )


def _sample_height_grid_points(row: pd.Series, rng: np.random.Generator) -> np.ndarray:
    stem = Path(str(row["file"])).stem
    path = OUTPUT / "height_grid_cache" / f"{stem}_height_grids.npz"
    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path) as grid:
        terrain = np.asarray(grid["terrain"], dtype=np.float32)
        building = np.asarray(grid["building_height"], dtype=np.float32)
        vegetation = np.asarray(grid["vegetation_height"], dtype=np.float32)
        resolution = float(grid["grid_resolution_m"])
        x0 = float(grid["xmin"])
        y0 = float(grid["ymin"])

    rows, cols = np.indices(terrain.shape)
    x = x0 + (cols + 0.5) * resolution
    y = y0 + (rows + 0.5) * resolution
    xmin, xmax, ymin, ymax = _inset_plot_bounds(row)
    inside = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)

    parts = []
    ground_index = np.flatnonzero(inside & np.isfinite(terrain))
    building_index = np.flatnonzero(inside & (building > 2.0))
    vegetation_index = np.flatnonzero(inside & (vegetation > 2.0))
    for group_id, class_code, index, cap in [
        (0, 2, ground_index, 11000),
        (1, 6, building_index, 14000),
        (2, 5, vegetation_index, 14000),
    ]:
        if index.size == 0:
            continue
        if index.size > cap:
            index = rng.choice(index, size=cap, replace=False)
        z = terrain.ravel()[index]
        if group_id == 1:
            z = z + building.ravel()[index]
        elif group_id == 2:
            z = z + vegetation.ravel()[index]
        parts.append(
            np.column_stack(
                [
                    x.ravel()[index],
                    y.ravel()[index],
                    z,
                    np.full(index.size, class_code, dtype=np.uint8),
                    np.full(index.size, group_id, dtype=np.uint8),
                ]
            ).astype(np.float32)
        )
    if not parts:
        raise RuntimeError(f"No height-grid points found for {stem}")
    return _normalise_point_coordinates(np.vstack(parts), row, (xmin, xmax, ymin, ymax))


def _cache_matches_selection(selected: pd.DataFrame) -> bool:
    if not POINTCLOUD_CACHE.exists():
        return False
    try:
        with np.load(POINTCLOUD_CACHE, allow_pickle=False) as cache:
            version = int(cache["cache_version"][0])
            files = list(cache["files"].astype(str))
    except Exception:
        return False
    return (
        version == POINTCLOUD_CACHE_VERSION
        and files == list(selected["file"].astype(str))
    )


def _load_or_create_pointcloud_samples(
    selected: pd.DataFrame,
) -> tuple[list[np.ndarray], pd.DataFrame]:
    if _cache_matches_selection(selected):
        with np.load(POINTCLOUD_CACHE) as cache:
            points = [cache[f"points_{i}"] for i in range(int(cache["n"][0]))]
        index = pd.read_csv(POINTCLOUD_INDEX)
        return points, index

    rng = np.random.default_rng(20260621)
    points: list[np.ndarray] = []
    records = []
    for i, row in selected.iterrows():
        source_mode = "classified_laz"
        xmin, xmax, ymin, ymax = _inset_plot_bounds(row)
        try:
            cloud = _sample_laz_inset_points(row, rng)
        except Exception:
            source_mode = "height_grid_fallback"
            cloud = _sample_height_grid_points(row, rng)
        points.append(cloud)
        records.append(
            {
                "inset_label": row["inset_label"],
                "file": row["file"],
                "stratum": row["stratum"],
                "description": row["inset_description"],
                "building_pct": row["building_pct"],
                "veg_pct": row["veg_pct"],
                "ground_pct": row["ground_pct"],
                "city_coverage": row["city_coverage"],
                "source_mode": source_mode,
                "n_points": int(cloud.shape[0]),
                "plot_width_m": xmax - xmin,
                "plot_height_m": ymax - ymin,
            }
        )

    cache_data = {
        "cache_version": np.array([POINTCLOUD_CACHE_VERSION], dtype=np.int16),
        "n": np.array([len(points)], dtype=np.int16),
        "files": selected["file"].astype(str).to_numpy(dtype="U256"),
    }
    for i, cloud in enumerate(points):
        cache_data[f"points_{i}"] = cloud.astype(np.float32)
    np.savez_compressed(POINTCLOUD_CACHE, **cache_data)
    index = pd.DataFrame(records)
    index.to_csv(POINTCLOUD_INDEX, index=False)
    return points, index


def _plot_classified_cloud_3d(
    axis,
    points: np.ndarray,
    rng: np.random.Generator,
    *,
    title: str,
    extent: tuple[float, float],
) -> None:
    plot_points = _downsample_grouped_points(
        points,
        rng,
        {0: 2800, 1: 3400, 2: 3400, 3: 1000},
    )
    for group_id in [0, 3, 2, 1]:
        subset = plot_points[plot_points[:, 4].astype(np.uint8) == group_id]
        if subset.size == 0:
            continue
        axis.scatter(
            subset[:, 0],
            subset[:, 1],
            subset[:, 2],
            s=0.20,
            c=POINT_GROUP_COLORS[group_id],
            alpha=POINT_GROUP_ALPHAS[group_id],
            depthshade=False,
            rasterized=True,
        )
    axis.view_init(elev=28, azim=-55)
    axis.set_proj_type("ortho")
    width, height = extent
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    zmax = max(18.0, float(np.nanpercentile(points[:, 2], 99.5)))
    axis.set_zlim(-2.5, min(zmax + 2.0, 62.0))
    axis.set_box_aspect((width / max(height, 1.0), 1.0, 0.30))
    axis.set_title(title, fontsize=6.6, loc="left", pad=-1.5)
    axis.set_axis_off()


def _plot_classified_cloud_top(
    axis,
    points: np.ndarray,
    rng: np.random.Generator,
    *,
    extent: tuple[float, float],
) -> None:
    plot_points = _downsample_grouped_points(
        points,
        rng,
        {0: 3400, 1: 4200, 2: 4200, 3: 1200},
    )
    for group_id in [0, 3, 2, 1]:
        subset = plot_points[plot_points[:, 4].astype(np.uint8) == group_id]
        if subset.size == 0:
            continue
        axis.scatter(
            subset[:, 0],
            subset[:, 1],
            s=0.38,
            c=POINT_GROUP_COLORS[group_id],
            alpha=POINT_GROUP_ALPHAS[group_id],
            linewidths=0,
            rasterized=True,
        )
    width, height = extent
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(COLORS["ink"])
        spine.set_linewidth(0.55)
    axis.set_facecolor("white")
    scale_length = 200.0 if width >= 800.0 else 100.0
    scale_x0 = 0.055 * width
    scale_y = 0.065 * height
    axis.plot(
        [scale_x0, scale_x0 + scale_length],
        [scale_y, scale_y],
        color=COLORS["ink"],
        linewidth=1.1,
    )
    axis.text(
        scale_x0 + scale_length / 2,
        scale_y + 0.035 * height,
        f"{int(scale_length)} m",
        ha="center",
        va="bottom",
        fontsize=5.6,
    )


def render_sample_map(samples: pd.DataFrame) -> list[Path]:
    apply_nature_style(font_size=8.0)
    fields_path = (
        PROJECT_ROOT
        / "results"
        / "phoenix"
        / "phoenix_full_100m_fields.npz"
    )
    with np.load(fields_path) as fields:
        city = fields["city_fraction"]
        west, south, east, north = fields["bounds_projected"]
    selected = _representative_inset_samples(samples)
    pointclouds, point_index = _load_or_create_pointcloud_samples(selected)

    figure = plt.figure(figsize=(10.45, 6.75))
    grid = figure.add_gridspec(
        4,
        3,
        width_ratios=[1.24, 1.12, 0.98],
        height_ratios=[1.0, 1.0, 1.0, 1.0],
        left=0.055,
        right=0.992,
        bottom=0.074,
        top=0.835,
        wspace=-0.105,
        hspace=0.028,
    )
    axis = figure.add_subplot(grid[:, 0])
    add_header(
        figure,
        "The LiDAR sample spans Phoenix and resolves local 3D structure",
        (
            "Map locates 72 stratified 1 km tiles. Four representative "
            "complete plots show classified point subsets across the full "
            "1 km LiDAR tile; validation metrics use the inner 500 m cores."
        ),
    )
    masked = np.ma.masked_where(city <= 0.0, city)
    axis.imshow(
        masked,
        origin="lower",
        extent=(west, east, south, north),
        cmap=sns.light_palette(COLORS["blue"], as_cmap=True),
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=0.72,
    )
    complete = samples["city_coverage"] >= 0.95
    centers_x = (samples["core_xmin"] + samples["core_xmax"]) / 2.0
    centers_y = (samples["core_ymin"] + samples["core_ymax"]) / 2.0
    axis.scatter(
        centers_x[complete],
        centers_y[complete],
        s=27,
        facecolor=COLORS["olive_light"],
        edgecolor=COLORS["olive"],
        linewidth=0.75,
        label="Primary plot (coverage >=95%)",
        zorder=3,
    )
    axis.scatter(
        centers_x[~complete],
        centers_y[~complete],
        s=31,
        marker="^",
        facecolor=COLORS["orange_light"],
        edgecolor=COLORS["orange"],
        linewidth=0.8,
        label="Boundary sensitivity plot",
        zorder=4,
    )
    selected_centers_x = (selected["core_xmin"] + selected["core_xmax"]) / 2.0
    selected_centers_y = (selected["core_ymin"] + selected["core_ymax"]) / 2.0
    axis.scatter(
        selected_centers_x,
        selected_centers_y,
        s=86,
        marker="*",
        facecolor="white",
        edgecolor=COLORS["ink"],
        linewidth=0.85,
        label="Point-cloud inset",
        zorder=6,
    )
    for _, row in selected.iterrows():
        xmin, xmax, ymin, ymax = _inset_plot_bounds(row)
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        axis.add_patch(
            Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                fill=False,
                edgecolor=COLORS["ink"],
                linewidth=0.8,
                zorder=5,
            )
        )
        axis.text(
            cx + 1450,
            cy + 1450,
            row["inset_label"],
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=COLORS["ink"],
            bbox={
                "boxstyle": "circle,pad=0.18",
                "facecolor": "white",
                "edgecolor": COLORS["ink"],
                "linewidth": 0.6,
            },
            zorder=7,
        )
    scale_length = 20_000.0
    scale_x0 = west + 0.06 * (east - west)
    scale_y = south + 0.055 * (north - south)
    axis.plot(
        [scale_x0, scale_x0 + scale_length],
        [scale_y, scale_y],
        color=COLORS["ink"],
        linewidth=2.2,
    )
    axis.text(
        scale_x0 + scale_length / 2,
        scale_y + 1300,
        "20 km",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )
    north_x = east - 0.06 * (east - west)
    north_y = north - 0.16 * (north - south)
    axis.annotate(
        "N",
        xy=(north_x, north_y + 9000),
        xytext=(north_x, north_y),
        ha="center",
        fontsize=10,
        fontweight="bold",
        arrowprops={
            "arrowstyle": "-|>",
            "color": COLORS["ink"],
            "linewidth": 1.2,
        },
    )
    axis.xaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value/1000:.0f}"))
    axis.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value/1000:.0f}"))
    axis.set_xlabel("Easting (km), WGS 84 / UTM 12N", fontsize=7.3)
    axis.set_ylabel("Northing (km), WGS 84 / UTM 12N", fontsize=7.3)
    axis.tick_params(labelsize=6.8, length=2.5)
    axis.set_aspect("equal")
    axis.legend(
        loc="lower right",
        bbox_to_anchor=(0.985, 0.055),
        fontsize=6.5,
        handlelength=1.0,
    )
    axis.grid(False)
    panel_label(axis, "a")

    figure.text(
        0.424,
        0.862,
        "3D classified point cloud",
        ha="left",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=COLORS["ink"],
    )
    figure.text(
        0.705,
        0.862,
        "Top-view classification",
        ha="left",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=COLORS["ink"],
    )
    source_modes = []
    for row_index, (row, points) in enumerate(zip(point_index.itertuples(), pointclouds)):
        rng = np.random.default_rng(20260621 + row_index)
        axis_3d = figure.add_subplot(grid[row_index, 1], projection="3d")
        axis_top = figure.add_subplot(grid[row_index, 2])
        pos3d = axis_3d.get_position()
        axis_3d.set_position(
            [
                pos3d.x0 - 0.032,
                pos3d.y0,
                pos3d.width * 1.15,
                pos3d.height * 1.00,
            ]
        )
        pos_top = axis_top.get_position()
        axis_top.set_position(
            [
                pos_top.x0 - 0.090,
                pos_top.y0,
                pos_top.width * 1.05,
                pos_top.height * 1.00,
            ]
        )
        title = (
            f"{row.inset_label}. {row.description}\n"
            f"building {row.building_pct:.1f}%, vegetation {row.veg_pct:.1f}%"
        )
        extent = (
            float(getattr(row, "plot_width_m", 1000.0)),
            float(getattr(row, "plot_height_m", 1000.0)),
        )
        _plot_classified_cloud_3d(axis_3d, points, rng, title=title, extent=extent)
        _plot_classified_cloud_top(axis_top, points, rng, extent=extent)
        axis_top.text(
            0.02,
            0.98,
            f"{row.inset_label}",
            transform=axis_top.transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            fontweight="bold",
            color=COLORS["ink"],
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
                "pad": 1.0,
            },
        )
        source_modes.append(row.source_mode)

    class_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=4.2,
            markerfacecolor=POINT_GROUP_COLORS[group_id],
            markeredgewidth=0,
            alpha=POINT_GROUP_ALPHAS[group_id],
            label=label,
        )
        for group_id, label in POINT_GROUP_LABELS.items()
    ]
    figure.legend(
        handles=class_handles,
        loc="lower center",
        bbox_to_anchor=(0.710, 0.024),
        ncol=4,
        fontsize=6.6,
        handletextpad=0.35,
        columnspacing=0.9,
        frameon=False,
    )
    figure.text(
        0.455,
        0.051,
        (
            "Inset point clouds use classified LAZ samples."
            if set(source_modes) == {"classified_laz"}
            else "Inset point clouds use available classified LAZ samples; missing files fall back to cached LiDAR height grids."
        ),
        ha="left",
        va="center",
        fontsize=5.9,
        color=COLORS["muted"],
    )
    outputs = save_dual(figure, "Figure3_Phoenix_validation_sample_map")
    plt.close(figure)
    return outputs


def render_optical_sensitivity(summary: pd.DataFrame) -> list[Path]:
    apply_nature_style(font_size=9.4)
    figure, axes = plt.subplots(1, 2, figsize=(7.5, 3.5))
    figure.subplots_adjust(
        left=0.09,
        right=0.98,
        bottom=0.18,
        top=0.72,
        wspace=0.34,
    )
    add_header(
        figure,
        "The 25 m conclusion is tested against LiDAR projection uncertainty",
        (
            "Effective LAI is rescaled using G = 0.45, 0.50 and 0.55 while "
            "holding shortwave extinction, clumping and geometry fixed."
        ),
    )
    axis = axes[0]
    axis.plot(
        summary["lidar_projection_coefficient"],
        summary["irradiance_weighted_lidar_dose"],
        color=COLORS["olive"],
        marker="s",
        linewidth=1.2,
        label="LiDAR optical reference",
    )
    axis.plot(
        summary["lidar_projection_coefficient"],
        summary["irradiance_weighted_model_dose"],
        color=COLORS["blue"],
        marker="o",
        linewidth=1.2,
        label="25 m Bayer model",
    )
    axis.set_xlabel("LiDAR projection coefficient, G")
    axis.set_ylabel("Irradiance-weighted total dose")
    axis.legend(loc="best", fontsize=7.5)
    panel_label(axis, "a")

    axis = axes[1]
    axis.axhline(0.0, color=COLORS["ink"], linestyle=":", linewidth=1.0)
    axis.plot(
        summary["lidar_projection_coefficient"],
        summary["bias"],
        color=COLORS["orange"],
        marker="o",
        linewidth=1.2,
        label="Bias",
    )
    axis.plot(
        summary["lidar_projection_coefficient"],
        summary["mae"],
        color=COLORS["pink"],
        marker="s",
        linewidth=1.2,
        label="MAE",
    )
    axis.set_xlabel("LiDAR projection coefficient, G")
    axis.set_ylabel("25 m error")
    axis.legend(loc="best", fontsize=7.5)
    panel_label(axis, "b")
    for axis in axes:
        axis.grid(False)
        sns.despine(ax=axis)
    outputs = save_dual(figure, "Figure6_LiDAR_optical_sensitivity")
    plt.close(figure)
    return outputs


def representative_tile_data(
    reference: pd.DataFrame,
    samples: pd.DataFrame,
):
    local_time = pd.to_datetime(reference["time"], utc=True).dt.tz_convert(
        "America/Phoenix"
    )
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
    tile_time = pd.to_datetime(tile["time"], utc=True).dt.tz_convert(
        "America/Phoenix"
    )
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
    extent = (
        float(sample.core_xmin),
        float(sample.core_xmax),
        float(sample.core_ymin),
        float(sample.core_ymax),
    )
    return tile, grid, results, interactions, (y0, y1, x0, x1), extent


def add_local_map_elements(axis, extent, scale_m: float = 100.0) -> None:
    west, east, south, north = extent
    x0 = west + 0.06 * (east - west)
    y0 = south + 0.06 * (north - south)
    axis.plot([x0, x0 + scale_m], [y0, y0], color="black", linewidth=1.8)
    axis.text(
        x0 + scale_m / 2,
        y0 + 0.025 * (north - south),
        f"{scale_m:g} m",
        ha="center",
        va="bottom",
        fontsize=7.2,
    )
    nx = east - 0.07 * (east - west)
    ny = north - 0.17 * (north - south)
    axis.annotate(
        "N",
        xy=(nx, ny + 0.09 * (north - south)),
        xytext=(nx, ny),
        ha="center",
        fontsize=8,
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "linewidth": 1.0, "color": "black"},
    )


def _midday_direction_for_sample(
    reference: pd.DataFrame,
    file_name: str,
) -> pd.Series:
    frame = reference.loc[
        reference["file"].astype(str).eq(file_name)
        & reference["status"].eq("ok")
    ].copy()
    if frame.empty:
        raise ValueError(f"No LiDAR reference rows found for {file_name}")
    local_time = pd.to_datetime(frame["time"], utc=True).dt.tz_convert(
        "America/Phoenix"
    )
    candidates = frame.loc[(local_time.dt.month == 6)].copy()
    candidate_time = local_time.loc[candidates.index]
    if candidates.empty:
        candidates = frame.copy()
        candidate_time = local_time.loc[candidates.index]
    candidates["_hour_distance"] = (candidate_time.dt.hour - 12).abs()
    candidates["_solar_rank"] = -candidates["solar_elevation"].astype(float)
    return candidates.sort_values(
        ["_hour_distance", "_solar_rank", "time"]
    ).iloc[0]


def _prepare_four_sample_component_maps(
    reference: pd.DataFrame,
    samples: pd.DataFrame,
) -> dict[str, np.ndarray]:
    selected = _representative_inset_samples(samples)
    arrays = {
        "building": [],
        "vegetation": [],
        "combined": [],
        "overlap": [],
    }
    extents = []
    labels = []
    descriptions = []
    files = []
    hours = []
    elevations = []

    for _, sample in selected.iterrows():
        row = _midday_direction_for_sample(reference, str(sample["file"]))
        cache = (
            OUTPUT
            / "height_grid_cache"
            / f"{Path(str(sample['file'])).stem}_height_grids.npz"
        )
        with np.load(cache) as cached:
            grid = {name: cached[name] for name in cached.files}
        voxel = voxelize_lidar_reference(grid)
        direction = SolarDirection(
            azimuth_deg=float(row["solar_azimuth"]),
            elevation_deg=float(row["solar_elevation"]),
        )
        results, interactions = trace_and_aggregate_directions_gpu(
            voxel,
            (direction,),
            aggregation_factor=1,
            return_interactions=True,
        )
        result = results[0]
        arrays["building"].append(
            (1.0 - result.building_transmittance).astype(np.float32)
        )
        arrays["vegetation"].append(
            (1.0 - result.vegetation_transmittance).astype(np.float32)
        )
        arrays["combined"].append(
            (1.0 - result.combined_transmittance).astype(np.float32)
        )
        arrays["overlap"].append(
            np.asarray(
                interactions[0]["building_vegetation_joint"],
                dtype=np.float32,
            )
        )
        extents.append(
            [
                float(grid["xmin"]),
                float(grid["xmax"]),
                float(grid["ymin"]),
                float(grid["ymax"]),
            ]
        )
        labels.append(str(sample["inset_label"]))
        descriptions.append(str(sample["inset_description"]))
        files.append(str(sample["file"]))
        local_time = pd.to_datetime(pd.Series([row["time"]]), utc=True).dt.tz_convert(
            "America/Phoenix"
        )
        hours.append(int(local_time.dt.hour.iloc[0]))
        elevations.append(float(row["solar_elevation"]))

    data = {
        "labels": np.asarray(labels, dtype="U16"),
        "descriptions": np.asarray(descriptions, dtype="U64"),
        "files": np.asarray(files, dtype="U256"),
        "local_hours": np.asarray(hours, dtype=np.int16),
        "solar_elevations": np.asarray(elevations, dtype=np.float32),
        "extents": np.asarray(extents, dtype=np.float64),
    }
    for name, values in arrays.items():
        data[name] = np.stack(values).astype(np.float32)
    np.savez_compressed(FOUR_SAMPLE_COMPONENT_CACHE, **data)
    return data


def _load_four_sample_component_maps(
    reference: pd.DataFrame,
    samples: pd.DataFrame,
) -> dict[str, np.ndarray]:
    if FOUR_SAMPLE_COMPONENT_CACHE.exists():
        with np.load(FOUR_SAMPLE_COMPONENT_CACHE, allow_pickle=False) as cached:
            return {name: cached[name] for name in cached.files}
    return _prepare_four_sample_component_maps(reference, samples)


def render_four_sample_component_maps(
    reference: pd.DataFrame,
    samples: pd.DataFrame,
) -> list[Path]:
    map_data = _load_four_sample_component_maps(reference, samples)
    labels = np.asarray(map_data["labels"]).astype(str)
    descriptions = np.asarray(map_data["descriptions"]).astype(str)
    hours = np.asarray(map_data["local_hours"])
    elevations = np.asarray(map_data["solar_elevations"])
    extents = np.asarray(map_data["extents"], dtype=float)

    columns = [
        ("Building shade", "building", "Blues"),
        (
            "Vegetation optical shade",
            "vegetation",
            sns.light_palette(COLORS["olive"], as_cmap=True),
        ),
        ("Combined shade", "combined", "magma_r"),
        (
            "Building-vegetation overlap",
            "overlap",
            sns.light_palette(COLORS["orange"], as_cmap=True),
        ),
    ]
    apply_nature_style(font_size=7.4)
    figure, axes = plt.subplots(4, 4, figsize=(8.7, 8.4))
    figure.subplots_adjust(
        left=0.105,
        right=0.955,
        bottom=0.095,
        top=0.825,
        wspace=0.035,
        hspace=0.090,
    )
    add_header(
        figure,
        "Point-cloud-derived shade components vary across LiDAR sample types",
        (
            "Rows show the four representative Phoenix LiDAR tiles used in "
            "the point-cloud inset; columns separate building, vegetation, "
            "combined and overlap shade at the nearest local-midday sun angle."
        ),
    )
    image = None
    for row_index, (label, description) in enumerate(zip(labels, descriptions, strict=True)):
        row_label = (
            f"{label}\n{description.replace(' + ', ' + ')}\n"
            f"{int(hours[row_index]):02d}:00, elev. {elevations[row_index]:.1f} deg"
        )
        for column_index, (title, key, cmap) in enumerate(columns):
            axis = axes[row_index, column_index]
            values = np.asarray(map_data[key][row_index])
            extent = tuple(float(value) for value in extents[row_index])
            image = axis.imshow(
                values,
                origin="lower",
                extent=extent,
                vmin=0,
                vmax=1,
                cmap=cmap,
                interpolation="nearest",
            )
            if row_index == 0:
                axis.set_title(title, fontsize=7.6, pad=3.0)
            if column_index == 0:
                axis.text(
                    -0.18,
                    0.50,
                    row_label,
                    transform=axis.transAxes,
                    ha="right",
                    va="center",
                    fontsize=6.4,
                    color=COLORS["ink"],
                    linespacing=1.08,
                )
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.62)
                spine.set_color(COLORS["ink"])
            add_local_map_elements(axis, extent, scale_m=200.0)
    if image is not None:
        color_axis = figure.add_axes([0.26, 0.048, 0.52, 0.020])
        figure.colorbar(
            image,
            cax=color_axis,
            orientation="horizontal",
            label="Shade ratio",
        )
    outputs = save_dual(figure, "Figure9_Phoenix_LiDAR_four_sample_component_maps")
    plt.close(figure)
    return outputs


def render_optical_maps(
    reference: pd.DataFrame,
    samples: pd.DataFrame,
) -> list[Path]:
    del reference, samples
    with np.load(
        OUTPUT / "representative_optical_maps.npz"
    ) as cached:
        map_data = {name: cached[name] for name in cached.files}
    extent = tuple(float(value) for value in map_data["extent"])
    local_hours = np.asarray(map_data["local_hours"])
    solar_elevations = np.asarray(map_data["solar_elevations"])
    combined_maps = np.asarray(map_data["combined"])
    building_maps = np.asarray(map_data["building"])
    vegetation_maps = np.asarray(map_data["vegetation"])
    overlap_maps = np.asarray(map_data["overlap"])
    lai = np.asarray(map_data["lai"])
    file_name = str(np.asarray(map_data["tile_file"]).item())
    apply_nature_style(font_size=8.8)
    outputs: list[Path] = []

    figure, axes = plt.subplots(1, 4, figsize=(10.0, 3.2))
    figure.subplots_adjust(
        left=0.055,
        right=0.94,
        bottom=0.16,
        top=0.72,
        wspace=0.14,
    )
    add_header(
        figure,
        "LiDAR optical shade evolves across the day",
        (
            f"Representative complete-city plot: {file_name}. "
            "Maps show total shortwave shade ratio at 2 m."
        ),
    )
    images = []
    for axis, hour, elevation, values in zip(
        axes[:3],
        local_hours,
        solar_elevations,
        combined_maps,
        strict=True,
    ):
        image = axis.imshow(
            values,
            origin="lower",
            extent=extent,
            vmin=0,
            vmax=1,
            cmap="magma_r",
            interpolation="nearest",
        )
        images.append(image)
        axis.set_title(
            (
                f"{int(hour):02d}:00, "
                f"elevation {elevation:.1f}°"
            ),
            fontsize=8.8,
        )
        add_local_map_elements(axis, extent)
    axis = axes[3]
    lai_image = axis.imshow(
        lai,
        origin="lower",
        extent=extent,
        vmin=0,
        vmax=max(4.0, float(np.nanpercentile(lai, 98))),
        cmap=sns.light_palette(COLORS["olive"], as_cmap=True),
        interpolation="nearest",
    )
    axis.set_title("Independent effective LAI", fontsize=8.8)
    add_local_map_elements(axis, extent)
    for axis in axes:
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
    color_axis = figure.add_axes([0.15, 0.07, 0.48, 0.025])
    figure.colorbar(
        images[0],
        cax=color_axis,
        orientation="horizontal",
        label="Total shade ratio",
    )
    lai_axis = figure.add_axes([0.75, 0.07, 0.16, 0.025])
    figure.colorbar(
        lai_image,
        cax=lai_axis,
        orientation="horizontal",
        label="Effective LAI",
    )
    outputs.extend(save_dual(figure, "Figure4_LiDAR_optical_time_maps"))
    plt.close(figure)

    middle = int(np.argmin(np.abs(local_hours - 12)))
    component_values = [
        ("Building shade", building_maps[middle], "Blues"),
        (
            "Vegetation optical shade",
            vegetation_maps[middle],
            sns.light_palette(COLORS["olive"], as_cmap=True),
        ),
        ("Combined shade", combined_maps[middle], "magma_r"),
        (
            "Building-vegetation overlap",
            overlap_maps[middle],
            sns.light_palette(COLORS["orange"], as_cmap=True),
        ),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(10.0, 3.0))
    figure.subplots_adjust(
        left=0.055,
        right=0.94,
        bottom=0.14,
        top=0.70,
        wspace=0.14,
    )
    add_header(
        figure,
        "Building and vegetation components are optically separable",
        (
            "Representative midday map. Combined blocking uses multiplicative "
            "transmittance, so the overlap is not double-counted."
        ),
    )
    for axis, (title, values, cmap) in zip(
        axes,
        component_values,
        strict=True,
    ):
        image = axis.imshow(
            np.asarray(values),
            origin="lower",
            extent=extent,
            vmin=0,
            vmax=1,
            cmap=cmap,
            interpolation="nearest",
        )
        axis.set_title(title, fontsize=8.8)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        add_local_map_elements(axis, extent)
    color_axis = figure.add_axes([0.20, 0.055, 0.60, 0.025])
    figure.colorbar(
        image,
        cax=color_axis,
        orientation="horizontal",
        label="Shade ratio",
    )
    outputs.extend(save_dual(figure, "Figure5_LiDAR_component_maps"))
    plt.close(figure)
    return outputs


def write_methods_results(
    metrics: pd.DataFrame,
    doses: pd.DataFrame,
    reference: pd.DataFrame,
    audit: dict,
    total_ci: pd.DataFrame,
    sensitivity: pd.DataFrame | None = None,
) -> Path:
    primary = metric_row(
        metrics,
        subset="complete_all_sun",
        endpoint="combined_optical_primary",
        resolution_m=25.0,
    )
    high_sun = metric_row(
        metrics,
        subset="primary_complete_high_sun",
        endpoint="combined_optical_primary",
        resolution_m=25.0,
    )
    building_25 = metric_row(
        metrics,
        subset="complete_all_sun",
        endpoint="building_shadow_primary",
        resolution_m=25.0,
    )
    vegetation_25 = metric_row(
        metrics,
        subset="complete_all_sun",
        endpoint="vegetation_optical_primary",
        resolution_m=25.0,
    )
    dose = doses.loc[
        doses["weighting_scheme"].eq(
            "all_sun_horizontal_irradiance_proxy"
        )
    ].sort_values("resolution_m")
    dose_rows = "\n".join(
        (
            f"| {row.resolution_m:g} | {row.lidar_total_optical_dose:.3f} | "
            f"{row.model_combined_dose:.3f} | "
            f"{row.model_combined_dose-row.lidar_total_optical_dose:+.3f} |"
        )
        for row in dose.itertuples(index=False)
    )
    ci_low = float(total_ci.loc[total_ci["quantile"].eq(0.025), "bias"].iloc[0])
    ci_high = float(total_ci.loc[total_ci["quantile"].eq(0.975), "bias"].iloc[0])
    lai_mean = float(reference["lidar_lai_area_mean"].mean())
    lai_local = float(reference["lidar_lai_canopy_local_mean"].mean())
    gap_mean = float(reference["lidar_gap_fraction_mean"].mean())
    building_mean = float(reference["building_shadow_frac"].mean())
    vegetation_mean = float(
        reference["vegetation_optical_blocked_frac"].mean()
    )
    overlap_mean = float(
        reference[
            "building_vegetation_optical_overlap_frac"
        ].mean()
    )
    overlap_share = float(
        overlap_mean
        / reference["total_optical_blocked_frac"].mean()
        * 100.0
    )
    sensitivity_text = ""
    if sensitivity is not None:
        sensitivity_rows = "\n".join(
            (
                f"| {row.lidar_projection_coefficient:.2f} | "
                f"{row.irradiance_weighted_lidar_dose:.3f} | "
                f"{row.bias:+.3f} | {row.mae:.3f} |"
            )
            for row in sensitivity.itertuples(index=False)
        )
        sensitivity_text = f"""

## 8. LiDAR光学参数敏感性

保持2 m几何、短波消光系数和聚集指数不变，仅将LiDAR投影系数`G`设为0.45、0.50和0.55。较小的`G`对应较大的反演LAI。

| G | LiDAR辐射加权剂量 | 25 m偏差 | 25 m MAE |
|---:|---:|---:|---:|
{sensitivity_rows}
"""
    text = f"""# 凤凰城LiDAR光学一致外部验证：方法与结果

## 1. 验证目标

本分析检验原城市遮阴模型在独立点云几何和独立植被光学参数下能否重现建筑、植被及总短波遮阴剂量。主验证终点为模型组合遮阴比例与LiDAR光学组合遮阴比例的一致性；建筑和植被分量用于诊断误差来源。

## 2. 数据与样本

- 点云：USGS 3DEP Arizona Maricopa-Pinal 2020 B20机载LiDAR。
- 模型：凤凰城2019年城市遮阴输入与Bayer降尺度结果。
- 样本：72个分层抽样的1 km瓦片，每个瓦片取中心500 m样地；主分析保留城市覆盖率不低于95%的{audit['complete_city_tiles_95pct']}个样地。
- 时间：春分、夏至、秋分和冬至，每日09:00、12:00和15:00，共{len(reference)}个样地-时刻观测。
- 尺度：5、25、50和100 m Bayer亚网格。

## 3. 独立LAI与透射率

1. 分类点云提供地面、建筑和低/中/高植被几何；匹配的原始USGS LAZ提供脉冲与扫描角元数据。
2. 在20 m支持窗内，仅使用地面和植被首/单脉冲，排除建筑、噪声和未分类点。采用Jeffreys平滑估计间隙率：

   `P_gap = (N_ground + 0.5) / (N_ground + N_vegetation + 1)`

3. 依据Beer-Lambert反演面积平均有效LAI：

   `LAI_eff = -ln(P_gap) * cos(theta_scan) / G`

   其中LiDAR投影系数`G=0.5`。样本平均间隙率为{gap_mean:.3f}，面积平均有效LAI为{lai_mean:.2f}，冠层局地有效LAI为{lai_local:.2f}。
4. 20 m面积平均LAI除以点云冠层覆盖率，得到2 m冠层局地LAI；局地LAI限制在0-12，避免极小冠层比例导致不稳定放大。
5. 该LAI完全由LiDAR脉冲间隙率反演，不使用原模型的MODIS LAI，因此可独立检验植被光学分量。

## 4. 三维光学参考

1. 以2 m水平、2 m垂直分辨率构建地形、建筑和植被体素。
2. 建筑设为不透明体素；接收面位于地面或屋顶，因此建筑自身占地不会被误计为屋顶自遮阴。
3. 冠层深度设为植被高度的70%。植被体素光学厚度为：

   `tau = k * Omega * LAD * dz`

   其中短波消光系数`k=0.5`、聚集指数`Omega=0.9`，`LAD`为局地LAI除以冠层深度。
4. 对每个样地的12个真实太阳方位角和高度角执行GPU三维DDA光线追踪，分别得到建筑、植被、地形和组合透射率。
5. 组合遮阴按乘法透射率计算：`S_total = 1 - T_building*T_vegetation*T_terrain`，避免建筑-植被重叠的重复计数。

## 5. 模型匹配与统计

原模型使用相同样地、相同太阳角度和1.5 km上下文重新计算。按九个建筑-植被形态层恢复总体抽样权重。报告加权偏差、MAE、RMSE、Pearson相关、Lin一致性相关和校准斜率。95%置信区间采用层内样地整群bootstrap 1000次；同一样地的12个时刻保持成组抽取。

## 6. 主要结果

25 m在完整城市样地和全部太阳时刻下，模型与LiDAR光学总遮阴的相关系数为{primary.pearson_r:.2f}，偏差为{primary.bias:+.3f}，MAE为{primary.mae:.3f}，Lin CCC为{primary.lin_ccc:.2f}。高太阳角主分析的偏差为{high_sun.bias:+.3f}；其分层整群bootstrap 95%偏差区间为{ci_low:+.3f}至{ci_high:+.3f}。

### 分量与重叠

全部864个样地-时刻观测中，LiDAR建筑遮阴均值为{building_mean:.3f}，植被光学遮阴均值为{vegetation_mean:.3f}，建筑-植被光学重叠均值为{overlap_mean:.3f}，约占总光学遮阴均值的{overlap_share:.1f}%。在25 m尺度，建筑分量偏差为{building_25.bias:+.3f}、MAE为{building_25.mae:.3f}、Pearson相关为{building_25.pearson_r:.3f}；植被分量偏差为{vegetation_25.bias:+.3f}、MAE为{vegetation_25.mae:.3f}、Pearson相关为{vegetation_25.pearson_r:.3f}。因此，25 m对建筑空间差异的恢复明显优于植被空间差异；植被结果主要支持城市总体剂量，而非逐样地精细格局。

### 辐射加权总遮阴剂量

| Bayer尺度 (m) | LiDAR光学剂量 | 模型剂量 | 偏差 |
|---:|---:|---:|---:|
{dose_rows}

## 7. 科学解释

该验证不再把植被视为不透明几何包络，而是在LiDAR冠层几何上配置独立反演的有效LAI，并采用与原模型一致的光学方程。因此，总遮阴比较具有相同物理量定义，能够直接评价模型的植被与组合遮阴剂量。25 m在四个检验尺度中具有最小的总剂量偏差，并且该结论在`G=0.45-0.55`范围内保持稳定；5 m明显高估，50 m和100 m逐步低估。该证据支持“25 m可作为凤凰城城市总体遮阴剂量的默认尺度”，但不支持“所有尺度均准确”，也不支持“25 m已精确恢复局地植被遮阴格局”。尺度间结果应同时依据绝对偏差、MAE和一致性判断，不能仅凭城市总体均值接近即认定空间结构准确。

{sensitivity_text}

## 9. 边界与限制

- 本地USGS LAZ的回波字段全部表现为单回波，扫描角也为固定值。间隙率因此是单脉冲地面-植被比例，而非完整多回波波形反演；文中应使用“有效LAI/有效PAI”表述。
- 模型目标年为2019年，LiDAR为2020年，存在一年时相差异。
- 建筑与植被分类误差会传播到几何和间隙率。
- 当前外部验证仅覆盖凤凰城干旱型城市，不能直接外推至高层高密度或湿润森林型城市。
"""
    destination = OUTPUT / "Phoenix_LiDAR_optical_methods_results_CN.md"
    destination.write_text(text, encoding="utf-8")
    return destination


def render_html_report(
    methods_path: Path,
    metrics: pd.DataFrame,
) -> Path:
    primary = metric_row(
        metrics,
        subset="complete_all_sun",
        endpoint="combined_optical_primary",
        resolution_m=25.0,
    )
    methods = html.escape(methods_path.read_text(encoding="utf-8"))
    figure_items = "\n".join(
        (
            "<figure>"
            f'<img src="figures_png/{path.name}" alt="{path.stem}">'
            f"<figcaption>{html.escape(path.stem)}</figcaption>"
            "</figure>"
        )
        for path in sorted(PNG_DIRECTORY.glob("Figure*.png"))
    )
    report = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>凤凰城LiDAR光学一致外部验证</title>
<style>
body{{margin:0;background:#FCFCFD;color:#1F2430;font-family:Arial,"Microsoft YaHei",sans-serif}}
main{{max-width:1050px;margin:auto;padding:42px 26px 70px}}
h1{{font-size:30px;margin:0 0 8px}} h2{{font-size:21px;margin-top:34px}}
.lead{{font-size:17px;color:#6F768A;line-height:1.7}}
.metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}}
.metric{{border:1px solid #D7DBE7;background:white;padding:14px}}
.metric strong{{display:block;font-size:24px;color:#2E4780}}
figure{{margin:28px 0}} figure img{{width:100%;height:auto;background:white}}
figcaption{{font-size:13px;color:#6F768A;margin-top:7px}}
pre{{white-space:pre-wrap;background:white;border:1px solid #E6E8F0;padding:20px;line-height:1.65;font-family:Arial,"Microsoft YaHei",sans-serif}}
@media(max-width:720px){{.metrics{{grid-template-columns:1fr}}}}
</style>
</head>
<body><main data-report-audience="technical">
<h1>凤凰城LiDAR光学一致外部验证</h1>
<p class="lead">在2 m LiDAR几何上配置独立有效LAI和Beer-Lambert透射率，对2019年Bayer城市遮阴模型开展同太阳角度外部验证。</p>
<div class="metrics">
<div class="metric"><span>25 m Pearson r</span><strong>{primary.pearson_r:.2f}</strong></div>
<div class="metric"><span>25 m bias</span><strong>{primary.bias:+.3f}</strong></div>
<div class="metric"><span>25 m MAE</span><strong>{primary.mae:.3f}</strong></div>
</div>
{figure_items}
<h2>方法与结果全文</h2>
<pre>{methods}</pre>
</main></body></html>"""
    destination = OUTPUT / "Phoenix_LiDAR_optical_validation_report.html"
    destination.write_text(report, encoding="utf-8")
    return destination


def verify_raster_exports(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (float("nan"), float("nan")))
            rows.append(
                {
                    "file": path.name,
                    "format": path.suffix.lower().lstrip("."),
                    "width_px": image.width,
                    "height_px": image.height,
                    "dpi_x": float(dpi[0]),
                    "dpi_y": float(dpi[1]),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "figure_export_audit.csv", index=False)
    return result


def main() -> None:
    paired = pd.read_csv(
        OUTPUT / "phoenix_lidar_paired_predictions.csv",
        parse_dates=["time"],
    )
    metrics = pd.read_csv(OUTPUT / "validation_metrics.csv")
    doses = pd.read_csv(OUTPUT / "dose_summary.csv")
    samples = pd.read_csv(OUTPUT / "sample_audit.csv")
    reference = pd.read_csv(
        OUTPUT / "phoenix_lidar_optical_reference.csv",
        parse_dates=["time"],
    ).merge(
        samples[["file", "city_coverage", "sampling_weight"]],
        on="file",
        how="left",
        validate="many_to_one",
    )
    total_ci = pd.read_csv(
        OUTPUT / "bootstrap_total_optical_25m_ci.csv"
    )
    sensitivity_path = (
        OUTPUT / "optical_parameter_sensitivity_summary.csv"
    )
    sensitivity = (
        pd.read_csv(sensitivity_path)
        if sensitivity_path.exists()
        else None
    )
    audit = json.loads(
        (OUTPUT / "validation_audit.json").read_text(encoding="utf-8")
    )
    outputs: list[Path] = []
    outputs.extend(render_main_validation(paired, metrics, doses))
    outputs.extend(render_distributions(reference))
    outputs.extend(render_sample_map(samples))
    outputs.extend(render_optical_maps(reference, samples))
    outputs.extend(render_four_sample_component_maps(reference, samples))
    if sensitivity is not None:
        outputs.extend(render_optical_sensitivity(sensitivity))
    methods = write_methods_results(
        metrics,
        doses,
        reference,
        audit,
        total_ci,
        sensitivity,
    )
    report = render_html_report(methods, metrics)
    audit_table = verify_raster_exports(outputs)
    legacy_figures = OUTPUT / "figures"
    legacy_figures.mkdir(exist_ok=True)
    for directory, pattern in (
        (PNG_DIRECTORY, "*.png"),
        (TIF_DIRECTORY, "*.tif"),
    ):
        for path in directory.glob(pattern):
            shutil.copy2(path, legacy_figures / path.name)
    print(audit_table.to_string(index=False))
    print(methods)
    print(report)


if __name__ == "__main__":
    main()
