from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from urban_shade.baselines import continuous_fraction_baseline
from urban_shade.config import SolarDirection
from urban_shade.figure_style import apply_nature_style
from urban_shade.lidar_validation import _context_scene
from urban_shade.location import load_location_config
from urban_shade.raytrace_gpu import trace_and_aggregate_directions_gpu
from urban_shade.real_multiscale import load_saved_city_bundle
from urban_shade.types import GridSpec, OpticalParameters
from urban_shade.voxel import voxelize_scene


OUTPUT = ROOT / "results" / "phoenix_lidar_validation"
PNG_DIR = OUTPUT / "figures_png"
TIF_DIR = OUTPUT / "figures_tif"
PNG_DIR.mkdir(parents=True, exist_ok=True)
TIF_DIR.mkdir(parents=True, exist_ok=True)

METHOD_LABELS = {
    "lidar_reference": "LiDAR optical reference",
    "bayer": "Bayer ordered",
    "threshold": "Hard threshold",
    "bernoulli_ensemble": "Bernoulli ensemble",
    "blue_noise": "Blue-noise allocation",
    "continuous": "Continuous fraction",
}

COLORS = {
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "blue": "#5477C4",
    "teal": "#168486",
    "orange": "#CC6F47",
    "green": "#5E9C76",
    "purple": "#8B75A6",
}


def save_dual(figure: plt.Figure, stem: str) -> tuple[Path, Path]:
    png = PNG_DIR / f"{stem}.png"
    tif = TIF_DIR / f"{stem}.tif"
    figure.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.04)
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
    return png, tif


def crop_core(
    values: np.ndarray,
    *,
    context_west: float,
    context_south: float,
    resolution_m: float,
    core_bounds: tuple[float, float, float, float],
) -> np.ndarray:
    xmin, ymin, xmax, ymax = core_bounds
    x0 = int(round((xmin - context_west) / resolution_m))
    x1 = int(round((xmax - context_west) / resolution_m))
    y0 = int(round((ymin - context_south) / resolution_m))
    y1 = int(round((ymax - context_south) / resolution_m))
    return values[y0:y1, x0:x1].astype(np.float32)


def aggregate_reference_to_model_grid(
    reference: np.ndarray,
    *,
    extent: tuple[float, float, float, float],
    resolution_m: float,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = extent
    ncols = int(round((xmax - xmin) / resolution_m))
    nrows = int(round((ymax - ymin) / resolution_m))
    y_size, x_size = reference.shape
    x_centres = xmin + (np.arange(x_size) + 0.5) * ((xmax - xmin) / x_size)
    y_centres = ymin + (np.arange(y_size) + 0.5) * ((ymax - ymin) / y_size)
    x_index = np.clip(((x_centres - xmin) / resolution_m).astype(int), 0, ncols - 1)
    y_index = np.clip(((y_centres - ymin) / resolution_m).astype(int), 0, nrows - 1)
    sums = np.zeros((nrows, ncols), dtype=np.float64)
    counts = np.zeros((nrows, ncols), dtype=np.float64)
    for row, target_row in enumerate(y_index):
        cols = x_index
        np.add.at(sums[target_row], cols, reference[row])
        np.add.at(counts[target_row], cols, np.isfinite(reference[row]).astype(float))
    return np.divide(
        sums,
        counts,
        out=np.full((nrows, ncols), np.nan, dtype=np.float32),
        where=counts > 0,
    ).astype(np.float32)


def metric_row(reference: np.ndarray, estimate: np.ndarray, method: str) -> dict[str, float | str]:
    valid = np.isfinite(reference) & np.isfinite(estimate)
    ref = reference[valid].astype(float)
    est = estimate[valid].astype(float)
    error = est - ref
    if len(ref) > 2 and np.std(ref) > 1e-12 and np.std(est) > 1e-12:
        pearson = float(np.corrcoef(ref, est)[0, 1])
    else:
        pearson = np.nan
    return {
        "method": method,
        "method_label": METHOD_LABELS[method],
        "reference_mean": float(np.nanmean(reference)),
        "estimate_mean": float(np.nanmean(estimate)),
        "bias": float(np.nanmean(error)),
        "mae": float(np.nanmean(np.abs(error))),
        "rmse": float(math.sqrt(np.nanmean(error**2))),
        "pearson_r": pearson,
    }


def add_map_elements(axis: plt.Axes, extent: tuple[float, float, float, float]) -> None:
    xmin, xmax, ymin, ymax = extent
    scale = 100.0
    x0 = xmin + 0.06 * (xmax - xmin)
    y0 = ymin + 0.07 * (ymax - ymin)
    axis.plot([x0, x0 + scale], [y0, y0], color="white", linewidth=3.5, solid_capstyle="butt")
    axis.plot([x0, x0 + scale], [y0, y0], color=COLORS["ink"], linewidth=1.4, solid_capstyle="butt")
    axis.text(
        x0 + scale / 2.0,
        y0 + 0.025 * (ymax - ymin),
        "100 m",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=COLORS["ink"],
    )
    nx = xmin + 0.90 * (xmax - xmin)
    ny = ymin + 0.12 * (ymax - ymin)
    axis.annotate(
        "N",
        xy=(nx, ny + 0.095 * (ymax - ymin)),
        xytext=(nx, ny),
        ha="center",
        va="center",
        color=COLORS["ink"],
        fontsize=8.5,
        arrowprops={"arrowstyle": "-|>", "color": COLORS["ink"], "lw": 1.2},
    )


def render_maps(
    maps: dict[str, np.ndarray],
    metrics: pd.DataFrame,
    *,
    extent: tuple[float, float, float, float],
    time_label: str,
    solar: SolarDirection,
) -> tuple[Path, Path]:
    apply_nature_style(font_size=8.8)
    order = [
        "lidar_reference",
        "bayer",
        "threshold",
        "bernoulli_ensemble",
        "blue_noise",
        "continuous",
    ]
    figure, axes = plt.subplots(2, 3, figsize=(9.2, 6.35), constrained_layout=False)
    figure.subplots_adjust(left=0.055, right=0.90, bottom=0.07, top=0.83, wspace=0.08, hspace=0.20)
    image = None
    for axis, method in zip(axes.flat, order):
        image = axis.imshow(
            maps[method],
            origin="lower",
            extent=extent,
            vmin=0.0,
            vmax=1.0,
            cmap="magma_r",
            interpolation="nearest",
        )
        mean = float(metrics.set_index("method").loc[method, "estimate_mean"])
        axis.set_title(f"{METHOD_LABELS[method]}\nmean={mean:.3f}", loc="left", fontsize=9.2, fontweight="bold")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_aspect("equal")
        add_map_elements(axis, extent)
    colorbar = figure.colorbar(image, ax=axes.ravel().tolist(), fraction=0.030, pad=0.025)
    colorbar.set_label("Shortwave shade ratio", fontsize=8.8)
    figure.text(
        0.055,
        0.965,
        "Phoenix LiDAR reference and subpixel allocation method maps",
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        color=COLORS["ink"],
    )
    figure.text(
        0.055,
        0.925,
        (
            f"Representative 500 m LiDAR plot, {time_label}; "
            f"solar azimuth={solar.azimuth_deg:.1f} deg, elevation={solar.elevation_deg:.1f} deg. "
            "Model maps use a 25 m subgrid."
        ),
        ha="left",
        va="top",
        fontsize=8.7,
        color=COLORS["muted"],
    )
    return save_dual(figure, "Figure7_Phoenix_LiDAR_subpixel_method_maps")


def render_metrics(metrics: pd.DataFrame) -> tuple[Path, Path]:
    apply_nature_style(font_size=9.2)
    frame = metrics[metrics["method"].ne("lidar_reference")].copy()
    colors = {
        "bayer": COLORS["blue"],
        "threshold": COLORS["orange"],
        "bernoulli_ensemble": COLORS["green"],
        "blue_noise": COLORS["teal"],
        "continuous": COLORS["purple"],
    }
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=False)
    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.25, top=0.76, wspace=0.33)
    x = np.arange(len(frame))
    reference_mean = float(metrics.loc[metrics["method"].eq("lidar_reference"), "estimate_mean"].iloc[0])
    axes[0].axhline(reference_mean, color=COLORS["ink"], linestyle=":", linewidth=1.2, label="LiDAR reference")
    axes[0].bar(
        x,
        frame["estimate_mean"],
        color=[colors[m] for m in frame["method"]],
        edgecolor=COLORS["ink"],
        linewidth=0.4,
    )
    axes[0].set_xticks(x, frame["method_label"], rotation=28, ha="right")
    axes[0].set_ylabel("Mean shade ratio")
    axes[0].set_title("Dose comparison", loc="left", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].bar(
        x,
        frame["mae"],
        color=[colors[m] for m in frame["method"]],
        edgecolor=COLORS["ink"],
        linewidth=0.4,
    )
    axes[1].set_xticks(x, frame["method_label"], rotation=28, ha="right")
    axes[1].set_ylabel("Cell-wise MAE vs LiDAR")
    axes[1].set_title("Map error after 25 m aggregation", loc="left", fontsize=11, fontweight="bold")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(False)
    figure.text(
        0.09,
        0.965,
        "Subpixel allocation methods differ in both dose and spatial error",
        ha="left",
        va="top",
        fontsize=13.5,
        fontweight="bold",
        color=COLORS["ink"],
    )
    figure.text(
        0.09,
        0.89,
        "MAE is computed after aggregating the 2 m LiDAR optical map to 25 m cells.",
        ha="left",
        va="top",
        fontsize=8.8,
        color=COLORS["muted"],
    )
    return save_dual(figure, "Figure8_Phoenix_LiDAR_subpixel_method_comparison")


def render_cached_outputs() -> tuple[tuple[Path, Path], tuple[Path, Path]]:
    """Re-render the saved comparison products without repeating ray tracing."""
    map_cache = OUTPUT / "phoenix_lidar_subpixel_method_maps.npz"
    metric_cache = OUTPUT / "phoenix_lidar_subpixel_method_map_metrics.csv"
    with np.load(map_cache) as cached:
        extent = tuple(float(value) for value in cached["extent"])
        maps = {
            name: np.asarray(cached[name], dtype=np.float32)
            for name in (
                "lidar_reference",
                "bayer",
                "threshold",
                "bernoulli_ensemble",
                "blue_noise",
                "continuous",
            )
        }
    metrics = pd.read_csv(metric_cache)
    first = metrics.iloc[0]
    solar = SolarDirection(
        azimuth_deg=float(first["solar_azimuth"]),
        elevation_deg=float(first["solar_elevation"]),
    )
    map_paths = render_maps(
        maps,
        metrics,
        extent=extent,
        time_label=str(first["time_utc"]),
        solar=solar,
    )
    metric_paths = render_metrics(metrics)
    return map_paths, metric_paths


def main() -> None:
    cache = OUTPUT / "representative_optical_maps.npz"
    paired_path = OUTPUT / "phoenix_lidar_paired_predictions.csv"
    if not cache.exists() or not paired_path.exists():
        raise FileNotFoundError("Run Phoenix LiDAR validation before rendering method maps.")
    with np.load(cache, allow_pickle=True) as source:
        tile_file = str(source["tile_file"].item())
        extent = tuple(float(value) for value in source["extent"])
        reference_maps = np.asarray(source["combined"], dtype=np.float32)
        local_hours = np.asarray(source["local_hours"])
    reference = reference_maps[1]

    paired = pd.read_csv(paired_path)
    rows = paired[
        paired["file"].eq(tile_file)
        & paired["period"].eq("midday")
        & paired["resolution_m"].eq(25.0)
    ].copy()
    rows["solar_elevation_rank"] = rows["solar_elevation"].rank(method="first", ascending=False)
    row = rows.sort_values("solar_elevation_rank").iloc[0]
    core_bounds = (
        float(row["core_xmin"]),
        float(row["core_ymin"]),
        float(row["core_xmax"]),
        float(row["core_ymax"]),
    )
    solar = SolarDirection(
        azimuth_deg=float(row["solar_azimuth"]),
        elevation_deg=float(row["solar_elevation"]),
    )

    location = load_location_config(ROOT / "configs" / "phoenix.yaml")
    bundle = load_saved_city_bundle(location)
    scene, context_west, context_south = _context_scene(
        bundle,
        core_bounds,
        halo_m=1500.0,
    )
    grid = GridSpec(
        coarse_resolution_m=500.0,
        subcell_resolution_m=25.0,
        vertical_resolution_m=5.0,
        evaluation_resolution_m=25.0,
    )
    optical = OpticalParameters(
        extinction_coefficient=0.5,
        clumping_index=0.9,
        crown_fraction=0.7,
        min_vegetation_height_m=1.0,
        min_lai=0.1,
        lai_is_area_mean=True,
    )
    directions = (solar,)
    maps: dict[str, np.ndarray] = {"lidar_reference": reference}
    for method in ("bayer", "threshold", "blue_noise"):
        voxel = voxelize_scene(
            scene,
            grid,
            optical,
            building_method=method,
            vegetation_method=method,
            building_phase=(0, 0),
            vegetation_phase=(3, 5),
            rng=np.random.default_rng(20260607),
        )
        result = trace_and_aggregate_directions_gpu(voxel, directions, aggregation_factor=1)[0]
        maps[method] = crop_core(
            1.0 - result.combined_transmittance,
            context_west=context_west,
            context_south=context_south,
            resolution_m=25.0,
            core_bounds=core_bounds,
        )
    bernoulli_maps = []
    for repeat in range(20):
        voxel = voxelize_scene(
            scene,
            grid,
            optical,
            building_method="bernoulli",
            vegetation_method="bernoulli",
            building_phase=(0, 0),
            vegetation_phase=(3, 5),
            rng=np.random.default_rng(20260607 + repeat),
        )
        result = trace_and_aggregate_directions_gpu(voxel, directions, aggregation_factor=1)[0]
        bernoulli_maps.append(
            crop_core(
                1.0 - result.combined_transmittance,
                context_west=context_west,
                context_south=context_south,
                resolution_m=25.0,
                core_bounds=core_bounds,
            )
        )
    maps["bernoulli_ensemble"] = np.nanmean(np.stack(bernoulli_maps), axis=0).astype(np.float32)
    continuous = continuous_fraction_baseline(
        scene,
        optical,
        azimuth_deg=solar.azimuth_deg,
        elevation_deg=solar.elevation_deg,
        cells_per_coarse_side=grid.subcells_per_coarse,
    )
    maps["continuous"] = crop_core(
        1.0 - continuous.combined_transmittance,
        context_west=context_west,
        context_south=context_south,
        resolution_m=25.0,
        core_bounds=core_bounds,
    )

    reference_25m = aggregate_reference_to_model_grid(
        reference,
        extent=extent,
        resolution_m=25.0,
    )
    metrics = [
        {
            "method": "lidar_reference",
            "method_label": METHOD_LABELS["lidar_reference"],
            "reference_mean": float(np.nanmean(reference)),
            "estimate_mean": float(np.nanmean(reference)),
            "bias": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "pearson_r": 1.0,
        }
    ]
    for method in ("bayer", "threshold", "bernoulli_ensemble", "blue_noise", "continuous"):
        metrics.append(metric_row(reference_25m, maps[method], method))
    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.insert(0, "tile_file", tile_file)
    metrics_frame.insert(1, "time_utc", str(row["time"]))
    metrics_frame.insert(2, "solar_azimuth", solar.azimuth_deg)
    metrics_frame.insert(3, "solar_elevation", solar.elevation_deg)
    metrics_frame.to_csv(
        OUTPUT / "phoenix_lidar_subpixel_method_map_metrics.csv",
        index=False,
    )
    np.savez_compressed(
        OUTPUT / "phoenix_lidar_subpixel_method_maps.npz",
        extent=np.asarray(extent, dtype=np.float64),
        reference_25m=reference_25m,
        **{name: value.astype(np.float32) for name, value in maps.items()},
    )
    map_paths = render_maps(
        maps,
        metrics_frame,
        extent=extent,
        time_label=f"{row['time']} (midday)",
        solar=solar,
    )
    metric_paths = render_metrics(metrics_frame)
    print(metrics_frame.to_string(index=False))
    print("Figures:")
    for path in (*map_paths, *metric_paths):
        print(path)


if __name__ == "__main__":
    if "--render-only" in sys.argv:
        render_cached_outputs()
    else:
        main()
