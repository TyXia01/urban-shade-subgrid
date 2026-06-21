from __future__ import annotations

import math
import os
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import tifffile
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PIL import Image
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from urban_shade.location import load_location_config  # noqa: E402


OUTPUT = ROOT / "results" / "previous_analysis_high_quality_figures"
PNG_DIR = OUTPUT / "figures_png"
TIF_DIR = OUTPUT / "figures_tif"

CITY_CONFIG_NAMES = (
    "amsterdam.yaml",
    "phoenix.yaml",
    "tokyo.yaml",
    "rio_de_janeiro.yaml",
)
CITY_ORDER = ("Amsterdam", "Phoenix", "Tokyo", "Rio de Janeiro")
CITY_SLUGS = {
    "Amsterdam": "amsterdam",
    "Phoenix": "phoenix",
    "Tokyo": "tokyo",
    "Rio de Janeiro": "rio_de_janeiro",
}

TOKENS = {
    "surface": "#FFFFFF",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#000000",
}

FAMILIES = {
    "blue": {
        "xlight": "#EAF1FE",
        "light": "#CEDFFE",
        "base": "#A3BEFA",
        "mid": "#5477C4",
        "dark": "#2E4780",
    },
    "gold": {
        "xlight": "#FFF4C2",
        "light": "#FFEA8F",
        "base": "#FFE15B",
        "mid": "#B8A037",
        "dark": "#736422",
    },
    "orange": {
        "xlight": "#FFEDDE",
        "light": "#FFBDA1",
        "base": "#F0986E",
        "mid": "#CC6F47",
        "dark": "#804126",
    },
    "olive": {
        "xlight": "#D8ECBD",
        "light": "#BEEB96",
        "base": "#A3D576",
        "mid": "#71B436",
        "dark": "#386411",
    },
    "pink": {
        "xlight": "#FCDAD6",
        "light": "#F5BACC",
        "base": "#F390CA",
        "mid": "#BD569B",
        "dark": "#8A3A6F",
    },
}

CITY_COLORS = {
    "Amsterdam": FAMILIES["blue"]["mid"],
    "Phoenix": FAMILIES["orange"]["mid"],
    "Tokyo": FAMILIES["pink"]["mid"],
    "Rio de Janeiro": FAMILIES["olive"]["mid"],
    "Paris": FAMILIES["gold"]["dark"],
    "Pooled cities": TOKENS["ink"],
}

COMPONENT_LABELS = {
    "building_blocked": "Building shade",
    "vegetation_blocked": "Vegetation shade",
    "building_vegetation_joint": "Building-vegetation overlap",
    "building_vegetation_union": "Union shade",
    "building_vegetation_overlap_ratio": "Overlap ratio",
}

COMPONENT_COLORS = {
    "building_blocked": FAMILIES["blue"]["mid"],
    "vegetation_blocked": FAMILIES["olive"]["mid"],
    "building_vegetation_joint": FAMILIES["orange"]["mid"],
    "building_vegetation_union": FAMILIES["pink"]["mid"],
    "building_vegetation_overlap_ratio": FAMILIES["orange"]["dark"],
}

METHOD_LABELS = {
    "bayer": "Bayer ordered",
    "threshold": "Hard threshold",
    "continuous": "Continuous fraction",
    "bernoulli_ensemble": "Bernoulli ensemble",
    "blue_noise": "Blue-noise allocation",
}

METHOD_COLORS = {
    "bayer": FAMILIES["blue"]["dark"],
    "threshold": FAMILIES["orange"]["dark"],
    "continuous": FAMILIES["pink"]["dark"],
    "bernoulli_ensemble": FAMILIES["olive"]["dark"],
    "blue_noise": FAMILIES["gold"]["dark"],
}

PROXY_LABELS = {
    "shade": "Shade",
    "lai": "LAI",
    "vegetation_height": "Vegetation height",
    "building_volume": "Building volume",
    "building_surface": "Building surface area",
}

PROXY_COLORS = {
    "shade": FAMILIES["blue"]["dark"],
    "lai": FAMILIES["olive"]["mid"],
    "vegetation_height": FAMILIES["olive"]["dark"],
    "building_volume": FAMILIES["orange"]["dark"],
    "building_surface": FAMILIES["pink"]["dark"],
}

SHADE_CMAP = LinearSegmentedColormap.from_list(
    "shade_nature",
    [
        "#F7F7F6",
        FAMILIES["blue"]["xlight"],
        FAMILIES["blue"]["base"],
        FAMILIES["blue"]["mid"],
        FAMILIES["blue"]["dark"],
    ],
)
COMPONENT_CMAPS = {
    "building_blocked": LinearSegmentedColormap.from_list(
        "building_component",
        ["#F7F7F6", FAMILIES["blue"]["xlight"], FAMILIES["blue"]["base"], FAMILIES["blue"]["dark"]],
    ),
    "vegetation_blocked": LinearSegmentedColormap.from_list(
        "vegetation_component",
        ["#F7F7F6", FAMILIES["olive"]["xlight"], FAMILIES["olive"]["base"], FAMILIES["olive"]["dark"]],
    ),
    "building_vegetation_joint": LinearSegmentedColormap.from_list(
        "overlap_component",
        ["#F7F7F6", FAMILIES["orange"]["xlight"], FAMILIES["orange"]["base"], FAMILIES["orange"]["dark"]],
    ),
    "building_vegetation_union": SHADE_CMAP,
    "building_vegetation_overlap_ratio": LinearSegmentedColormap.from_list(
        "overlap_ratio",
        ["#F7F7F6", FAMILIES["gold"]["xlight"], FAMILIES["orange"]["base"], FAMILIES["orange"]["dark"]],
    ),
}
for cmap in [SHADE_CMAP, *COMPONENT_CMAPS.values()]:
    cmap.set_bad("#F1F2F4")


@dataclass
class ExportRecord:
    figure_id: str
    title: str
    png_path: Path
    tif_path: Path
    png_width_px: int
    png_height_px: int
    tif_width_px: int
    tif_height_px: int
    dpi: int
    source_files: str


EXPORTS: list[ExportRecord] = []


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Aptos",
                "Segoe UI",
                "DejaVu Sans",
                "sans-serif",
            ],
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": TOKENS["axis"],
            "xtick.color": TOKENS["muted"],
            "ytick.color": TOKENS["muted"],
            "text.color": TOKENS["ink"],
            "axes.labelcolor": TOKENS["ink"],
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "savefig.facecolor": TOKENS["surface"],
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    mpl.rcParams["axes.grid"] = False
    sns.set_theme(style="white", rc=mpl.rcParams)


def ensure_dirs() -> None:
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    TIF_DIR.mkdir(parents=True, exist_ok=True)


def relative_source(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def save_figure(
    fig: mpl.figure.Figure,
    figure_id: str,
    title: str,
    source_files: list[Path],
) -> None:
    png_path = PNG_DIR / f"{figure_id}.png"
    tif_path = TIF_DIR / f"{figure_id}.tif"
    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        facecolor=TOKENS["surface"],
        edgecolor="none",
    )
    plt.close(fig)

    with Image.open(png_path) as image:
        rgb = image.convert("RGB")
        png_size = rgb.size
        tifffile.imwrite(
            tif_path,
            np.asarray(rgb),
            photometric="rgb",
            compression="deflate",
            resolution=(600, 600),
            resolutionunit="INCH",
        )
    with Image.open(tif_path) as image:
        tif_size = image.size

    EXPORTS.append(
        ExportRecord(
            figure_id=figure_id,
            title=title,
            png_path=png_path,
            tif_path=tif_path,
            png_width_px=png_size[0],
            png_height_px=png_size[1],
            tif_width_px=tif_size[0],
            tif_height_px=tif_size[1],
            dpi=600,
            source_files="; ".join(relative_source(p) for p in source_files),
        )
    )


def add_chart_header(
    fig: mpl.figure.Figure,
    title: str,
    subtitle: str,
    *,
    x: float = 0.08,
    y: float = 0.97,
    title_width: int = 82,
    subtitle_width: int = 118,
) -> None:
    fig.text(
        x,
        y,
        textwrap.fill(title, title_width, break_long_words=False),
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        color=TOKENS["ink"],
    )
    fig.text(
        x,
        y - 0.045,
        textwrap.fill(subtitle, subtitle_width, break_long_words=False),
        ha="left",
        va="top",
        fontsize=9.5,
        color=TOKENS["muted"],
    )


def clean_axis(ax: mpl.axes.Axes, *, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, color=TOKENS["grid"], linewidth=0.7)
    ax.grid(False, axis="x" if grid_axis == "y" else "y")
    ax.spines["left"].set_color(TOKENS["axis"])
    ax.spines["bottom"].set_color(TOKENS["axis"])
    ax.tick_params(length=3, color=TOKENS["axis"])


def percent_axis(ax: mpl.axes.Axes, axis: str = "x") -> None:
    formatter = mticker.FuncFormatter(lambda value, _: f"{value * 100:.0f}")
    if axis == "x":
        ax.xaxis.set_major_formatter(formatter)
    else:
        ax.yaxis.set_major_formatter(formatter)


def format_lonlat_axes(ax: mpl.axes.Axes) -> None:
    ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.2f}°"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.2f}°"))
    ax.tick_params(labelsize=7.4, pad=1)
    for spine in ax.spines.values():
        spine.set_color("#AEB4BF")
        spine.set_linewidth(0.7)


def transform_bounds(
    bounds_projected: tuple[float, float, float, float],
    projected_crs: str,
) -> tuple[float, float, float, float]:
    left, bottom, right, top = bounds_projected
    transformer = Transformer.from_crs(projected_crs, "EPSG:4326", always_xy=True)
    xs = [left, left, right, right]
    ys = [bottom, top, bottom, top]
    lon, lat = transformer.transform(xs, ys)
    return min(lon), max(lon), min(lat), max(lat)


def add_scale_bar(ax: mpl.axes.Axes, extent: tuple[float, float, float, float]) -> None:
    lon_min, lon_max, lat_min, lat_max = extent
    lon_width = lon_max - lon_min
    lat_height = lat_max - lat_min
    lat_mid = (lat_min + lat_max) / 2
    width_km = abs(lon_width) * 111.32 * max(math.cos(math.radians(lat_mid)), 0.2)
    candidates = np.array([0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200], dtype=float)
    valid = candidates[candidates <= width_km / 4]
    bar_km = float(valid[-1] if len(valid) else candidates[0])
    degrees = bar_km / (111.32 * max(math.cos(math.radians(lat_mid)), 0.2))
    x0 = lon_min + 0.065 * lon_width
    y0 = lat_min + 0.065 * lat_height
    ax.plot([x0, x0 + degrees], [y0, y0], color=TOKENS["ink"], lw=2.2, solid_capstyle="butt")
    ax.plot([x0, x0], [y0 - 0.005 * lat_height, y0 + 0.005 * lat_height], color=TOKENS["ink"], lw=1.2)
    ax.plot(
        [x0 + degrees, x0 + degrees],
        [y0 - 0.005 * lat_height, y0 + 0.005 * lat_height],
        color=TOKENS["ink"],
        lw=1.2,
    )
    label = f"{bar_km:g} km"
    ax.text(
        x0 + degrees / 2,
        y0 + 0.024 * lat_height,
        label,
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=TOKENS["ink"],
        bbox=dict(facecolor=(1, 1, 1, 0.72), edgecolor="none", pad=1.2),
    )


def add_north_arrow(ax: mpl.axes.Axes) -> None:
    ax.annotate(
        "N",
        xy=(0.925, 0.9),
        xytext=(0.925, 0.76),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=TOKENS["ink"], lw=1.1),
        color=TOKENS["ink"],
        bbox=dict(facecolor=(1, 1, 1, 0.72), edgecolor="none", pad=0.8),
    )


def load_city_configs() -> dict[str, object]:
    return {
        load_location_config(ROOT / "configs" / name).name: load_location_config(
            ROOT / "configs" / name
        )
        for name in CITY_CONFIG_NAMES
    }


def city_masked(field: np.ndarray, city_fraction: np.ndarray) -> np.ndarray:
    return np.where(city_fraction > 0, field, np.nan)


def render_component_density() -> None:
    source = ROOT / "results" / "four_cities" / "component_distributions" / "component_density_source_data.csv"
    density = pd.read_csv(source)
    metrics = [
        "building_blocked",
        "vegetation_blocked",
        "building_vegetation_overlap_ratio",
    ]
    fig, axes = plt.subplots(
        len(metrics),
        1,
        figsize=(7.8, 8.7),
        sharex=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.08, hspace=0.33)
    add_chart_header(
        fig,
        "Distribution of shading components across full city grids",
        "Weighted density curves use city-fraction weights; vertical ticks mark weighted medians for each city.",
    )
    for ax, metric in zip(axes, metrics):
        subset = density.loc[density["metric"] == metric]
        for city in CITY_ORDER:
            city_df = subset.loc[subset["city"] == city]
            if city_df.empty:
                continue
            color = CITY_COLORS[city]
            ax.plot(
                city_df["x"],
                city_df["density"],
                color=color,
                lw=1.8,
                label=city,
            )
            median = float(city_df["weighted_median"].iloc[0])
            ax.axvline(median, color=color, lw=1.0, ls=":", alpha=0.85)
        ax.set_ylabel("Density")
        ax.set_title(COMPONENT_LABELS[metric], loc="left", fontweight="bold", pad=4)
        clean_axis(ax)
        ax.set_xlim(0, 1)
    axes[-1].set_xlabel("Blocked shortwave share (%)")
    percent_axis(axes[-1], "x")
    handles = [
        Line2D([0], [0], color=CITY_COLORS[city], lw=2, label=city)
        for city in CITY_ORDER
    ]
    axes[0].legend(handles=handles, ncol=4, loc="upper right", frameon=False)
    save_figure(
        fig,
        "Figure_P01_component_density_distributions",
        "Distribution of shading components across full city grids",
        [source],
    )


def render_component_overlap_summary() -> None:
    source = ROOT / "results" / "four_cities" / "component_distributions" / "city_component_summary.csv"
    summary = pd.read_csv(source)
    summary["building_only"] = (
        summary["building_blocked_mean"] - summary["building_vegetation_joint_mean"]
    ).clip(lower=0)
    summary["vegetation_only"] = (
        summary["vegetation_blocked_mean"] - summary["building_vegetation_joint_mean"]
    ).clip(lower=0)
    summary["overlap"] = summary["building_vegetation_joint_mean"]
    summary = summary.set_index("city").loc[list(CITY_ORDER)].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.5), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.16, wspace=0.32)
    add_chart_header(
        fig,
        "Building and vegetation shade overlap is city-specific",
        "Stacked bars decompose mean blocked shortwave into building-only, vegetation-only and overlapping shares; dots show overlap as a share of union shade.",
    )
    ax = axes[0]
    x = np.arange(len(summary))
    bottoms = np.zeros(len(summary))
    parts = [
        ("building_only", "Building only", FAMILIES["blue"]["mid"]),
        ("vegetation_only", "Vegetation only", FAMILIES["olive"]["mid"]),
        ("overlap", "Overlap", FAMILIES["orange"]["mid"]),
    ]
    for key, label, color in parts:
        values = summary[key].to_numpy()
        ax.bar(
            x,
            values,
            bottom=bottoms,
            color=color,
            edgecolor=TOKENS["panel"],
            linewidth=0.8,
            label=label,
        )
        bottoms += values
    ax.set_xticks(x, summary["city"], rotation=18, ha="right")
    ax.set_ylabel("Mean blocked SW share (%)")
    percent_axis(ax, "y")
    clean_axis(ax)
    ax.legend(loc="upper left", frameon=False)
    ax = axes[1]
    overlap = summary["overlap_share_of_building_vegetation_union"]
    ax.scatter(overlap, summary["city"], s=62, color=FAMILIES["orange"]["dark"], zorder=3)
    for _, row in summary.iterrows():
        ax.plot([0, row["overlap_share_of_building_vegetation_union"]], [row["city"], row["city"]], color=FAMILIES["orange"]["light"], lw=3)
        ax.text(
            row["overlap_share_of_building_vegetation_union"] + 0.01,
            row["city"],
            f"{row['overlap_share_of_building_vegetation_union'] * 100:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            color=TOKENS["ink"],
        )
    ax.set_xlim(0, max(0.35, float(overlap.max()) * 1.25))
    ax.set_xlabel("Overlap / union shade (%)")
    percent_axis(ax, "x")
    clean_axis(ax, grid_axis="x")
    save_figure(
        fig,
        "Figure_P02_component_overlap_summary",
        "Building and vegetation shade overlap is city-specific",
        [source],
    )


def render_component_maps(configs: dict[str, object]) -> None:
    base = ROOT / "results" / "four_cities" / "component_distributions"
    components = [
        "building_blocked",
        "vegetation_blocked",
        "building_vegetation_joint",
        "building_vegetation_overlap_ratio",
    ]
    for city in CITY_ORDER:
        config = configs[city]
        source = base / f"{config.slug}_component_fields.npz"
        with np.load(source) as data:
            city_fraction = data["city_fraction"].astype(float)
            bounds = tuple(data["bounds_projected"].tolist())
            extent = transform_bounds(bounds, config.projected_crs)
            arrays = {component: city_masked(data[component].astype(float), city_fraction) for component in components}
        fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.4), constrained_layout=False)
        fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.08, hspace=0.18, wspace=0.12)
        add_chart_header(
            fig,
            f"{city}: component-level shade distribution map",
            "All panels use WGS84 longitude-latitude axes; grey cells are outside the city boundary mask.",
        )
        for ax, component in zip(axes.ravel(), components):
            image = ax.imshow(
                arrays[component],
                cmap=COMPONENT_CMAPS[component],
                vmin=0,
                vmax=1,
                extent=extent,
                origin="upper",
                interpolation="nearest",
            )
            ax.set_title(COMPONENT_LABELS[component], loc="left", fontweight="bold", pad=3)
            format_lonlat_axes(ax)
            add_scale_bar(ax, extent)
            add_north_arrow(ax)
            cax = inset_axes(
                ax,
                width="34%",
                height="3.8%",
                loc="lower right",
                borderpad=1.25,
            )
            cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
            cbar.set_ticks([0, 1])
            cbar.set_ticklabels(["0", "100%"])
            cbar.outline.set_linewidth(0.4)
            cbar.ax.tick_params(labelsize=6.2, pad=1, length=2)
        save_figure(
            fig,
            f"Figure_P03_{config.slug}_component_maps",
            f"{city}: component-level shade distribution map",
            [source],
        )


def render_period_alluvial() -> None:
    source = ROOT / "results" / "four_cities" / "four_city_period_shapley.csv"
    df = pd.read_csv(source)
    periods = ["Morning", "Midday", "Evening"]
    components = [
        ("building_shapley", "Building", FAMILIES["blue"]["mid"]),
        ("vegetation_shapley", "Vegetation", FAMILIES["olive"]["mid"]),
        ("terrain_shapley", "Terrain", "#A9AFB8"),
    ]
    for city in CITY_ORDER:
        city_df = df.loc[df["city"] == city].set_index("period").loc[periods]
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
        fig.subplots_adjust(left=0.10, right=0.96, top=0.78, bottom=0.13)
        add_chart_header(
            fig,
            f"{city}: source contribution flow across the day",
            "Static Sankey-style alluvial chart decomposes morning, midday and evening total shade into building, vegetation and terrain Shapley components.",
            title_width=70,
            subtitle_width=95,
        )
        x_positions = np.arange(len(periods), dtype=float)
        bar_width = 0.18
        segments: dict[str, list[tuple[float, float]]] = {}
        for component_key, _, _ in components:
            segments[component_key] = []
        for x, period in zip(x_positions, periods):
            bottom = 0.0
            for component_key, label, color in components:
                value = float(city_df.loc[period, component_key])
                ax.add_patch(
                    Rectangle(
                        (x - bar_width / 2, bottom),
                        bar_width,
                        value,
                        facecolor=color,
                        edgecolor=TOKENS["panel"],
                        lw=0.8,
                        zorder=3,
                    )
                )
                segments[component_key].append((bottom, bottom + value))
                if value > 0.025:
                    ax.text(
                        x,
                        bottom + value / 2,
                        f"{value * 100:.1f}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color=TOKENS["panel"] if component_key != "terrain_shapley" else TOKENS["ink"],
                        fontweight="bold" if component_key != "terrain_shapley" else "normal",
                    )
                bottom += value
        for component_key, _, color in components:
            for i in range(len(periods) - 1):
                y0a, y0b = segments[component_key][i]
                y1a, y1b = segments[component_key][i + 1]
                polygon = Polygon(
                    [
                        (x_positions[i] + bar_width / 2, y0a),
                        (x_positions[i] + bar_width / 2, y0b),
                        (x_positions[i + 1] - bar_width / 2, y1b),
                        (x_positions[i + 1] - bar_width / 2, y1a),
                    ],
                    closed=True,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.20,
                    zorder=1,
                )
                ax.add_patch(polygon)
        ax.set_xlim(-0.45, len(periods) - 0.55)
        ax.set_ylim(0, max(0.82, float(city_df["combined_blocked_mean"].max()) * 1.15))
        ax.set_xticks(x_positions, periods)
        ax.set_ylabel("Mean blocked SW contribution (%)")
        percent_axis(ax, "y")
        clean_axis(ax)
        handles = [Patch(color=color, label=label) for _, label, color in components]
        ax.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)
        save_figure(
            fig,
            f"Figure_P04_{CITY_SLUGS[city]}_period_sankey",
            f"{city}: source contribution flow across the day",
            [source],
        )


def render_h1_accuracy() -> None:
    source = ROOT / "results" / "bayer_sensitivity" / "total_dose_accuracy" / "total_dose_accuracy_summary.csv"
    comparison_source = ROOT / "results" / "bayer_sensitivity" / "total_dose_accuracy" / "total_dose_method_comparisons.csv"
    decision_source = ROOT / "results" / "bayer_sensitivity" / "total_dose_accuracy" / "total_dose_h1_decision.csv"
    accuracy = pd.read_csv(source)
    comparisons = pd.read_csv(comparison_source)
    accuracy["resolution_m"] = pd.to_numeric(accuracy["resolution_m"], errors="coerce")
    comparisons["resolution_m"] = pd.to_numeric(comparisons["resolution_m"], errors="coerce")
    comparisons = comparisons.dropna(subset=["resolution_m"])
    method_order = ["bayer", "threshold", "continuous", "bernoulli_ensemble", "blue_noise"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.16, wspace=0.30)
    add_chart_header(
        fig,
        "H1 benchmark shows scale-dependent Bayer total-dose accuracy",
        "Panel A compares absolute total-dose error against the high-resolution reference; Panel B shows Bayer win rate relative to each non-Bayer baseline.",
        title_width=92,
        subtitle_width=120,
    )
    ax = axes[0]
    for method in method_order:
        subset = accuracy.loc[accuracy["method"] == method].sort_values("resolution_m")
        ax.plot(
            subset["resolution_m"],
            subset["mean_absolute_total_dose_error"],
            marker="o",
            lw=1.9,
            ms=5.0,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
    margin = float(accuracy["equivalence_margin_absolute"].iloc[0])
    ax.axhline(margin, color=TOKENS["ink"], lw=1.0, ls=":", label="2% equivalence margin")
    ax.set_xlabel("Subgrid resolution (m)")
    ax.set_ylabel("Mean absolute total-dose error")
    ax.set_xticks(sorted(accuracy["resolution_m"].unique()))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    clean_axis(ax)
    ax.text(-0.10, 1.02, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, ncol=1)
    ax = axes[1]
    win = comparisons.loc[comparisons["baseline"] != "bayer"].copy()
    win["baseline_label"] = win["baseline"].map(METHOD_LABELS)
    for baseline, group in win.groupby("baseline", sort=False):
        group = group.sort_values("resolution_m")
        ax.plot(
            group["resolution_m"],
            group["bayer_win_rate"],
            marker="o",
            lw=1.8,
            color=METHOD_COLORS.get(baseline, TOKENS["muted"]),
            label=METHOD_LABELS.get(baseline, baseline),
        )
    ax.axhline(0.5, color=TOKENS["ink"], lw=1.0, ls=":")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Subgrid resolution (m)")
    ax.set_ylabel("Bayer paired win rate")
    ax.set_xticks(sorted(accuracy["resolution_m"].unique()))
    percent_axis(ax, "y")
    clean_axis(ax)
    ax.text(-0.13, 1.02, "B", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", frameon=False)
    save_figure(
        fig,
        "Figure_P05_h1_total_dose_accuracy",
        "H1 benchmark shows scale-dependent Bayer total-dose accuracy",
        [source, comparison_source, decision_source],
    )


def render_full_city_dose_comparison() -> None:
    source = ROOT / "results" / "bayer_sensitivity" / "full_city_resolution_maps_25_50_100" / "complete_city_shade_dose_summary.csv"
    summary = pd.read_csv(source)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.7), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.15, wspace=0.28)
    add_chart_header(
        fig,
        "Complete-city shade dose changes with Bayer subgrid scale",
        "All estimates are evaluated on a common 100 m city grid; 25 m is the reference scale for relative change.",
    )
    ax = axes[0]
    for city in CITY_ORDER:
        subset = summary.loc[summary["city"] == city].sort_values("resolution_m")
        ax.plot(
            subset["resolution_m"],
            subset["mean_shade_dose"],
            color=CITY_COLORS[city],
            marker="o",
            lw=1.9,
            label=city,
        )
    ax.set_xlabel("Bayer subgrid resolution (m)")
    ax.set_ylabel("Mean city shade dose (%)")
    ax.set_xticks([25, 50, 100])
    percent_axis(ax, "y")
    clean_axis(ax)
    ax.legend(loc="upper right", frameon=False)
    ax.text(-0.10, 1.02, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax = axes[1]
    change = summary.loc[summary["resolution_m"] == 100].set_index("city").loc[list(CITY_ORDER)]
    y = np.arange(len(change))
    ax.axvline(0, color=TOKENS["ink"], lw=1.0)
    ax.barh(
        y,
        change["relative_change_from_25m_pct"],
        color=[CITY_COLORS[city] for city in change.index],
        edgecolor=TOKENS["panel"],
    )
    for idx, value in enumerate(change["relative_change_from_25m_pct"]):
        ha = "right" if value < 0 else "left"
        offset = -1 if value < 0 else 1
        ax.text(value + offset, idx, f"{value:.1f}%", va="center", ha=ha, fontsize=8.5)
    ax.set_yticks(y, change.index)
    ax.set_xlabel("100 m change from 25 m (%)")
    clean_axis(ax, grid_axis="x")
    ax.text(-0.13, 1.02, "B", transform=ax.transAxes, fontsize=12, fontweight="bold")
    save_figure(
        fig,
        "Figure_P06_complete_city_dose_comparison",
        "Complete-city shade dose changes with Bayer subgrid scale",
        [source],
    )


def map_extent_from_npz(data: np.lib.npyio.NpzFile, config) -> tuple[float, float, float, float]:
    if "bounds_lonlat" in data.files:
        lon_min, lat_min, lon_max, lat_max = data["bounds_lonlat"].tolist()
        return float(lon_min), float(lon_max), float(lat_min), float(lat_max)
    bounds = tuple(data["bounds_projected"].tolist())
    return transform_bounds(bounds, config.projected_crs)


def render_full_city_resolution_maps(configs: dict[str, object]) -> None:
    base = ROOT / "results" / "bayer_sensitivity" / "full_city_resolution_maps_25_50_100"
    resolutions = [25, 50, 100]
    for city in CITY_ORDER:
        config = configs[city]
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.7), constrained_layout=False)
        fig.subplots_adjust(left=0.05, right=0.89, top=0.76, bottom=0.12, wspace=0.10)
        add_chart_header(
            fig,
            f"{city}: complete-city Bayer shade maps",
            "Maps show mean blocked shortwave fraction from nine standardized solar directions; all panels are displayed in WGS84.",
            title_width=86,
            subtitle_width=120,
        )
        last_im = None
        sources = []
        for ax, resolution in zip(axes, resolutions):
            source = base / f"{config.slug}_{resolution:g}m_full_fields.npz"
            sources.append(source)
            with np.load(source) as data:
                field = city_masked(data["mean_combined_blocked"].astype(float), data["city_fraction"].astype(float))
                extent = map_extent_from_npz(data, config)
            last_im = ax.imshow(
                field,
                cmap=SHADE_CMAP,
                vmin=0,
                vmax=1,
                extent=extent,
                origin="upper",
                interpolation="nearest",
            )
            ax.set_title(f"{resolution:g} m subgrid", loc="left", fontweight="bold", pad=3)
            format_lonlat_axes(ax)
            add_scale_bar(ax, extent)
            add_north_arrow(ax)
        cax = fig.add_axes([0.91, 0.22, 0.018, 0.46])
        cbar = fig.colorbar(last_im, cax=cax)
        cbar.set_label("Mean shade dose", fontsize=8.5)
        cbar.ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
        cbar.ax.tick_params(labelsize=7.5)
        save_figure(
            fig,
            f"Figure_P07_{config.slug}_complete_city_25_50_100m_maps",
            f"{city}: complete-city Bayer shade maps",
            sources,
        )


def render_tile_multiscale_maps(configs: dict[str, object]) -> None:
    base = ROOT / "results" / "bayer_sensitivity" / "real_city_multiscale"
    tile_source = base / "real_city_multiscale_tiles.csv"
    tiles = pd.read_csv(tile_source).set_index("slug")
    resolutions = [1, 5, 10, 30]
    for city in CITY_ORDER:
        config = configs[city]
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 4.1), constrained_layout=False)
        fig.subplots_adjust(left=0.05, right=0.90, top=0.75, bottom=0.13, wspace=0.10)
        add_chart_header(
            fig,
            f"{city}: representative-tile Bayer maps at 1-30 m",
            "The tile-based sensitivity plate includes the added 1 m and 5 m scales; all panels share a 100 m evaluation grid and WGS84 axes.",
            title_width=88,
            subtitle_width=123,
        )
        tile = tiles.loc[config.slug]
        extent = (
            float(tile["west_lon"]),
            float(tile["east_lon"]),
            float(tile["south_lat"]),
            float(tile["north_lat"]),
        )
        sources = [tile_source]
        last_im = None
        for ax, resolution in zip(axes, resolutions):
            source = base / f"{config.slug}_{resolution:g}m_100m_fields.npz"
            sources.append(source)
            with np.load(source) as data:
                field = city_masked(data["mean_combined_blocked"].astype(float), data["city_fraction"].astype(float))
            last_im = ax.imshow(
                field,
                cmap=SHADE_CMAP,
                vmin=0,
                vmax=1,
                extent=extent,
                origin="upper",
                interpolation="nearest",
            )
            ax.set_title(f"{resolution:g} m", loc="left", fontweight="bold", pad=3)
            format_lonlat_axes(ax)
            add_scale_bar(ax, extent)
            add_north_arrow(ax)
        cax = fig.add_axes([0.92, 0.22, 0.018, 0.42])
        cbar = fig.colorbar(last_im, cax=cax)
        cbar.set_label("Mean shade dose", fontsize=8.5)
        cbar.ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
        cbar.ax.tick_params(labelsize=7.5)
        save_figure(
            fig,
            f"Figure_P08_{config.slug}_tile_1_5_10_30m_maps",
            f"{city}: representative-tile Bayer maps at 1-30 m",
            sources,
        )


def render_tile_multiscale_summary() -> None:
    source = ROOT / "results" / "bayer_sensitivity" / "real_city_multiscale" / "real_city_multiscale_scale_metrics.csv"
    pairwise_source = ROOT / "results" / "bayer_sensitivity" / "real_city_multiscale" / "real_city_multiscale_pairwise.csv"
    scales = pd.read_csv(source)
    pairwise = pd.read_csv(pairwise_source)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.16, wspace=0.30)
    add_chart_header(
        fig,
        "Added 1 m and 5 m Bayer scales stabilize representative-tile dose",
        "Panel A compares mean dose by subgrid scale; Panel B reports pairwise MAE against the 1 m reference.",
        title_width=90,
        subtitle_width=118,
    )
    ax = axes[0]
    for city in CITY_ORDER:
        subset = scales.loc[scales["city"] == city].sort_values("nominal_resolution_m")
        ax.plot(
            subset["nominal_resolution_m"],
            subset["mean_blocking"],
            marker="o",
            lw=1.9,
            color=CITY_COLORS[city],
            label=city,
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 30])
    ax.get_xaxis().set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.set_xlabel("Subgrid resolution (m)")
    ax.set_ylabel("Mean tile shade dose (%)")
    percent_axis(ax, "y")
    clean_axis(ax)
    ax.legend(loc="lower left", frameon=False)
    ax.text(-0.11, 1.02, "A", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax = axes[1]
    reference = pairwise.loc[pairwise["reference_scale_m"] == 1.0].copy()
    for city in CITY_ORDER:
        subset = reference.loc[reference["city"] == city].sort_values("comparison_scale_m")
        ax.plot(
            subset["comparison_scale_m"],
            subset["mae"],
            marker="o",
            lw=1.9,
            color=CITY_COLORS[city],
            label=city,
        )
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 30])
    ax.get_xaxis().set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.set_xlabel("Comparison scale (m)")
    ax.set_ylabel("MAE against 1 m reference")
    clean_axis(ax)
    ax.text(-0.12, 1.02, "B", transform=ax.transAxes, fontsize=12, fontweight="bold")
    save_figure(
        fig,
        "Figure_P09_tile_multiscale_dose_summary",
        "Added 1 m and 5 m Bayer scales stabilize representative-tile dose",
        [source, pairwise_source],
    )


def render_thermal_dose_response() -> None:
    source = ROOT / "results" / "thermal_dose_response" / "dose_response_curves.csv"
    curves = pd.read_csv(source)
    curves = curves.loc[
        (curves["period"] == "annual")
        & (curves["model"] == "morphology_adjusted")
        & (curves["metric"] == "LST")
    ].copy()
    fig, axes = plt.subplots(1, 1, figsize=(6.2, 4.8), sharex=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.16, wspace=0.22)
    add_chart_header(
        fig,
        "Annual shade-LST dose-response curves",
        "Curves are morphology-adjusted and centered to each city's lowest observed annual radiation-weighted shade level.",
        title_width=88,
        subtitle_width=116,
    )
    for ax, metric in zip(axes, ["LST"], strict=True):
        metric_df = curves.loc[curves["metric"] == metric]
        for city, city_df in metric_df.groupby("city", sort=False):
            city_df = city_df.sort_values("shade_mean")
            baseline = float(city_df["prediction_c"].iloc[0])
            line = city_df["prediction_c"] - baseline
            low = city_df["ci_low_c"] - baseline
            high = city_df["ci_high_c"] - baseline
            color = CITY_COLORS.get(city, TOKENS["muted"])
            ax.plot(city_df["shade_mean"], line, color=color, lw=1.8, label=city)
            ax.fill_between(city_df["shade_mean"], low, high, color=color, alpha=0.10, linewidth=0)
        ax.axhline(0, color=TOKENS["ink"], lw=1.0, ls=":")
        ax.set_title(metric, loc="left", fontweight="bold")
        ax.set_xlabel("Annual shade dose (%)")
        ax.set_ylabel("Change from lowest shade (°C)")
        percent_axis(ax, "x")
        clean_axis(ax)
    axes[0].legend(loc="lower left", frameon=False, ncol=1)
    save_figure(
        fig,
        "Figure_P10_annual_shade_temperature_dose_response",
        "Annual shade-LST dose-response curves",
        [source],
    )


def render_temperature_contrasts() -> None:
    source = ROOT / "results" / "thermal_dose_response" / "dose_response_contrasts.csv"
    contrasts = pd.read_csv(source)
    metrics = ["LST"]
    contrasts = contrasts.loc[
        (contrasts["period"] == "annual")
        & (contrasts["model"] == "morphology_adjusted")
        & (contrasts["metric"].isin(metrics))
    ].copy()
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(5.8 * len(metrics), 4.7),
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.20, right=0.98, top=0.76, bottom=0.15, wspace=0.12)
    add_chart_header(
        fig,
        "High-shade minus low-shade annual LST contrasts",
        "Contrasts compare the 90th and 10th annual shade percentiles under morphology-adjusted models; negative values support cooling.",
        title_width=88,
        subtitle_width=120,
    )
    for ax, metric in zip(axes, metrics, strict=True):
        subset = contrasts.loc[contrasts["metric"] == metric].set_index("city")
        subset = subset.loc[[city for city in CITY_ORDER if city in subset.index]]
        y = np.arange(len(subset))
        values = subset["delta_p90_minus_p10_c"]
        errors_low = values - subset["ci_low_c"]
        errors_high = subset["ci_high_c"] - values
        ax.axvline(0, color=TOKENS["ink"], lw=1.0, ls=":")
        ax.errorbar(
            values,
            y,
            xerr=[errors_low, errors_high],
            fmt="o",
            color=FAMILIES["blue"]["dark"],
            ecolor=FAMILIES["blue"]["base"],
            elinewidth=1.4,
            capsize=3,
            ms=5,
        )
        ax.set_yticks(y, subset.index)
        ax.set_title(metric, loc="left", fontweight="bold")
        ax.set_xlabel("P90 - P10 shade contrast (°C)")
        clean_axis(ax, grid_axis="x")
    save_figure(
        fig,
        "Figure_P11_annual_temperature_contrasts",
        "High-shade minus low-shade annual LST contrasts",
        [source],
    )


def render_proxy_cooling_contrasts() -> None:
    source = ROOT / "results" / "proxy_cooling_analysis" / "proxy_cooling_contrasts.csv"
    contrasts = pd.read_csv(source)
    outcomes = ["hot_day_lst"]
    titles = {"hot_day_lst": "Hot-day LST"}
    subset = contrasts.loc[
        (contrasts["scope"] == "random_effects_meta")
        & (contrasts["model"] == "conditional")
        & (contrasts["outcome"].isin(outcomes))
    ].copy()
    fig, axes = plt.subplots(
        1,
        len(outcomes),
        figsize=(6.4 * len(outcomes), 4.8),
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.30, right=0.98, top=0.76, bottom=0.15, wspace=0.12)
    add_chart_header(
        fig,
        "Cooling-effect comparison across shade and morphology proxies",
        "Random-effects pooled P90-P10 contrasts use conditional models; negative values indicate lower temperature at higher proxy dose.",
        title_width=88,
        subtitle_width=116,
    )
    proxy_order = ["shade", "lai", "vegetation_height", "building_volume", "building_surface"]
    for ax, outcome in zip(axes, outcomes, strict=True):
        out = subset.loc[subset["outcome"] == outcome].set_index("proxy").loc[proxy_order]
        y = np.arange(len(out))
        values = out["p90_minus_p10_c"]
        ax.axvline(0, color=TOKENS["ink"], lw=1.0, ls=":")
        for idx, (proxy, row) in enumerate(out.iterrows()):
            ax.plot(
                [row["ci_low_c"], row["ci_high_c"]],
                [idx, idx],
                color=PROXY_COLORS[proxy],
                lw=2.2,
                alpha=0.85,
            )
            ax.scatter(
                row["p90_minus_p10_c"],
                idx,
                s=56,
                color=PROXY_COLORS[proxy],
                edgecolor=TOKENS["panel"],
                linewidth=0.8,
                zorder=3,
            )
        ax.set_yticks(y, [PROXY_LABELS[p] for p in proxy_order])
        ax.set_title(titles[outcome], loc="left", fontweight="bold")
        ax.set_xlabel("P90 - P10 contrast (°C)")
        clean_axis(ax, grid_axis="x")
    save_figure(
        fig,
        "Figure_P12_proxy_cooling_contrasts",
        "Cooling-effect comparison across shade and morphology proxies",
        [source],
    )


def render_proxy_dose_response_curves() -> None:
    source = ROOT / "results" / "proxy_cooling_analysis" / "proxy_dose_response_curves.csv"
    curves = pd.read_csv(source)
    outcomes = ["hot_day_lst"]
    titles = {"hot_day_lst": "Hot-day LST"}
    subset = curves.loc[
        (curves["city"] == "Pooled cities")
        & (curves["model"] == "conditional")
        & (curves["outcome"].isin(outcomes))
    ].copy()
    proxy_order = ["shade", "lai", "vegetation_height", "building_volume", "building_surface"]
    fig, axes = plt.subplots(
        1,
        len(outcomes),
        figsize=(6.4 * len(outcomes), 4.8),
        sharex=True,
    )
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.16, wspace=0.22)
    add_chart_header(
        fig,
        "Dose-response curves for shade and urban-form proxies",
        "Pooled conditional curves compare standardized proxy doses from low to high exposure; shaded ribbons show 95% confidence intervals.",
        title_width=90,
        subtitle_width=118,
    )
    for ax, outcome in zip(axes, outcomes, strict=True):
        out = subset.loc[subset["outcome"] == outcome]
        for proxy in proxy_order:
            proxy_df = out.loc[out["proxy"] == proxy].sort_values("standardized_dose")
            if proxy_df.empty:
                continue
            color = PROXY_COLORS[proxy]
            ax.plot(
                proxy_df["standardized_dose"],
                proxy_df["temperature_difference_c"],
                color=color,
                lw=1.8,
                label=PROXY_LABELS[proxy],
            )
            ax.fill_between(
                proxy_df["standardized_dose"],
                proxy_df["ci_low_c"],
                proxy_df["ci_high_c"],
                color=color,
                alpha=0.09,
                linewidth=0,
            )
        ax.axhline(0, color=TOKENS["ink"], lw=1.0, ls=":")
        ax.set_title(titles[outcome], loc="left", fontweight="bold")
        ax.set_xlabel("Standardized proxy dose")
        ax.set_ylabel("Temperature difference (°C)")
        clean_axis(ax)
    axes[0].legend(loc="lower left", frameon=False)
    save_figure(
        fig,
        "Figure_P13_proxy_dose_response_curves",
        "Dose-response curves for shade and urban-form proxies",
        [source],
    )


def write_audit_and_readme() -> None:
    audit = pd.DataFrame(
        [
            {
                "figure_id": row.figure_id,
                "title": row.title,
                "png_path": str(row.png_path),
                "tif_path": str(row.tif_path),
                "png_width_px": row.png_width_px,
                "png_height_px": row.png_height_px,
                "tif_width_px": row.tif_width_px,
                "tif_height_px": row.tif_height_px,
                "dpi": row.dpi,
                "source_files": row.source_files,
            }
            for row in EXPORTS
        ]
    )
    audit_path = OUTPUT / "figure_export_audit.csv"
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

    readme = OUTPUT / "README_CN.md"
    lines = [
        "# 前期分析高质量图件导出",
        "",
        "本文件夹收集前期分析的统一出版级制图结果。脚本仅读取已完成的 CSV/NPZ 结果并重绘图件，不重新估计遮阴、温度或代理指标模型。",
        "",
        "## 导出规范",
        "",
        "- PNG 与 TIFF 同时导出，分辨率均为 600 dpi。",
        "- 地图图件采用 WGS84 经纬度坐标轴，并包含比例尺、图例/色标与指北针。",
        "- 色彩采用低饱和 Nature 风格：蓝色表示遮阴/建筑方法，橄榄色表示植被，橙色表示重叠或对照，灰色用于参考线与非城市区域。",
        "- `figure_export_audit.csv` 记录每张图的像素尺寸、导出路径和来源数据。",
        "",
        "## 图件清单",
        "",
    ]
    for row in EXPORTS:
        lines.append(f"- `{row.figure_id}`: {row.title}")
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    ensure_dirs()
    setup_style()
    configs = load_city_configs()

    render_component_density()
    render_component_overlap_summary()
    render_component_maps(configs)
    render_period_alluvial()
    render_h1_accuracy()
    render_full_city_dose_comparison()
    render_full_city_resolution_maps(configs)
    render_tile_multiscale_maps(configs)
    render_tile_multiscale_summary()
    render_thermal_dose_response()
    render_temperature_contrasts()
    render_proxy_cooling_contrasts()
    render_proxy_dose_response_curves()
    write_audit_and_readme()
    print(f"Exported {len(EXPORTS)} figures to {OUTPUT}")


if __name__ == "__main__":
    main()
