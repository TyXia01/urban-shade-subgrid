from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from urban_shade.figure_style import apply_nature_style


SOURCE = (
    PROJECT_ROOT
    / "results"
    / "true_solar_time_periods"
    / "true_solar_continuous_curve_summary.csv"
)
OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "custom_figure_styles"
    / "main_four_city_style_run"
    / "spatiotemporal"
)

CITY_ORDER = ["Phoenix", "Paris", "New Delhi", "Madrid"]
CITY_COLORS = {
    "Phoenix": "#C76D3A",
    "Paris": "#4E73B3",
    "New Delhi": "#5B8D63",
    "Madrid": "#927133",
}
COMPONENTS = [
    ("building", "Building shade"),
    ("vegetation", "Vegetation shade"),
    ("overlap", "Building-vegetation overlap"),
]


def style_axis(axis) -> None:
    axis.set_facecolor("#FFFFFF")
    axis.grid(False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#000000")
    axis.spines["bottom"].set_color("#000000")
    axis.spines["left"].set_linewidth(0.8)
    axis.spines["bottom"].set_linewidth(0.8)
    axis.tick_params(axis="both", colors="#000000", width=0.8, length=3)
    axis.xaxis.label.set_color("#000000")
    axis.yaxis.label.set_color("#000000")


def save_dual(figure, stem: str) -> tuple[Path, Path]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    png = OUTPUT / f"{stem}.png"
    tif = OUTPUT / f"{stem}.tif"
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


def plot_city_curves(axis, data: pd.DataFrame, component: str) -> None:
    for city in CITY_ORDER:
        values = data[
            data["city"].eq(city) & data["component"].eq(component)
        ].sort_values("solar_time_hour")
        if values.empty:
            continue
        x = values["solar_time_hour"].to_numpy(float)
        mean = values["weighted_mean"].to_numpy(float) * 100.0
        low = values["ci_low"].to_numpy(float) * 100.0
        high = values["ci_high"].to_numpy(float) * 100.0
        smooth_mean = gaussian_filter1d(mean, sigma=2.0, mode="nearest")
        smooth_low = gaussian_filter1d(low, sigma=2.0, mode="nearest")
        smooth_high = gaussian_filter1d(high, sigma=2.0, mode="nearest")
        dense_x = np.linspace(x.min(), x.max(), 300)
        dense_mean = PchipInterpolator(x, smooth_mean)(dense_x)
        dense_low = PchipInterpolator(x, smooth_low)(dense_x)
        dense_high = PchipInterpolator(x, smooth_high)(dense_x)
        color = CITY_COLORS[city]
        axis.fill_between(
            dense_x,
            dense_low,
            dense_high,
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        axis.plot(
            dense_x,
            dense_mean,
            color=color,
            linewidth=1.55,
            label=city,
        )
    style_axis(axis)


def render_total(data: pd.DataFrame) -> tuple[Path, Path]:
    apply_nature_style(font_size=8.8)
    figure, axis = plt.subplots(figsize=(7.2, 3.45))
    figure.subplots_adjust(left=0.10, right=0.985, bottom=0.20, top=0.70)
    plot_city_curves(axis, data, "total")
    axis.set_xlabel("True solar time (hour)")
    axis.set_ylabel("Combined shade dose (%)")
    axis.legend(loc="upper right", ncol=4, frameon=False)
    figure.text(
        0.10,
        0.965,
        "Continuous true-solar-time shade-dose trajectories",
        ha="left",
        va="top",
        fontsize=13.2,
        fontweight="bold",
    )
    figure.text(
        0.10,
        0.865,
        "Curves use 2019 hourly solar geometry and shortwave weights; ribbons show 95% spatial-block bootstrap confidence intervals.",
        ha="left",
        va="top",
        fontsize=8.4,
        color="#6F7683",
    )
    paths = save_dual(figure, "true_solar_total_continuous_curve_ci")
    plt.close(figure)
    return paths


def render_components(data: pd.DataFrame) -> tuple[Path, Path]:
    apply_nature_style(font_size=8.6)
    figure, axes = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True)
    figure.subplots_adjust(left=0.10, right=0.985, bottom=0.10, top=0.80, hspace=0.43)
    for axis, (component, title) in zip(axes, COMPONENTS, strict=True):
        plot_city_curves(axis, data, component)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_ylabel("Dose (%)")
    axes[-1].set_xlabel("True solar time (hour)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.845), ncol=4, frameon=False)
    figure.text(
        0.10,
        0.985,
        "Continuous component shade trajectories across the day",
        ha="left",
        va="top",
        fontsize=13.2,
        fontweight="bold",
    )
    figure.text(
        0.10,
        0.925,
        "Curves follow true solar time using 2019 hourly shortwave weights; ribbons show 95% spatial-block bootstrap confidence intervals.",
        ha="left",
        va="top",
        fontsize=8.4,
        color="#6F7683",
    )
    paths = save_dual(figure, "true_solar_component_continuous_curves_ci")
    plt.close(figure)
    return paths


def copy_alias(source_stem: str, alias_stem: str) -> None:
    for extension in (".png", ".tif"):
        source = OUTPUT / f"{source_stem}{extension}"
        alias = OUTPUT / f"{alias_stem}{extension}"
        alias.write_bytes(source.read_bytes())


def main() -> None:
    data = pd.read_csv(SOURCE)
    render_total(data)
    render_components(data)
    copy_alias(
        "true_solar_total_continuous_curve_ci",
        "true_solar_total_temporal_curve_ci",
    )
    copy_alias(
        "true_solar_component_continuous_curves_ci",
        "true_solar_component_temporal_curves_ci",
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
