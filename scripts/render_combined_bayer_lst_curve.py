from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from urban_shade.figure_style import apply_nature_style


OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "custom_figure_styles"
    / "main_four_city_style_run"
    / "thermal"
)
CURVE_SOURCE = OUTPUT / "source_data_combined_bayer_lst_annual_morphology_adjusted.csv"
HEATMAP = OUTPUT / "city_physical_mechanism_screening_custom.png"
CITY_ORDER = ["Phoenix", "Paris", "New Delhi", "Madrid"]
CITY_COLORS = {
    "Phoenix": "#C76D3A",
    "Paris": "#4E73B3",
    "New Delhi": "#5B8D63",
    "Madrid": "#927133",
}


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


def draw_curves(axis, data: pd.DataFrame) -> None:
    for city in CITY_ORDER:
        values = data[data["city"].eq(city)].sort_values("shade_pct")
        color = CITY_COLORS[city]
        axis.fill_between(
            values["shade_pct"],
            values["delta_ci_low_c"],
            values["delta_ci_high_c"],
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        axis.plot(
            values["shade_pct"],
            values["delta_lst_c"],
            color=color,
            linewidth=1.6,
        )
        last = values.iloc[-1]
        label = axis.text(
            float(last["shade_pct"]) + 0.9,
            float(last["delta_lst_c"]),
            city,
            color=color,
            ha="left",
            va="center",
            fontsize=8.6,
        )
        label.set_path_effects(
            [path_effects.withStroke(linewidth=2.5, foreground="white")]
        )
    axis.axhline(0.0, color="#24272E", linestyle=":", linewidth=1.0)
    axis.set_xlabel("Annual Bayer shade dose (%)")
    axis.set_ylabel("Change from lowest shade (°C)")
    axis.set_xlim(0, 94)
    style_axis(axis)


def save_curve_figure(data: pd.DataFrame) -> tuple[Path, Path]:
    apply_nature_style(font_size=8.8)
    figure, axis = plt.subplots(figsize=(7.3, 4.7))
    figure.subplots_adjust(left=0.10, right=0.92, bottom=0.16, top=0.72)
    draw_curves(axis, data)
    axis.set_title("LST", loc="left", fontweight="bold")
    figure.text(
        0.10,
        0.965,
        "Annual Bayer shade-LST dose-response",
        ha="left",
        va="top",
        fontsize=13.2,
        fontweight="bold",
    )
    figure.text(
        0.10,
        0.875,
        "Morphology-adjusted curves are centered to each city's lowest plotted annual radiation-weighted shade level.",
        ha="left",
        va="top",
        fontsize=8.3,
        color="#6F7683",
    )
    png = OUTPUT / "combined_bayer_lst_annual_morphology_adjusted.png"
    tif = OUTPUT / "combined_bayer_lst_annual_morphology_adjusted.tif"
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
    plt.close(figure)
    return png, tif


def save_composite(curve_path: Path) -> Path:
    with Image.open(curve_path) as source:
        curve = source.convert("RGB")
    with Image.open(HEATMAP) as source:
        heatmap = source.convert("RGB")
    target_width = max(curve.width, heatmap.width)

    def resized(image: Image.Image) -> Image.Image:
        if image.width == target_width:
            return image
        height = int(round(image.height * target_width / image.width))
        return image.resize((target_width, height), Image.Resampling.LANCZOS)

    curve = resized(curve)
    heatmap = resized(heatmap)
    gap = max(40, target_width // 40)
    canvas = Image.new(
        "RGB",
        (target_width, curve.height + gap + heatmap.height),
        "white",
    )
    canvas.paste(curve, (0, 0))
    canvas.paste(heatmap, (0, curve.height + gap))
    destination = OUTPUT / "合并.jpg"
    canvas.save(destination, quality=95, dpi=(600, 600), subsampling=0)
    return destination


def main() -> None:
    data = pd.read_csv(CURVE_SOURCE)
    curve_path, _ = save_curve_figure(data)
    save_composite(curve_path)
    print(OUTPUT)


if __name__ == "__main__":
    main()
