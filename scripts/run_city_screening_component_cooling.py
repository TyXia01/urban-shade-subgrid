from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from urban_shade.component_cooling import run_component_cooling_analysis
from urban_shade.thermal_response import (
    load_thermal_config,
    run_thermal_dose_response,
)


def _set_geo_environment() -> None:
    prefix = Path(sys.prefix)
    os.environ.setdefault("CONDA_PREFIX", str(prefix))
    for key, relative in {
        "GDAL_DATA": ("Library", "share", "gdal"),
        "PROJ_LIB": ("Library", "share", "proj"),
    }.items():
        candidate = prefix.joinpath(*relative)
        if candidate.exists():
            os.environ[key] = str(candidate)


def _export_tif_counterparts(directory: Path) -> list[Path]:
    paths = []
    for png in sorted(directory.glob("*.png")):
        tif = png.with_suffix(".tif")
        with Image.open(png) as image:
            image.save(tif, dpi=(600, 600))
        paths.append(tif)
    return paths


def _pick_columns(
    frame: pd.DataFrame,
    *,
    prefix: str,
    effect_column: str,
    support_column: str,
) -> pd.DataFrame:
    output = frame.copy()
    return output.rename(
        columns={
            effect_column: f"{prefix}_effect_c",
            "ci_low_c": f"{prefix}_ci_low_c",
            "ci_high_c": f"{prefix}_ci_high_c",
            "p_negative": f"{prefix}_p_negative",
            support_column: f"{prefix}_supports_cooling",
        }
    )


def build_city_screening_table(output: Path) -> pd.DataFrame:
    contrasts = pd.read_csv(output / "dose_response_contrasts.csv")
    total_annual = contrasts[
        (contrasts["metric"] == "LST")
        & (contrasts["period"] == "annual")
        & (contrasts["model"] == "morphology_adjusted")
    ][
        [
            "city",
            "delta_p90_minus_p10_c",
            "ci_low_c",
            "ci_high_c",
            "p_negative",
            "supports_negative_hypothesis",
        ]
    ]
    total_annual = _pick_columns(
        total_annual,
        prefix="total_annual",
        effect_column="delta_p90_minus_p10_c",
        support_column="supports_negative_hypothesis",
    )

    daily = pd.read_csv(output / "weather_adjusted_daily_shade_effects.csv")
    total_daily = daily[
        (daily["scope"] == "city")
        & (daily["metric"] == "LST")
        & (daily["adjustment"] == "weather_adjusted")
        & (daily["spatial_model"] == "morphology_adjusted")
    ][
        [
            "city",
            "effect_c_per_0_1_shade",
            "ci_low_c",
            "ci_high_c",
            "p_negative",
            "supports_negative_hypothesis",
        ]
    ]
    total_daily = _pick_columns(
        total_daily,
        prefix="total_daily",
        effect_column="effect_c_per_0_1_shade",
        support_column="supports_negative_hypothesis",
    )

    component_dir = output / "component_cooling"
    component_annual = pd.read_csv(
        component_dir / "annual_component_linear_effects.csv"
    )
    component_annual = component_annual[
        (component_annual["scope"] == "city")
        & (component_annual["metric"] == "LST")
        & (component_annual["period"] == "annual")
        & (component_annual["model"] == "morphology_adjusted")
    ][
        [
            "city",
            "component",
            "effect_c_per_0_1_component_shade",
            "ci_low_c",
            "ci_high_c",
            "p_negative",
            "supports_cooling",
        ]
    ]
    component_daily = pd.read_csv(
        component_dir / "daily_component_weather_adjusted_effects.csv"
    )
    component_daily = component_daily[
        (component_daily["scope"] == "city")
        & (component_daily["metric"] == "LST")
        & (component_daily["adjustment"] == "weather_adjusted")
        & (component_daily["model"] == "morphology_adjusted")
    ][
        [
            "city",
            "component",
            "effect_c_per_0_1_component_shade",
            "ci_low_c",
            "ci_high_c",
            "p_negative",
            "supports_cooling",
        ]
    ]

    table = total_annual.merge(total_daily, on="city", how="outer")
    for component in ("building", "vegetation"):
        annual = _pick_columns(
            component_annual[component_annual["component"] == component].drop(
                columns="component"
            ),
            prefix=f"{component}_annual",
            effect_column="effect_c_per_0_1_component_shade",
            support_column="supports_cooling",
        )
        daily_part = _pick_columns(
            component_daily[component_daily["component"] == component].drop(
                columns="component"
            ),
            prefix=f"{component}_daily",
            effect_column="effect_c_per_0_1_component_shade",
            support_column="supports_cooling",
        )
        table = table.merge(annual, on="city", how="outer")
        table = table.merge(daily_part, on="city", how="outer")

    table["total_mechanism_supported"] = (
        table["total_annual_supports_cooling"]
        & table["total_daily_supports_cooling"]
    )
    table["building_mechanism_supported"] = (
        table["building_annual_supports_cooling"]
        & table["building_daily_supports_cooling"]
    )
    table["vegetation_mechanism_supported"] = (
        table["vegetation_annual_supports_cooling"]
        & table["vegetation_daily_supports_cooling"]
    )
    table["mechanism_score"] = (
        table["total_mechanism_supported"].astype(int)
        + table["building_mechanism_supported"].astype(int)
        + table["vegetation_mechanism_supported"].astype(int)
    )
    role = np.select(
        [
            table["mechanism_score"] >= 3,
            table["total_mechanism_supported"]
            & table["building_mechanism_supported"],
            table["total_mechanism_supported"],
        ],
        [
            "core_dual_component_city",
            "building_dominant_mechanism_city",
            "total_shade_mechanism_city",
        ],
        default="heterogeneity_or_contrast_city",
    )
    table["recommended_role"] = role
    table = table.sort_values(
        ["mechanism_score", "total_annual_effect_c"],
        ascending=[False, True],
    )
    return table


def save_city_screening_figure(table: pd.DataFrame, path: Path) -> Path:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#FCFCFD",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#D7DBE7",
            "axes.labelcolor": "#1F2430",
            "xtick.color": "#6F768A",
            "ytick.color": "#6F768A",
            "grid.color": "#E6E8F0",
            "text.color": "#1F2430",
        }
    )
    metrics = [
        ("total_annual", "Total annual"),
        ("total_daily", "Total daily"),
        ("building_annual", "Building annual"),
        ("building_daily", "Building daily"),
        ("vegetation_annual", "Vegetation annual"),
        ("vegetation_daily", "Vegetation daily"),
    ]
    plot = table.set_index("city")
    cities = plot.index.tolist()
    values = np.array(
        [[plot.loc[city, f"{metric}_effect_c"] for metric, _ in metrics] for city in cities],
        dtype=float,
    )
    supports = np.array(
        [
            [
                bool(plot.loc[city, f"{metric}_supports_cooling"])
                for metric, _ in metrics
            ]
            for city in cities
        ],
        dtype=bool,
    )

    figure, axis = plt.subplots(figsize=(10.8, 5.2))
    norm = mpl.colors.TwoSlopeNorm(
        vmin=float(np.nanmin(values)),
        vcenter=0.0,
        vmax=float(np.nanmax(values)),
    )
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "cooling_screen",
        ["#0F9D75", "#F5F6FA", "#CC6F47"],
    )
    image = axis.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    axis.set_xticks(np.arange(len(metrics)), [label for _, label in metrics])
    axis.set_yticks(np.arange(len(cities)), cities)
    axis.tick_params(axis="x", rotation=25)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            label = f"{value:.3f}"
            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=8.7,
                color="#1F2430",
                fontweight="bold" if supports[row, column] else "normal",
            )
            if supports[row, column]:
                axis.scatter(
                    column + 0.36,
                    row - 0.32,
                    s=34,
                    marker="*",
                    color="#1F2430",
                    linewidth=0.0,
                    zorder=3,
                )
    axis.set_xticks(np.arange(-0.5, len(metrics), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(cities), 1), minor=True)
    axis.grid(which="minor", color="#FFFFFF", linewidth=2.0)
    axis.tick_params(which="minor", bottom=False, left=False)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.032, pad=0.03)
    colorbar.set_label("LST effect (deg C)")
    figure.suptitle(
        "City screening for shade cooling mechanisms",
        x=0.06,
        y=0.975,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.06,
        0.90,
        (
            "Values are morphology-adjusted LST effects; stars mark "
            "significant negative cooling evidence."
        ),
        fontsize=9.8,
        color="#6F768A",
        va="top",
    )
    figure.tight_layout(rect=(0.04, 0.06, 0.98, 0.86))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=600)
    plt.close(figure)
    return path


def main() -> None:
    _set_geo_environment()
    config = load_thermal_config(
        ROOT / "configs" / "thermal_dose_response_city_screening.yaml"
    )
    run_thermal_dose_response(config, extract=False)
    run_component_cooling_analysis(config)
    table = build_city_screening_table(config.output_directory)
    table_path = config.output_directory / "city_physical_mechanism_screening.csv"
    table.to_csv(table_path, index=False)
    figure = save_city_screening_figure(
        table,
        config.output_directory / "city_physical_mechanism_screening.png",
    )
    tif_paths = [
        *_export_tif_counterparts(config.output_directory),
        *_export_tif_counterparts(config.output_directory / "component_cooling"),
    ]
    print(f"Screening table: {table_path}")
    print(f"Screening figure: {figure}")
    print("TIF files:")
    for path in tif_paths:
        print(path)


if __name__ == "__main__":
    main()
