from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .cartography import save_wgs84_blocking_map
from .city_runner import run_full_city_tiled
from .config import SolarDirection
from .location import LocationConfig
from .real_multiscale import load_saved_city_bundle
from .types import GridSpec, OpticalParameters


RESOLUTIONS_M = (25.0, 50.0, 100.0)


def _weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    quantiles: tuple[float, ...],
) -> np.ndarray:
    value = np.asarray(values, dtype=float).ravel()
    weight = np.asarray(weights, dtype=float).ravel()
    valid = np.isfinite(value) & np.isfinite(weight) & (weight > 0.0)
    value = value[valid]
    weight = weight[valid]
    order = np.argsort(value)
    value = value[order]
    weight = weight[order]
    cumulative = np.cumsum(weight) - 0.5 * weight
    cumulative /= weight.sum()
    return np.interp(np.asarray(quantiles), cumulative, value)


def _dose_statistics(
    values: np.ndarray,
    city_fraction: np.ndarray,
) -> dict[str, float]:
    valid = np.isfinite(values) & (city_fraction > 0.0)
    value = np.asarray(values, dtype=float)[valid]
    weight = np.asarray(city_fraction, dtype=float)[valid]
    total = float(weight.sum())
    mean = float(np.sum(value * weight) / total)
    variance = float(
        np.sum(weight * (value - mean) ** 2) / total
    )
    p10, median, p90 = _weighted_quantile(
        value,
        weight,
        (0.10, 0.50, 0.90),
    )
    return {
        "mean_shade_dose": mean,
        "spatial_sd": float(np.sqrt(max(variance, 0.0))),
        "p10_shade_dose": float(p10),
        "median_shade_dose": float(median),
        "p90_shade_dose": float(p90),
    }


def _font(size: int, *, bold: bool = False):
    names = (
        ("arialbd.ttf", "seguisb.ttf")
        if bold
        else ("arial.ttf", "segoeui.ttf")
    )
    for name in names:
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _save_map_montages(
    output: Path,
    cities: list[LocationConfig],
) -> list[Path]:
    generated = []
    thumb_width = 820
    thumb_height = 625
    title_height = 88
    rows = []
    for city in cities:
        sources = [
            output / f"{city.slug}_{resolution:g}m_full_wgs84.png"
            for resolution in RESOLUTIONS_M
        ]
        images = [
            Image.open(path).convert("RGB").resize(
                (thumb_width, thumb_height),
                Image.Resampling.LANCZOS,
            )
            for path in sources
        ]
        canvas = Image.new(
            "RGB",
            (thumb_width * len(images), title_height + thumb_height),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (32, title_height / 2),
            (
                f"{city.name}: complete-city Bayer shade maps at "
                "25, 50 and 100 m"
            ),
            fill="#202020",
            font=_font(38, bold=True),
            anchor="lm",
        )
        for index, image in enumerate(images):
            canvas.paste(image, (index * thumb_width, title_height))
        destination = (
            output / f"{city.slug}_full_25_50_100m_comparison.png"
        )
        canvas.save(destination, format="PNG", dpi=(600, 600))
        generated.append(destination)
        rows.append(canvas)

    overview = Image.new(
        "RGB",
        (
            thumb_width * len(RESOLUTIONS_M),
            title_height + len(rows) * (thumb_height + 16),
        ),
        "white",
    )
    draw = ImageDraw.Draw(overview)
    draw.text(
        (32, title_height / 2),
        "Complete-city Bayer shade atlas: common 25/50/100 m comparison",
        fill="#202020",
        font=_font(42, bold=True),
        anchor="lm",
    )
    y = title_height
    for row in rows:
        overview.paste(
            row.crop((0, title_height, row.width, row.height)),
            (0, y),
        )
        y += thumb_height + 16
    destination = output / "four_complete_cities_25_50_100m_atlas.png"
    overview.save(destination, format="PNG", dpi=(600, 600))
    generated.append(destination)
    return generated


def save_full_city_dose_comparison(
    summary: pd.DataFrame,
    path: Path,
) -> Path:
    colors = {
        25.0: "#2E4780",
        50.0: "#5E9C76",
        100.0: "#CC6F47",
    }
    hatches = {25.0: "", 50.0: "//", 100.0: ".."}
    markers = {25.0: "o", 50.0: "s", 100.0: "D"}
    cities = summary["city"].drop_duplicates().tolist()
    resolutions = list(RESOLUTIONS_M)
    x = np.arange(len(cities), dtype=float)
    width = 0.23
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(17.0, 7.2),
        constrained_layout=True,
    )
    for index, resolution in enumerate(resolutions):
        frame = (
            summary[summary["resolution_m"] == resolution]
            .set_index("city")
            .reindex(cities)
        )
        offset = (index - 1) * width
        bars = axes[0].bar(
            x + offset,
            frame["mean_shade_dose"],
            width=width,
            color=colors[resolution],
            edgecolor="#343A46",
            linewidth=0.7,
            hatch=hatches[resolution],
            label=f"{resolution:g} m",
        )
        for bar, (_, row) in zip(bars, frame.iterrows(), strict=True):
            delta = row["relative_change_from_25m_pct"]
            if resolution == 25.0:
                label = f"{bar.get_height():.2f}"
                y = bar.get_height() + 0.018
                vertical_alignment = "bottom"
                text_color = "#343A46"
            else:
                label = f"{bar.get_height():.2f}\n{delta:+.1f}%"
                y = bar.get_height() - 0.022
                vertical_alignment = "top"
                text_color = "white"
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                y,
                label,
                ha="center",
                va=vertical_alignment,
                fontsize=10.5,
                fontweight="bold",
                color=text_color,
            )
        for city_index, city in enumerate(cities):
            row = frame.loc[city]
            position = city_index + offset
            axes[1].plot(
                [position, position],
                [row["p10_shade_dose"], row["p90_shade_dose"]],
                color=colors[resolution],
                linewidth=3.0,
            )
            axes[1].scatter(
                position,
                row["median_shade_dose"],
                color=colors[resolution],
                edgecolor="#343A46",
                linewidth=0.6,
                marker=markers[resolution],
                s=48,
                zorder=3,
            )
    for axis in axes:
        axis.set_xticks(x, cities, rotation=12, ha="right", fontsize=13)
        axis.set_ylim(0.0, 1.0)
        axis.grid(False)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#000000")
        axis.tick_params(axis="y", labelsize=13)
    axes[0].set_ylabel("Area-weighted mean shade dose", fontsize=15)
    axes[0].set_title(
        "A  Complete-city mean dose",
        loc="left",
        fontweight="bold",
        fontsize=17,
    )
    axes[0].legend(
        frameon=False,
        ncol=3,
        loc="upper right",
        fontsize=14,
    )
    axes[1].set_ylabel("Shade dose", fontsize=15)
    axes[1].set_title(
        "B  Within-city P10-P90 range and median",
        loc="left",
        fontweight="bold",
        fontsize=17,
    )
    figure.suptitle(
        "Resolution sensitivity of complete-city shade dose",
        x=0.06,
        ha="left",
        fontsize=23,
        fontweight="bold",
    )
    figure.savefig(path, dpi=600, facecolor="white")
    plt.close(figure)
    return path


def run_full_city_multiscale_maps(
    city_configs: list[LocationConfig],
    output_directory: Path,
    *,
    progress=None,
) -> tuple[pd.DataFrame, list[Path]]:
    output_directory.mkdir(parents=True, exist_ok=True)
    rows = []
    map_paths: list[Path] = []
    for config in city_configs:
        bundle = load_saved_city_bundle(config)
        source_25m = (
            config.output_directory
            / f"{config.slug}_full_100m_fields.npz"
        )
        if not source_25m.exists():
            raise FileNotFoundError(source_25m)
        with np.load(source_25m) as source:
            combined_25m = source["combined_blocked"].astype(
                np.float32
            )
            city_fraction = source["city_fraction"].astype(np.float32)
            bounds_projected = tuple(
                source["bounds_projected"].tolist()
            )
            azimuth_deg = source["azimuth_deg"].astype(float)
            elevation_deg = source["elevation_deg"].astype(float)
        directions = tuple(
            SolarDirection(
                azimuth_deg=float(azimuth),
                elevation_deg=float(elevation),
            )
            for azimuth, elevation in zip(
                azimuth_deg,
                elevation_deg,
                strict=True,
            )
        )
        model = config.raw["model"]
        physics = OpticalParameters(
            extinction_coefficient=float(
                model["extinction_coefficient"]
            ),
            clumping_index=float(model["clumping_index"]),
            crown_fraction=float(model["crown_fraction"]),
        )

        fields_by_resolution = {25.0: combined_25m}
        for resolution in (50.0, 100.0):
            grid = GridSpec(
                coarse_resolution_m=500.0,
                subcell_resolution_m=resolution,
                vertical_resolution_m=float(
                    model["vertical_resolution_m"]
                ),
                evaluation_resolution_m=100.0,
            )
            result = run_full_city_tiled(
                config,
                grid,
                physics,
                directions,
                core_coarse_cells=20,
                save=False,
                progress=progress,
                prepared_bundle=bundle,
            )
            combined = np.stack(
                [item.combined_blocked for item in result.ray_results]
            ).astype(np.float32)
            if combined.shape[1:] != city_fraction.shape:
                raise ValueError(
                    f"{config.name} {resolution:g} m output shape "
                    "does not match the common 100 m city mask."
                )
            fields_by_resolution[resolution] = combined

        for resolution, combined in fields_by_resolution.items():
            mean_field = combined.mean(axis=0).astype(np.float32)
            statistics = _dose_statistics(mean_field, city_fraction)
            rows.append(
                {
                    "city": config.name,
                    "slug": config.slug,
                    "city_id": config.city_id,
                    "spatial_scope": "complete_city_boundary",
                    "resolution_m": resolution,
                    "evaluation_resolution_m": 100.0,
                    "city_area_km2": float(
                        city_fraction.sum() * 0.01
                    ),
                    **statistics,
                }
            )
            np.savez_compressed(
                output_directory
                / f"{config.slug}_{resolution:g}m_full_fields.npz",
                combined_blocked=combined,
                mean_combined_blocked=mean_field,
                city_fraction=city_fraction,
                azimuth_deg=azimuth_deg,
                elevation_deg=elevation_deg,
                bounds_projected=np.asarray(bounds_projected),
            )
            map_path = (
                output_directory
                / f"{config.slug}_{resolution:g}m_full_wgs84.png"
            )
            save_wgs84_blocking_map(
                mean_field,
                city_fraction,
                bounds_projected,
                config.name,
                config.projected_crs,
                map_path,
                period_label=f"{resolution:g} m Bayer",
                subtitle=(
                    "Complete city boundary; common 100 m evaluation "
                    "grid; mean of nine standardized solar directions"
                ),
                interpolation="nearest",
                draw_boundary=True,
            )
            map_paths.append(map_path)

    summary = (
        pd.DataFrame(rows)
        .sort_values(["city", "resolution_m"])
        .reset_index(drop=True)
    )
    summary["change_from_25m"] = summary.groupby("city")[
        "mean_shade_dose"
    ].transform(lambda values: values - values.iloc[0])
    summary["relative_change_from_25m_pct"] = summary.groupby(
        "city"
    )["mean_shade_dose"].transform(
        lambda values: 100.0 * (values / values.iloc[0] - 1.0)
    )
    summary.to_csv(
        output_directory / "complete_city_shade_dose_summary.csv",
        index=False,
    )
    dose_path = save_full_city_dose_comparison(
        summary,
        output_directory / "complete_city_shade_dose_comparison.png",
    )
    map_paths.append(dose_path)
    map_paths.extend(_save_map_montages(output_directory, city_configs))
    return summary, map_paths
