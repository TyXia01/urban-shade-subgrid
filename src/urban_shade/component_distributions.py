from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .cartography import (
    PALETTE_BUILDING,
    PALETTE_OVERLAP,
    PALETTE_VEGETATION,
    save_wgs84_blocking_map,
)
from .figure_style import (
    BUILDING_COLOR,
    MUTED_TEXT_COLOR,
    OVERLAP_COLOR,
    TEXT_COLOR,
    VEGETATION_COLOR,
    apply_nature_style,
    save_figure_bundle,
)
from .location import LocationConfig


COMPONENT_LABELS = {
    "building_blocked": "Building blocking",
    "vegetation_blocked": "Vegetation blocking",
    "building_vegetation_overlap_ratio": "Building-vegetation overlap ratio",
}


def _weighted_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    probabilities: tuple[float, ...],
) -> np.ndarray:
    value = np.asarray(values, dtype=float).ravel()
    weight = np.asarray(weights, dtype=float).ravel()
    valid = np.isfinite(value) & np.isfinite(weight) & (weight > 0.0)
    value = value[valid]
    weight = weight[valid]
    if not value.size:
        raise ValueError("No positively weighted component values.")
    order = np.argsort(value)
    value = value[order]
    weight = weight[order]
    cumulative = np.cumsum(weight) - 0.5 * weight
    cumulative /= weight.sum()
    return np.interp(np.asarray(probabilities), cumulative, value)


def _weighted_distribution(
    values: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    value = np.asarray(values, dtype=float)
    weight = np.asarray(weights, dtype=float)
    valid = np.isfinite(value) & np.isfinite(weight) & (weight > 0.0)
    value = value[valid]
    weight = weight[valid]
    total = float(weight.sum())
    mean = float(np.sum(value * weight) / total)
    variance = float(np.sum(weight * (value - mean) ** 2) / total)
    p10, p25, p50, p75, p90 = _weighted_quantiles(
        value,
        weight,
        (0.10, 0.25, 0.50, 0.75, 0.90),
    )
    return {
        "mean": mean,
        "spatial_sd": float(np.sqrt(max(variance, 0.0))),
        "minimum": float(value.min()),
        "p10": float(p10),
        "p25": float(p25),
        "median": float(p50),
        "p75": float(p75),
        "p90": float(p90),
        "maximum": float(value.max()),
        "near_zero_area_fraction": float(
            np.sum(weight[value <= 1e-6]) / total
        ),
    }


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    return float(
        np.sum(values[valid] * weights[valid]) / np.sum(weights[valid])
    )


def _weighted_boundary_kde(
    values: np.ndarray,
    weights: np.ndarray,
    grid: np.ndarray,
    *,
    bandwidth: float = 0.28,
) -> np.ndarray:
    """Weighted Gaussian KDE reflected at the physical 0 and 1 bounds."""
    from scipy.stats import gaussian_kde

    value = np.asarray(values, dtype=float).ravel()
    weight = np.asarray(weights, dtype=float).ravel()
    evaluation = np.asarray(grid, dtype=float)
    valid = (
        np.isfinite(value)
        & np.isfinite(weight)
        & (weight > 0.0)
    )
    value = np.clip(value[valid], 0.0, 1.0)
    weight = weight[valid]
    if value.size < 2:
        raise ValueError("At least two weighted values are required for KDE.")
    if np.ptp(value) < 1e-8:
        sigma = 0.025
        density = np.exp(
            -0.5 * ((evaluation - float(value[0])) / sigma) ** 2
        )
    else:
        estimator = gaussian_kde(
            value,
            weights=weight,
            bw_method=bandwidth,
        )
        density = (
            estimator(evaluation)
            + estimator(-evaluation)
            + estimator(2.0 - evaluation)
        )
    density = np.maximum(density, 0.0)
    integral = float(np.trapezoid(density, evaluation))
    if integral <= 0.0:
        raise ValueError("KDE has a non-positive integral.")
    return density / integral


def _draw_density_axis(
    axis,
    fields: dict[str, np.ndarray],
    city_fraction: np.ndarray,
    *,
    city_name: str,
    panel_label: str | None = None,
) -> list[dict[str, float | str]]:
    grid = np.linspace(0.0, 1.0, 401)
    specifications = (
        ("building_blocked", "Building", BUILDING_COLOR, "-"),
        ("vegetation_blocked", "Vegetation", VEGETATION_COLOR, "--"),
        (
            "building_vegetation_overlap_ratio",
            "Overlap ratio",
            OVERLAP_COLOR,
            "-.",
        ),
    )
    source_rows: list[dict[str, float | str]] = []
    medians = []
    for metric, label, color, line_style in specifications:
        density = _weighted_boundary_kde(
            fields[metric],
            city_fraction,
            grid,
        )
        median = float(
            _weighted_quantiles(
                fields[metric],
                city_fraction,
                (0.5,),
            )[0]
        )
        medians.append((label, median, color))
        axis.fill_between(
            grid,
            density,
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        axis.plot(
            grid,
            density,
            color=color,
            linestyle=line_style,
            linewidth=1.65,
            label=label,
        )
        axis.axvline(
            median,
            color=color,
            linestyle=":",
            linewidth=1.05,
            alpha=0.9,
        )
        source_rows.extend(
            {
                "city": city_name,
                "metric": metric,
                "x": float(x),
                "density": float(y),
                "weighted_median": median,
            }
            for x, y in zip(grid, density, strict=True)
        )

    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(bottom=0.0)
    axis.set_title(city_name, loc="left", fontweight="bold", pad=5)
    axis.set_xlabel("Blocking fraction or overlap ratio")
    axis.tick_params(direction="out")
    axis.grid(False)
    if panel_label is not None:
        axis.text(
            -0.14,
            1.04,
            panel_label,
            transform=axis.transAxes,
            fontsize=9,
            fontweight="bold",
            color=TEXT_COLOR,
            va="bottom",
        )
    for index, (label, median, color) in enumerate(medians):
        axis.text(
            0.98,
            0.94 - index * 0.085,
            f"{label}: {median:.2f}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=6.5,
            color=color,
        )
    return source_rows


def save_component_density_figures(
    payloads: list[
        tuple[
            LocationConfig,
            np.ndarray,
            tuple[float, float, float, float],
            dict[str, np.ndarray],
        ]
    ],
    output_directory: Path,
) -> tuple[list[Path], Path, Path]:
    """Save per-city density plots and a four-city publication grid."""
    import matplotlib.pyplot as plt

    apply_nature_style(font_size=7.5)
    density_rows: list[dict[str, float | str]] = []
    individual_pngs: list[Path] = []

    for config, city_fraction, _, fields in payloads:
        figure, axis = plt.subplots(figsize=(3.5, 2.75))
        density_rows.extend(
            _draw_density_axis(
                axis,
                fields,
                city_fraction,
                city_name=config.name,
            )
        )
        axis.set_ylabel("Probability density")
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.20),
            ncol=3,
            handlelength=2.5,
            columnspacing=1.1,
        )
        figure.subplots_adjust(
            left=0.16,
            right=0.98,
            bottom=0.18,
            top=0.78,
        )
        files = save_figure_bundle(
            figure,
            output_directory / f"{config.slug}_component_density",
            dpi=600,
        )
        individual_pngs.append(
            next(path for path in files if path.suffix == ".png")
        )
        plt.close(figure)

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(7.2, 5.35),
        sharex=True,
    )
    for axis, payload, label in zip(
        axes.ravel(),
        payloads,
        ("a", "b", "c", "d"),
        strict=True,
    ):
        config, city_fraction, _, fields = payload
        _draw_density_axis(
            axis,
            fields,
            city_fraction,
            city_name=config.name,
            panel_label=label,
        )
    axes[0, 0].set_ylabel("Probability density")
    axes[1, 0].set_ylabel("Probability density")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        handlelength=3.0,
        columnspacing=1.8,
    )
    figure.text(
        0.01,
        0.008,
        (
            "Area-weighted 100 m cells; dotted vertical lines show "
            "weighted medians."
        ),
        fontsize=6.5,
        color=MUTED_TEXT_COLOR,
    )
    figure.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.10,
        top=0.91,
        hspace=0.36,
        wspace=0.22,
    )
    combined_files = save_figure_bundle(
        figure,
        output_directory / "four_city_component_density",
        dpi=600,
    )
    plt.close(figure)

    source_path = output_directory / "component_density_source_data.csv"
    pd.DataFrame(density_rows).to_csv(source_path, index=False)
    combined_png = next(
        path for path in combined_files if path.suffix == ".png"
    )
    return individual_pngs, combined_png, source_path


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


def _save_city_map_montage(
    city: LocationConfig,
    map_paths: list[Path],
    output: Path,
) -> Path:
    width, height = 640, 488
    title_height = 72
    images = [
        Image.open(path).convert("RGB").resize(
            (width, height),
            Image.Resampling.LANCZOS,
        )
        for path in map_paths
    ]
    canvas = Image.new(
        "RGB",
        (width * len(images), title_height + height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (30, title_height / 2),
        (
            f"{city.name}: building, vegetation and joint-blocking "
            "overlap distributions"
        ),
        fill=TEXT_COLOR,
        font=_font(28, bold=True),
        anchor="lm",
    )
    for index, image in enumerate(images):
        canvas.paste(image, (index * width, title_height))
    canvas.save(output, format="PNG", dpi=(600, 600))
    return output


def save_component_distribution_figure(
    summary: pd.DataFrame,
    path: Path,
) -> Path:
    """Show weighted P10-P90 and IQR for each component and city."""
    metrics = (
        "building_blocked",
        "vegetation_blocked",
        "building_vegetation_overlap_ratio",
    )
    colors = {
        "building_blocked": BUILDING_COLOR,
        "vegetation_blocked": VEGETATION_COLOR,
        "building_vegetation_overlap_ratio": OVERLAP_COLOR,
    }
    cities = summary["city"].drop_duplicates().tolist()
    width, height = 4800, 1950
    left, right = 400, 120
    top, bottom = 500, 270
    gap = 130
    panel_width = (width - left - right - 2 * gap) // 3
    plot_padding = 80
    image = Image.new("RGB", (width, height), "#FCFCFD")
    draw = ImageDraw.Draw(image)
    title_font = _font(64, bold=True)
    subtitle_font = _font(36)
    panel_title_font = _font(42, bold=True)
    axis_font = _font(31)
    city_font = _font(36)
    draw.text(
        (left, 90),
        "Spatial distributions of building and vegetation shade",
        fill=TEXT_COLOR,
        font=title_font,
    )
    draw.text(
        (left, 195),
        (
            "Complete city boundaries; nine-direction means at 100 m. "
            "Thin line: P10-P90; thick line: IQR."
        ),
        fill=MUTED_TEXT_COLOR,
        font=subtitle_font,
    )

    row_height = (height - top - bottom) / len(cities)
    for panel_index, metric in enumerate(metrics):
        frame = (
            summary[summary["metric"] == metric]
            .set_index("city")
            .reindex(cities)
        )
        panel_left = left + panel_index * (panel_width + gap)
        x0 = panel_left + plot_padding
        x1 = panel_left + panel_width - plot_padding
        draw.text(
            (panel_left, 340),
            COMPONENT_LABELS[metric],
            fill=TEXT_COLOR,
            font=panel_title_font,
        )

        for tick in np.linspace(0.0, 1.0, 6):
            x = round(x0 + tick * (x1 - x0))
            draw.line(
                [(x, top - 20), (x, height - bottom + 20)],
                fill="#E3E6ED",
                width=3,
            )
            label = f"{tick:.1f}"
            box = draw.textbbox((0, 0), label, font=axis_font)
            draw.text(
                (x - (box[2] - box[0]) / 2, height - bottom + 50),
                label,
                fill=MUTED_TEXT_COLOR,
                font=axis_font,
            )

        for row_index, city in enumerate(cities):
            y = round(top + (row_index + 0.5) * row_height)
            row = frame.loc[city]

            def x_coordinate(value: float) -> int:
                return round(x0 + float(value) * (x1 - x0))

            draw.line(
                [
                    (x_coordinate(row["p10"]), y),
                    (x_coordinate(row["p90"]), y),
                ],
                fill="#C5CAD3",
                width=10,
            )
            draw.line(
                [
                    (x_coordinate(row["p25"]), y),
                    (x_coordinate(row["p75"]), y),
                ],
                fill=colors[metric],
                width=30,
            )
            median_x = x_coordinate(row["median"])
            mean_x = x_coordinate(row["mean"])
            draw.ellipse(
                (median_x - 24, y - 24, median_x + 24, y + 24),
                fill=colors[metric],
                outline=TEXT_COLOR,
                width=5,
            )
            draw.polygon(
                [
                    (mean_x, y - 27),
                    (mean_x + 27, y),
                    (mean_x, y + 27),
                    (mean_x - 27, y),
                ],
                fill="white",
                outline=TEXT_COLOR,
                width=5,
            )
            if panel_index == 0:
                city_box = draw.textbbox((0, 0), city, font=city_font)
                draw.text(
                    (
                        panel_left - 35 - (city_box[2] - city_box[0]),
                        y - (city_box[3] - city_box[1]) / 2,
                    ),
                    city,
                    fill=TEXT_COLOR,
                    font=city_font,
                )

        axis_label = "Fraction"
        box = draw.textbbox((0, 0), axis_label, font=axis_font)
        draw.text(
            (
                (x0 + x1 - (box[2] - box[0])) / 2,
                height - 100,
            ),
            axis_label,
            fill=MUTED_TEXT_COLOR,
            font=axis_font,
        )

    legend_y = 245
    legend_x = width - 940
    draw.ellipse(
        (legend_x, legend_y - 18, legend_x + 36, legend_y + 18),
        fill=BUILDING_COLOR,
        outline=TEXT_COLOR,
        width=4,
    )
    draw.text(
        (legend_x + 55, legend_y - 22),
        "Median",
        fill=TEXT_COLOR,
        font=axis_font,
    )
    diamond_x = legend_x + 300
    draw.polygon(
        [
            (diamond_x, legend_y - 21),
            (diamond_x + 21, legend_y),
            (diamond_x, legend_y + 21),
            (diamond_x - 21, legend_y),
        ],
        fill="white",
        outline=TEXT_COLOR,
        width=4,
    )
    draw.text(
        (diamond_x + 40, legend_y - 22),
        "Mean",
        fill=TEXT_COLOR,
        font=axis_font,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", dpi=(600, 600))
    return path


def run_component_distribution_analysis(
    city_configs: list[LocationConfig] | tuple[LocationConfig, ...],
    *,
    output_directory: Path,
) -> dict[str, pd.DataFrame | list[Path]]:
    """Analyze building, vegetation and their exact joint ray blocking."""
    output_directory.mkdir(parents=True, exist_ok=True)
    distribution_rows: list[dict[str, float | int | str]] = []
    city_rows: list[dict[str, float | int | str]] = []
    direction_rows: list[dict[str, float | int | str]] = []
    map_paths: list[Path] = []
    montage_paths: list[Path] = []
    map_payloads: list[
        tuple[
            LocationConfig,
            np.ndarray,
            tuple[float, float, float, float],
            dict[str, np.ndarray],
        ]
    ] = []

    for config in city_configs:
        source_path = (
            config.output_directory
            / f"{config.slug}_full_100m_fields.npz"
        )
        with np.load(source_path) as source:
            required = {
                "building_blocked",
                "vegetation_blocked",
                "building_vegetation_joint",
                "combined_blocked",
                "city_fraction",
                "bounds_projected",
                "azimuth_deg",
                "elevation_deg",
            }
            missing = sorted(required.difference(source.files))
            if missing:
                raise ValueError(
                    f"{source_path} lacks exact interaction fields: {missing}. "
                    "Rerun the complete-city calculation."
                )
            building = source["building_blocked"].astype(np.float32)
            vegetation = source["vegetation_blocked"].astype(np.float32)
            joint = source[
                "building_vegetation_joint"
            ].astype(np.float32)
            combined = source["combined_blocked"].astype(np.float32)
            city_fraction = source["city_fraction"].astype(np.float32)
            bounds_projected = tuple(
                source["bounds_projected"].astype(float).tolist()
            )
            azimuth = source["azimuth_deg"].astype(float)
            elevation = source["elevation_deg"].astype(float)

        if not (
            building.shape
            == vegetation.shape
            == joint.shape
            == combined.shape
        ):
            raise ValueError(f"Component fields do not align for {config.name}.")
        if np.any(joint < -1e-6) or np.any(
            joint > np.minimum(building, vegetation) + 1e-5
        ):
            raise ValueError(
                f"Building-vegetation joint blocking is invalid for "
                f"{config.name}."
            )

        union = building + vegetation - joint
        mean_building = building.mean(axis=0)
        mean_vegetation = vegetation.mean(axis=0)
        mean_joint = joint.mean(axis=0)
        mean_union = union.mean(axis=0)
        overlap_ratio = np.divide(
            mean_joint,
            mean_union,
            out=np.zeros_like(mean_joint),
            where=mean_union > 1e-8,
        )
        fields = {
            "building_blocked": mean_building,
            "vegetation_blocked": mean_vegetation,
            "building_vegetation_joint": mean_joint,
            "building_vegetation_overlap_ratio": overlap_ratio,
        }
        for metric, values in fields.items():
            distribution_rows.append(
                {
                    "city": config.name,
                    "slug": config.slug,
                    "city_id": config.city_id,
                    "metric": metric,
                    **_weighted_distribution(values, city_fraction),
                }
            )

        city_joint = _weighted_mean(mean_joint, city_fraction)
        city_union = _weighted_mean(mean_union, city_fraction)
        city_rows.append(
            {
                "city": config.name,
                "slug": config.slug,
                "city_id": config.city_id,
                "building_blocked_mean": _weighted_mean(
                    mean_building,
                    city_fraction,
                ),
                "vegetation_blocked_mean": _weighted_mean(
                    mean_vegetation,
                    city_fraction,
                ),
                "building_vegetation_joint_mean": city_joint,
                "building_vegetation_union_mean": city_union,
                "overlap_share_of_building_vegetation_union": (
                    city_joint / city_union if city_union > 0.0 else 0.0
                ),
                "combined_blocked_mean": _weighted_mean(
                    combined.mean(axis=0),
                    city_fraction,
                ),
            }
        )

        for index in range(building.shape[0]):
            direction_union = union[index]
            direction_joint = _weighted_mean(
                joint[index],
                city_fraction,
            )
            direction_union_mean = _weighted_mean(
                direction_union,
                city_fraction,
            )
            direction_rows.append(
                {
                    "city": config.name,
                    "slug": config.slug,
                    "city_id": config.city_id,
                    "azimuth_deg": azimuth[index],
                    "elevation_deg": elevation[index],
                    "building_blocked_mean": _weighted_mean(
                        building[index],
                        city_fraction,
                    ),
                    "vegetation_blocked_mean": _weighted_mean(
                        vegetation[index],
                        city_fraction,
                    ),
                    "building_vegetation_joint_mean": direction_joint,
                    "building_vegetation_union_mean": (
                        direction_union_mean
                    ),
                    "overlap_share_of_building_vegetation_union": (
                        direction_joint / direction_union_mean
                        if direction_union_mean > 0.0
                        else 0.0
                    ),
                }
            )

        np.savez_compressed(
            output_directory / f"{config.slug}_component_fields.npz",
            building_blocked=mean_building,
            vegetation_blocked=mean_vegetation,
            building_vegetation_joint=mean_joint,
            building_vegetation_union=mean_union,
            building_vegetation_overlap_ratio=overlap_ratio,
            city_fraction=city_fraction,
            bounds_projected=np.asarray(bounds_projected),
        )
        map_payloads.append(
            (
                config,
                city_fraction,
                bounds_projected,
                fields,
            )
        )

    distributions = pd.DataFrame(distribution_rows)
    cities = pd.DataFrame(city_rows)
    directions = pd.DataFrame(direction_rows)
    distributions.to_csv(
        output_directory / "component_distribution_summary.csv",
        index=False,
    )
    cities.to_csv(
        output_directory / "city_component_summary.csv",
        index=False,
    )
    directions.to_csv(
        output_directory / "component_direction_summary.csv",
        index=False,
    )

    # Render the non-geographic figure before GDAL/PROJ-backed map work.
    # This avoids a Windows DLL teardown conflict in the CuPy environment.
    distribution_figure = save_component_distribution_figure(
        distributions,
        output_directory / "component_distribution_intervals.png",
    )
    for config, city_fraction, bounds_projected, fields in map_payloads:
        component_maps = []
        map_specs = (
            (
                "building_blocked",
                fields["building_blocked"],
                "building shade blocking",
                ("Building", "blocked fraction"),
                PALETTE_BUILDING,
            ),
            (
                "vegetation_blocked",
                fields["vegetation_blocked"],
                "vegetation shade blocking",
                ("Vegetation", "blocked fraction"),
                PALETTE_VEGETATION,
            ),
            (
                "building_vegetation_overlap_ratio",
                fields["building_vegetation_overlap_ratio"],
                "building-vegetation overlap ratio",
                ("Joint / union", "blocking ratio"),
                PALETTE_OVERLAP,
            ),
        )
        for (
            metric,
            values,
            quantity_label,
            legend_lines,
            palette,
        ) in map_specs:
            destination = (
                output_directory / f"{config.slug}_{metric}_wgs84.png"
            )
            save_wgs84_blocking_map(
                values,
                city_fraction,
                bounds_projected,
                config.name,
                config.projected_crs,
                destination,
                period_label="Nine-direction mean",
                subtitle=(
                    "Complete city boundary; 100 m evaluation grid; "
                    "mean of nine standardized solar directions"
                ),
                quantity_label=quantity_label,
                legend_lines=legend_lines,
                palette=palette,
            )
            component_maps.append(destination)
            map_paths.append(destination)
        montage_paths.append(
            _save_city_map_montage(
                config,
                component_maps,
                output_directory
                / f"{config.slug}_component_map_comparison.png",
            )
        )

    return {
        "distributions": distributions,
        "cities": cities,
        "directions": directions,
        "map_paths": map_paths,
        "montage_paths": montage_paths,
        "distribution_figure": [distribution_figure],
    }
