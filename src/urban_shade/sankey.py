from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


PERIODS = {
    90.0: ("Morning", "#F2B134"),
    180.0: ("Midday", "#E06B3C"),
    270.0: ("Evening", "#556B9A"),
}
COMPONENTS = {
    "Building": ("building_shapley", "#4C78A8"),
    "Vegetation": ("vegetation_shapley", "#59A14F"),
    "Terrain": ("terrain_shapley", "#E15759"),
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


def aggregate_period_contributions(metrics: pd.DataFrame) -> pd.DataFrame:
    """Average three elevation angles within morning, midday, and evening."""
    required = {
        "city",
        "azimuth_deg",
        "building_shapley",
        "vegetation_shapley",
        "terrain_shapley",
        "combined_blocked_mean",
    }
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(f"Missing Sankey metrics: {sorted(missing)}")
    selected = metrics[metrics["azimuth_deg"].isin(PERIODS)].copy()
    selected["period"] = selected["azimuth_deg"].map(
        {azimuth: label for azimuth, (label, _) in PERIODS.items()}
    )
    grouped = (
        selected.groupby(["city", "period"], sort=False)[
            [
                "building_shapley",
                "vegetation_shapley",
                "terrain_shapley",
                "combined_blocked_mean",
            ]
        ]
        .mean()
        .reset_index()
    )
    order = {label: index for index, (label, _) in enumerate(PERIODS.values())}
    grouped["_order"] = grouped["period"].map(order)
    return grouped.sort_values(["city", "_order"]).drop(columns="_order")


def _cubic_points(p0, p1, p2, p3, count=60):
    points = []
    for t in np.linspace(0.0, 1.0, count):
        omt = 1.0 - t
        points.append(
            (
                omt ** 3 * p0[0]
                + 3 * omt ** 2 * t * p1[0]
                + 3 * omt * t ** 2 * p2[0]
                + t ** 3 * p3[0],
                omt ** 3 * p0[1]
                + 3 * omt ** 2 * t * p1[1]
                + 3 * omt * t ** 2 * p2[1]
                + t ** 3 * p3[1],
            )
        )
    return points


def _ribbon_polygon(x0, top0, bottom0, x1, top1, bottom1):
    span = x1 - x0
    upper = _cubic_points(
        (x0, top0),
        (x0 + span * 0.42, top0),
        (x1 - span * 0.42, top1),
        (x1, top1),
    )
    lower = _cubic_points(
        (x1, bottom1),
        (x1 - span * 0.42, bottom1),
        (x0 + span * 0.42, bottom0),
        (x0, bottom0),
    )
    return upper + lower


def save_city_period_sankey(
    period_metrics: pd.DataFrame,
    city: str,
    path: str | Path,
) -> Path:
    """Draw one static PNG Sankey for three periods and three shade sources."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = period_metrics[period_metrics["city"] == city].copy()
    period_order = [label for label, _ in PERIODS.values()]
    data = data.set_index("period").loc[period_order].reset_index()
    values = np.array(
        [
            [float(row[field]) for field, _ in COMPONENTS.values()]
            for _, row in data.iterrows()
        ]
    )
    totals = values.sum(axis=1)
    component_totals = values.sum(axis=0)

    width, height = 1500, 980
    canvas = Image.new("RGB", (width, height), "#FAFAF8")
    draw = ImageDraw.Draw(canvas, "RGBA")
    title_font = _font(36, bold=True)
    subtitle_font = _font(20)
    node_font = _font(23, bold=True)
    value_font = _font(18)
    note_font = _font(16)
    draw.text(
        (70, 42),
        f"{city}: shade-source change from morning to evening",
        fill="#202020",
        font=title_font,
    )
    draw.text(
        (70, 96),
        "Link width = mean Shapley contribution across elevations 20°, 35°, and 50°",
        fill="#555555",
        font=subtitle_font,
    )

    left_x0, left_x1 = 125, 185
    right_x0, right_x1 = 1210, 1270
    plot_top, plot_bottom = 190, 825
    gap = 58
    scale = (plot_bottom - plot_top - 2 * gap) / max(totals.sum(), 1e-9)
    left_nodes = []
    y = plot_top
    for index, row in data.iterrows():
        node_height = max(18.0, totals[index] * scale)
        left_nodes.append((y, y + node_height))
        period_color = dict(PERIODS.values())[row["period"]]
        draw.rounded_rectangle(
            (left_x0, y, left_x1, y + node_height),
            radius=4,
            fill=period_color,
        )
        draw.text(
            (left_x0 - 18, y + node_height / 2 - 14),
            row["period"],
            fill="#222222",
            font=node_font,
            anchor="rm",
        )
        draw.text(
            (left_x0 - 18, y + node_height / 2 + 15),
            f"total {totals[index]:.3f}",
            fill="#555555",
            font=value_font,
            anchor="rm",
        )
        y += node_height + gap

    right_scale = (
        plot_bottom - plot_top - 2 * gap
    ) / max(component_totals.sum(), 1e-9)
    right_nodes = []
    y = plot_top
    for component_index, (component, (_, color)) in enumerate(
        COMPONENTS.items()
    ):
        node_height = max(18.0, component_totals[component_index] * right_scale)
        right_nodes.append((y, y + node_height))
        draw.rounded_rectangle(
            (right_x0, y, right_x1, y + node_height),
            radius=4,
            fill=color,
        )
        draw.text(
            (right_x1 + 18, y + node_height / 2 - 14),
            component,
            fill="#222222",
            font=node_font,
            anchor="lm",
        )
        draw.text(
            (right_x1 + 18, y + node_height / 2 + 15),
            f"sum {component_totals[component_index]:.3f}",
            fill="#555555",
            font=value_font,
            anchor="lm",
        )
        y += node_height + gap

    left_offsets = [node[0] for node in left_nodes]
    right_offsets = [node[0] for node in right_nodes]
    for period_index in range(3):
        for component_index, (_, (_, color)) in enumerate(COMPONENTS.items()):
            value = values[period_index, component_index]
            left_height = value * scale
            right_height = value * right_scale
            top0 = left_offsets[period_index]
            bottom0 = top0 + left_height
            top1 = right_offsets[component_index]
            bottom1 = top1 + right_height
            polygon = _ribbon_polygon(
                left_x1,
                top0,
                bottom0,
                right_x0,
                top1,
                bottom1,
            )
            rgb = tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))
            draw.polygon(polygon, fill=(*rgb, 150))
            left_offsets[period_index] = bottom0
            right_offsets[component_index] = bottom1

    draw.line(
        (70, 875, width - 70, 875),
        fill="#CCCCCC",
        width=1,
    )
    draw.text(
        (70, 900),
        "Morning = azimuth 90°; Midday = 180°; Evening = 270°. "
        "These are standardized solar sectors, not local clock hours.",
        fill="#555555",
        font=note_font,
    )
    draw.text(
        (70, 928),
        "Building + vegetation + terrain Shapley contributions close to combined blocking.",
        fill="#555555",
        font=note_font,
    )
    canvas.save(destination, format="PNG", dpi=(600, 600))
    return destination
