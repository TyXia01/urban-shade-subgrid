from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion


PALETTE = np.array(
    [
        [0, 0, 4],
        [66, 10, 104],
        [147, 38, 103],
        [221, 81, 58],
        [252, 165, 10],
        [252, 255, 164],
    ],
    dtype=np.float32,
)

PALETTE_BUILDING = np.array(
    [
        [247, 249, 252],
        [222, 235, 247],
        [158, 202, 225],
        [107, 174, 214],
        [49, 130, 189],
        [8, 81, 156],
    ],
    dtype=np.float32,
)

PALETTE_VEGETATION = np.array(
    [
        [247, 252, 249],
        [220, 240, 230],
        [166, 215, 194],
        [101, 184, 160],
        [42, 143, 123],
        [0, 91, 75],
    ],
    dtype=np.float32,
)

PALETTE_OVERLAP = np.array(
    [
        [253, 248, 245],
        [247, 225, 213],
        [236, 174, 142],
        [216, 116, 75],
        [179, 70, 39],
        [112, 39, 25],
    ],
    dtype=np.float32,
)

PERIOD_AZIMUTHS = {
    "morning": 90.0,
    "midday": 180.0,
    "evening": 270.0,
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


def _colorize(
    values: np.ndarray,
    valid: np.ndarray,
    palette: np.ndarray = PALETTE,
) -> np.ndarray:
    scaled = np.clip(values, 0.0, 1.0) * (len(palette) - 1)
    lower = np.floor(scaled).astype(int)
    upper = np.clip(lower + 1, 0, len(palette) - 1)
    weight = (scaled - lower)[..., None]
    rgb = palette[lower] * (1.0 - weight) + palette[upper] * weight
    rgb[~valid] = [245, 245, 242]
    return np.flipud(rgb.astype(np.uint8))


def _nice_scale_length(extent_width_m: float) -> float:
    target = extent_width_m * 0.22
    magnitude = 10 ** math.floor(math.log10(max(target, 1.0)))
    candidates = [1.0, 2.0, 5.0, 10.0]
    return max(value * magnitude for value in candidates
               if value * magnitude <= target)


def aggregate_period_blocking(
    combined_blocked: np.ndarray,
    azimuth_deg: np.ndarray,
) -> dict[str, np.ndarray]:
    """Average all available elevations within three standard azimuth sectors."""
    fields = np.asarray(combined_blocked, dtype=np.float32)
    azimuths = np.asarray(azimuth_deg, dtype=float)
    if fields.ndim != 3 or fields.shape[0] != azimuths.size:
        raise ValueError(
            "combined_blocked must have shape (direction, y, x) matching "
            "azimuth_deg."
        )
    output = {}
    for period, target in PERIOD_AZIMUTHS.items():
        selected = np.isclose(azimuths, target)
        if not np.any(selected):
            raise ValueError(f"No solar directions found for azimuth {target}.")
        output[period] = fields[selected].mean(axis=0)
    return output


def reproject_blocking_to_wgs84(
    values: np.ndarray,
    city_fraction: np.ndarray,
    bounds_projected: tuple[float, float, float, float],
    projected_crs: str,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Reproject south-up 100 m model arrays to a south-up EPSG:4326 grid."""
    try:
        from rasterio.transform import from_bounds
        from rasterio.warp import (
            Resampling,
            calculate_default_transform,
            reproject,
        )
    except ImportError as exc:
        raise ImportError(
            "WGS84 map export requires rasterio."
        ) from exc
    source_values = np.asarray(values, dtype=np.float32)
    source_fraction = np.asarray(city_fraction, dtype=np.float32)
    if source_values.shape != source_fraction.shape:
        raise ValueError("values and city_fraction must share a shape.")
    height, width = source_values.shape
    left, bottom, right, top = map(float, bounds_projected)
    source_transform = from_bounds(
        left,
        bottom,
        right,
        top,
        width,
        height,
    )
    destination_transform, destination_width, destination_height = (
        calculate_default_transform(
            projected_crs,
            "EPSG:4326",
            width,
            height,
            left,
            bottom,
            right,
            top,
        )
    )
    destination_values = np.full(
        (destination_height, destination_width),
        np.nan,
        dtype=np.float32,
    )
    destination_fraction = np.zeros(
        (destination_height, destination_width),
        dtype=np.float32,
    )
    source_north_up = np.flipud(source_values).copy()
    source_north_up[source_fraction[::-1] <= 0.0] = np.nan
    reproject(
        source=source_north_up,
        destination=destination_values,
        src_transform=source_transform,
        src_crs=projected_crs,
        src_nodata=np.nan,
        dst_transform=destination_transform,
        dst_crs="EPSG:4326",
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    reproject(
        source=np.flipud(source_fraction),
        destination=destination_fraction,
        src_transform=source_transform,
        src_crs=projected_crs,
        src_nodata=0.0,
        dst_transform=destination_transform,
        dst_crs="EPSG:4326",
        dst_nodata=0.0,
        resampling=Resampling.bilinear,
    )
    destination_fraction[~np.isfinite(destination_values)] = 0.0
    destination_fraction = np.clip(destination_fraction, 0.0, 1.0)
    destination_values = np.nan_to_num(
        destination_values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    destination_left = float(destination_transform.c)
    destination_top = float(destination_transform.f)
    destination_right = float(
        destination_transform.c
        + destination_width * destination_transform.a
    )
    destination_bottom = float(
        destination_transform.f
        + destination_height * destination_transform.e
    )
    return (
        np.flipud(destination_values),
        np.flipud(destination_fraction),
        (
            destination_left,
            destination_bottom,
            destination_right,
            destination_top,
        ),
    )


def _draw_vertical_label(
    canvas: Image.Image,
    text: str,
    center: tuple[float, float],
    font,
    fill: str,
) -> None:
    """Draw a bottom-to-top axis label without clipping the canvas edge."""
    scratch = Image.new("RGBA", (260, 54), (255, 255, 255, 0))
    scratch_draw = ImageDraw.Draw(scratch)
    scratch_draw.text(
        (scratch.width / 2, scratch.height / 2),
        text,
        fill=fill,
        font=font,
        anchor="mm",
    )
    rotated = scratch.rotate(90, expand=True, resample=Image.Resampling.BICUBIC)
    position = (
        int(round(center[0] - rotated.width / 2)),
        int(round(center[1] - rotated.height / 2)),
    )
    canvas.paste(rotated, position, rotated)


def save_wgs84_blocking_map(
    values: np.ndarray,
    city_fraction: np.ndarray,
    bounds_projected: tuple[float, float, float, float],
    city_name: str,
    projected_crs: str,
    path: str | Path,
    *,
    period_label: str = "Mean",
    subtitle: str = "Mean of nine standardized solar directions",
    interpolation: str = "bilinear",
    draw_boundary: bool = True,
    quantity_label: str = "combined shade blocking",
    legend_lines: tuple[str, str] = (
        "Combined",
        "blocked fraction",
    ),
    palette: np.ndarray = PALETTE,
) -> Path:
    """Save a WGS84 city map with geographic axes and a geodesic scale bar."""
    try:
        from pyproj import Geod
    except ImportError as exc:
        raise ImportError("WGS84 map export requires pyproj.") from exc
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    wgs_values, wgs_fraction, bounds = reproject_blocking_to_wgs84(
        values,
        city_fraction,
        bounds_projected,
        projected_crs,
    )
    valid = wgs_fraction > 0.01
    rgb = _colorize(wgs_values, valid, palette)
    edge = np.flipud(valid & ~binary_erosion(valid))

    canvas_width, canvas_height = 1600, 1220
    canvas = Image.new("RGB", (canvas_width, canvas_height), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    title_font = _font(46, bold=True)
    subtitle_font = _font(25)
    label_font = _font(24)
    small_font = _font(20)
    north_font = _font(34, bold=True)
    draw.text(
        (85, 38),
        f"{city_name}: {period_label} {quantity_label}",
        fill="#202020",
        font=title_font,
    )
    draw.text((85, 88), subtitle, fill="#555555", font=subtitle_font)

    left, bottom, right, top = bounds
    longitude_span = right - left
    latitude_span = top - bottom
    middle_latitude = (bottom + top) / 2
    physical_width = longitude_span * max(
        math.cos(math.radians(middle_latitude)),
        0.15,
    )
    physical_height = latitude_span
    box = (125, 155, 1250, 1080)
    box_width = box[2] - box[0]
    box_height = box[3] - box[1]
    display_scale = min(
        box_width / max(physical_width, 1e-12),
        box_height / max(physical_height, 1e-12),
    )
    map_width = int(round(physical_width * display_scale))
    map_height = int(round(physical_height * display_scale))
    map_left = box[0] + (box_width - map_width) // 2
    map_top = box[1] + (box_height - map_height) // 2
    map_right = map_left + map_width
    map_bottom = map_top + map_height

    resampling = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
    }.get(interpolation)
    if resampling is None:
        raise ValueError("interpolation must be 'nearest' or 'bilinear'.")
    map_image = Image.fromarray(rgb).resize(
        (map_width, map_height),
        resampling,
    )
    canvas.paste(map_image, (map_left, map_top))
    if draw_boundary:
        edge_image = Image.fromarray((edge * 255).astype(np.uint8)).resize(
            (map_width, map_height),
            Image.Resampling.NEAREST,
        )
        overlay = np.asarray(canvas).copy()
        map_slice = overlay[map_top:map_bottom, map_left:map_right]
        map_slice[np.asarray(edge_image) > 0] = [25, 25, 25]
        canvas = Image.fromarray(overlay)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle(
        (map_left, map_top, map_right, map_bottom),
        outline="#222222",
        width=2,
    )

    ticks = 5
    longitude_decimals = (
        4 if longitude_span < 0.02 else 3 if longitude_span < 0.2 else 2
    )
    latitude_decimals = (
        4 if latitude_span < 0.02 else 3 if latitude_span < 0.2 else 2
    )
    for index in range(ticks):
        fraction = index / (ticks - 1)
        x = map_left + fraction * map_width
        longitude = left + fraction * longitude_span
        draw.line((x, map_bottom, x, map_bottom + 8), fill="#222222", width=2)
        draw.text(
            (x, map_bottom + 14),
            f"{longitude:.{longitude_decimals}f}°",
            fill="#333333",
            font=small_font,
            anchor="ma",
        )
        y = map_bottom - fraction * map_height
        latitude = bottom + fraction * latitude_span
        draw.line((map_left - 8, y, map_left, y), fill="#222222", width=2)
        draw.text(
            (map_left - 14, y),
            f"{latitude:.{latitude_decimals}f}°",
            fill="#333333",
            font=small_font,
            anchor="rm",
        )
    draw.text(
        ((map_left + map_right) / 2, map_bottom + 48),
        "Longitude (WGS 84)",
        fill="#333333",
        font=label_font,
        anchor="ma",
    )
    _draw_vertical_label(
        canvas,
        "Latitude (WGS 84)",
        (48, (map_top + map_bottom) / 2),
        label_font,
        "#333333",
    )
    draw = ImageDraw.Draw(canvas)

    arrow_x, arrow_y = map_right - 70, map_top + 100
    draw.text(
        (arrow_x, arrow_y - 72),
        "N",
        fill="#111111",
        font=north_font,
        anchor="mm",
    )
    draw.polygon(
        [
            (arrow_x, arrow_y - 50),
            (arrow_x - 18, arrow_y + 22),
            (arrow_x, arrow_y + 8),
            (arrow_x + 18, arrow_y + 22),
        ],
        fill="#111111",
    )

    geod = Geod(ellps="WGS84")
    _, _, extent_width_m = geod.inv(
        left,
        middle_latitude,
        right,
        middle_latitude,
    )
    scale_length = _nice_scale_length(extent_width_m)
    scale_pixels = scale_length / max(extent_width_m, 1.0) * map_width
    sx0 = map_left + 45
    sy = map_bottom - 42
    half = scale_pixels / 2
    draw.rectangle((sx0, sy - 14, sx0 + half, sy), fill="#111111")
    draw.rectangle(
        (sx0 + half, sy - 14, sx0 + scale_pixels, sy),
        fill="#FFFFFF",
        outline="#111111",
    )
    draw.rectangle(
        (sx0, sy - 14, sx0 + scale_pixels, sy),
        outline="#111111",
        width=2,
    )
    draw.text((sx0, sy + 8), "0", fill="#111111", font=small_font, anchor="ma")
    draw.text(
        (sx0 + scale_pixels, sy + 8),
        f"{scale_length / 1000:g} km",
        fill="#111111",
        font=small_font,
        anchor="ma",
    )

    legend_x0, legend_x1 = 1340, 1390
    legend_top, legend_bottom = 260, 850
    gradient = np.linspace(0.0, 1.0, legend_bottom - legend_top)[:, None]
    legend_rgb = _colorize(
        gradient,
        np.ones_like(gradient, dtype=bool),
        palette,
    )
    canvas.paste(
        Image.fromarray(legend_rgb).resize(
            (legend_x1 - legend_x0, legend_bottom - legend_top),
            Image.Resampling.BILINEAR,
        ),
        (legend_x0, legend_top),
    )
    draw = ImageDraw.Draw(canvas)
    draw.rectangle(
        (legend_x0, legend_top, legend_x1, legend_bottom),
        outline="#222222",
        width=2,
    )
    draw.text(
        ((legend_x0 + legend_x1) / 2, legend_top - 56),
        legend_lines[0],
        fill="#222222",
        font=label_font,
        anchor="mm",
    )
    draw.text(
        ((legend_x0 + legend_x1) / 2, legend_top - 30),
        legend_lines[1],
        fill="#222222",
        font=label_font,
        anchor="mm",
    )
    for value in np.linspace(0, 1, 6):
        y = legend_bottom - value * (legend_bottom - legend_top)
        draw.line((legend_x1, y, legend_x1 + 9, y), fill="#222222", width=2)
        draw.text(
            (legend_x1 + 16, y),
            f"{value:.1f}",
            fill="#222222",
            font=small_font,
            anchor="lm",
        )
    draw.text(
        (1310, 915),
        "CRS: WGS 84 (EPSG:4326)",
        fill="#444444",
        font=small_font,
    )
    draw.text(
        (1310, 944),
        "Source evaluation grid: 100 m",
        fill="#444444",
        font=small_font,
    )
    draw.text(
        (85, 1165),
        (
            "City boundary in black; raster reprojected from the local metric CRS."
            if draw_boundary
            else "Representative tile; raster reprojected from the local metric CRS."
        ),
        fill="#555555",
        font=small_font,
    )
    canvas.save(destination, format="PNG", dpi=(600, 600))
    return destination


def save_cartographic_blocking_map(
    values: np.ndarray,
    city_fraction: np.ndarray,
    bounds_projected: tuple[float, float, float, float],
    city_name: str,
    projected_crs: str,
    path: str | Path,
) -> Path:
    """Save a projected city map with scale bar, legend, north arrow, ticks."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    valid = city_fraction > 0
    rgb = _colorize(values, valid)
    edge = valid & ~binary_erosion(valid)
    edge = np.flipud(edge)

    canvas_width, canvas_height = 1600, 1220
    canvas = Image.new("RGB", (canvas_width, canvas_height), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    title_font = _font(46, bold=True)
    subtitle_font = _font(25)
    label_font = _font(24)
    small_font = _font(20)
    north_font = _font(34, bold=True)
    draw.text(
        (85, 38),
        f"{city_name}: mean combined shade blocking",
        fill="#202020",
        font=title_font,
    )
    draw.text(
        (85, 88),
        "Nine standardized solar directions; 100 m evaluation grid",
        fill="#555555",
        font=subtitle_font,
    )

    left, bottom, right, top = map(float, bounds_projected)
    extent_width = right - left
    extent_height = top - bottom
    box = (125, 155, 1250, 1080)
    box_width = box[2] - box[0]
    box_height = box[3] - box[1]
    scale = min(box_width / extent_width, box_height / extent_height)
    map_width = int(round(extent_width * scale))
    map_height = int(round(extent_height * scale))
    map_left = box[0] + (box_width - map_width) // 2
    map_top = box[1] + (box_height - map_height) // 2
    map_right = map_left + map_width
    map_bottom = map_top + map_height

    map_image = Image.fromarray(rgb).resize(
        (map_width, map_height),
        Image.Resampling.BILINEAR,
    )
    canvas.paste(map_image, (map_left, map_top))
    edge_image = Image.fromarray((edge * 255).astype(np.uint8)).resize(
        (map_width, map_height),
        Image.Resampling.NEAREST,
    )
    edge_array = np.asarray(edge_image) > 0
    overlay = np.asarray(canvas).copy()
    map_slice = overlay[map_top:map_bottom, map_left:map_right]
    map_slice[edge_array] = [25, 25, 25]
    canvas = Image.fromarray(overlay)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle(
        (map_left, map_top, map_right, map_bottom),
        outline="#222222",
        width=2,
    )

    ticks = 5
    for index in range(ticks):
        fraction = index / (ticks - 1)
        x = map_left + fraction * map_width
        easting = left + fraction * extent_width
        draw.line((x, map_bottom, x, map_bottom + 8), fill="#222222", width=2)
        draw.text(
            (x, map_bottom + 14),
            f"{easting / 1000:.0f}",
            fill="#333333",
            font=small_font,
            anchor="ma",
        )
        y = map_bottom - fraction * map_height
        northing = bottom + fraction * extent_height
        draw.line((map_left - 8, y, map_left, y), fill="#222222", width=2)
        draw.text(
            (map_left - 14, y),
            f"{northing / 1000:.0f}",
            fill="#333333",
            font=small_font,
            anchor="rm",
        )
    draw.text(
        ((map_left + map_right) / 2, map_bottom + 48),
        "Easting (km)",
        fill="#333333",
        font=label_font,
        anchor="ma",
    )
    _draw_vertical_label(
        canvas,
        "Northing (km)",
        (48, (map_top + map_bottom) / 2),
        label_font,
        "#333333",
    )
    draw = ImageDraw.Draw(canvas)

    # North arrow.
    arrow_x, arrow_y = map_right - 70, map_top + 100
    draw.text(
        (arrow_x, arrow_y - 72),
        "N",
        fill="#111111",
        font=north_font,
        anchor="mm",
    )
    draw.polygon(
        [
            (arrow_x, arrow_y - 50),
            (arrow_x - 18, arrow_y + 22),
            (arrow_x, arrow_y + 8),
            (arrow_x + 18, arrow_y + 22),
        ],
        fill="#111111",
    )

    # Scale bar, placed within lower-left map area.
    scale_length = _nice_scale_length(extent_width)
    scale_pixels = scale_length / extent_width * map_width
    sx0 = map_left + 45
    sy = map_bottom - 42
    half = scale_pixels / 2
    draw.rectangle((sx0, sy - 14, sx0 + half, sy), fill="#111111")
    draw.rectangle(
        (sx0 + half, sy - 14, sx0 + scale_pixels, sy),
        fill="#FFFFFF",
        outline="#111111",
    )
    draw.rectangle(
        (sx0, sy - 14, sx0 + scale_pixels, sy),
        outline="#111111",
        width=2,
    )
    draw.text(
        (sx0, sy + 8),
        "0",
        fill="#111111",
        font=small_font,
        anchor="ma",
    )
    draw.text(
        (sx0 + scale_pixels, sy + 8),
        f"{scale_length / 1000:g} km",
        fill="#111111",
        font=small_font,
        anchor="ma",
    )

    # Continuous legend.
    legend_x0, legend_x1 = 1340, 1390
    legend_top, legend_bottom = 260, 850
    gradient = np.linspace(0.0, 1.0, legend_bottom - legend_top)[:, None]
    legend_rgb = _colorize(gradient, np.ones_like(gradient, dtype=bool))
    legend_image = Image.fromarray(legend_rgb).resize(
        (legend_x1 - legend_x0, legend_bottom - legend_top),
        Image.Resampling.BILINEAR,
    )
    canvas.paste(legend_image, (legend_x0, legend_top))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle(
        (legend_x0, legend_top, legend_x1, legend_bottom),
        outline="#222222",
        width=2,
    )
    draw.text(
        ((legend_x0 + legend_x1) / 2, legend_top - 56),
        "Combined",
        fill="#222222",
        font=label_font,
        anchor="mm",
    )
    draw.text(
        ((legend_x0 + legend_x1) / 2, legend_top - 30),
        "blocked fraction",
        fill="#222222",
        font=label_font,
        anchor="mm",
    )
    for value in np.linspace(0, 1, 6):
        y = legend_bottom - value * (legend_bottom - legend_top)
        draw.line((legend_x1, y, legend_x1 + 9, y), fill="#222222", width=2)
        draw.text(
            (legend_x1 + 16, y),
            f"{value:.1f}",
            fill="#222222",
            font=small_font,
            anchor="lm",
        )
    draw.text(
        (1330, 915),
        f"CRS: {projected_crs}",
        fill="#444444",
        font=small_font,
    )
    draw.text(
        (1330, 944),
        "Resolution: 100 m",
        fill="#444444",
        font=small_font,
    )
    draw.text(
        (85, 1165),
        "City boundary in black; cells outside the CityID3280 polygon are masked.",
        fill="#555555",
        font=small_font,
    )
    canvas.save(destination, format="PNG", dpi=(600, 600))
    return destination
