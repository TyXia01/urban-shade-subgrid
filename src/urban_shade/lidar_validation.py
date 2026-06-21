from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import SolarDirection
from .location import LocationConfig
from .raytrace_gpu import trace_and_aggregate_directions_gpu
from .real_multiscale import load_saved_city_bundle
from .types import CoarseScene, GridSpec, OpticalParameters, VoxelScene
from .voxel import voxelize_scene


_TILE_PATTERN = re.compile(r"_w(\d{4})n(\d{4})\.laz$", re.IGNORECASE)
_SCENE_FIELDS = (
    "built_fraction",
    "building_height_m",
    "canopy_fraction",
    "vegetation_height_m",
    "lai",
    "terrain_height_m",
)


@dataclass(frozen=True)
class PhoenixLidarPaths:
    """Inputs created by the Phoenix point-cloud preprocessing workflow."""

    logs_directory: Path

    @property
    def sample_tiles(self) -> Path:
        return self.logs_directory / "phoenix_shade_sample_tiles.csv"

    @property
    def lidar_shade(self) -> Path:
        return self.logs_directory / "phoenix_sample_shade_results.csv"

    @property
    def file_classification(self) -> Path:
        return (
            self.logs_directory
            / "phoenix_building_veg_classification_by_file_qc.csv"
        )

    @property
    def classification_summary(self) -> Path:
        return (
            self.logs_directory
            / "phoenix_building_veg_classification_overall_qc.csv"
        )

    @property
    def tile_manifest(self) -> Path:
        return self.logs_directory / "phoenix_urban_laz_manifest.csv"

    def required(self) -> tuple[Path, ...]:
        return (
            self.sample_tiles,
            self.lidar_shade,
            self.file_classification,
            self.classification_summary,
            self.tile_manifest,
        )


def check_lidar_paths(paths: PhoenixLidarPaths) -> dict[str, bool]:
    return {path.name: path.exists() for path in paths.required()}


def _parse_tile_ids(name: str) -> tuple[int, int]:
    match = _TILE_PATTERN.search(str(name))
    if match is None:
        raise ValueError(f"Cannot parse point-cloud tile identifiers: {name}")
    return int(match.group(1)), int(match.group(2))


def _make_tertile(series: pd.Series, labels: list[str]) -> pd.Series:
    ranked = series.astype(float).rank(method="first")
    return pd.qcut(ranked, q=3, labels=labels)


def reconstruct_sampling_frame(
    file_qc: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Reproduce the sampling frame, including its missing-class limitation."""
    frame = file_qc.loc[file_qc["status"].eq("ok")].copy()
    for column in (
        "class_1",
        "class_2",
        "class_3",
        "class_4",
        "class_5",
        "class_6",
        "class_7",
    ):
        if column not in frame:
            frame[column] = np.nan

    denominator = frame["point_count"].replace(0, np.nan)
    frame["veg_points"] = (
        frame["class_3"] + frame["class_4"] + frame["class_5"]
    )
    frame["veg_pct"] = frame["veg_points"] / denominator * 100.0
    frame["building_pct"] = frame["class_6"] / denominator * 100.0
    frame["ground_pct"] = frame["class_2"] / denominator * 100.0
    frame["unclassified_pct"] = frame["class_1"] / denominator * 100.0

    parsed = frame["file"].map(_parse_tile_ids)
    frame["w_id"] = [value[0] for value in parsed]
    frame["n_id"] = [value[1] for value in parsed]

    # This intentionally reproduces the executed notebook logic. Files with
    # no class-6 column value were omitted from the original stratification.
    frame["building_stratum"] = _make_tertile(
        frame["building_pct"],
        ["B_low", "B_mid", "B_high"],
    )
    frame["veg_stratum"] = _make_tertile(
        frame["veg_pct"],
        ["V_low", "V_mid", "V_high"],
    )
    assigned = frame.dropna(
        subset=["building_stratum", "veg_stratum"]
    ).copy()
    assigned["stratum"] = (
        assigned["building_stratum"].astype(str)
        + "_"
        + assigned["veg_stratum"].astype(str)
    )
    summary = {
        "classified_tiles": int(len(frame)),
        "sampling_frame_tiles": int(len(assigned)),
        "tiles_excluded_missing_class6": int(
            frame["building_stratum"].isna().sum()
        ),
        "sampling_frame_fraction": float(len(assigned) / len(frame)),
    }
    return assigned, summary


def _tile_core_bounds(
    sample: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    plot_size_m: float = 500.0,
) -> pd.DataFrame:
    manifest_columns = [
        "file",
        "tile_xmin",
        "tile_xmax",
        "tile_ymin",
        "tile_ymax",
    ]
    merged = sample.merge(
        manifest[manifest_columns].drop_duplicates("file"),
        on="file",
        how="left",
        validate="one_to_one",
    )
    missing = merged["tile_xmin"].isna()
    if missing.any():
        fallback = merged.loc[missing, "file"].map(_parse_tile_ids)
        merged.loc[missing, "tile_xmin"] = [
            value[0] * 1000.0 for value in fallback
        ]
        merged.loc[missing, "tile_xmax"] = (
            merged.loc[missing, "tile_xmin"] + 1000.0
        )
        merged.loc[missing, "tile_ymin"] = [
            value[1] * 1000.0 for value in fallback
        ]
        merged.loc[missing, "tile_ymax"] = (
            merged.loc[missing, "tile_ymin"] + 1000.0
        )
    center_x = (merged["tile_xmin"] + merged["tile_xmax"]) / 2.0
    center_y = (merged["tile_ymin"] + merged["tile_ymax"]) / 2.0
    half = plot_size_m / 2.0
    merged["core_xmin"] = center_x - half
    merged["core_xmax"] = center_x + half
    merged["core_ymin"] = center_y - half
    merged["core_ymax"] = center_y + half
    return merged


def rectangle_weighted_mean(
    values: np.ndarray,
    *,
    grid_west: float,
    grid_south: float,
    resolution_m: float,
    bounds: tuple[float, float, float, float],
) -> float:
    """Area-weight a south-up raster over an arbitrary rectangular footprint."""
    x0, y0, x1, y1 = (float(value) for value in bounds)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Rectangle bounds must have positive area.")
    ny, nx = values.shape
    column0 = max(0, int(math.floor((x0 - grid_west) / resolution_m)))
    column1 = min(nx, int(math.ceil((x1 - grid_west) / resolution_m)))
    row0 = max(0, int(math.floor((y0 - grid_south) / resolution_m)))
    row1 = min(ny, int(math.ceil((y1 - grid_south) / resolution_m)))
    weighted_sum = 0.0
    weight_sum = 0.0
    for row in range(row0, row1):
        cell_y0 = grid_south + row * resolution_m
        cell_y1 = cell_y0 + resolution_m
        overlap_y = max(0.0, min(y1, cell_y1) - max(y0, cell_y0))
        if overlap_y <= 0.0:
            continue
        for column in range(column0, column1):
            cell_x0 = grid_west + column * resolution_m
            cell_x1 = cell_x0 + resolution_m
            overlap_x = max(0.0, min(x1, cell_x1) - max(x0, cell_x0))
            weight = overlap_x * overlap_y
            if weight > 0.0 and np.isfinite(values[row, column]):
                weighted_sum += float(values[row, column]) * weight
                weight_sum += weight
    if weight_sum <= 0.0:
        return float("nan")
    return weighted_sum / weight_sum


def add_city_coverage(
    samples: pd.DataFrame,
    *,
    city_fraction: np.ndarray,
    city_bounds: tuple[float, float, float, float],
    evaluation_resolution_m: float,
) -> pd.DataFrame:
    output = samples.copy()
    west, south, _, _ = city_bounds
    output["city_coverage"] = [
        rectangle_weighted_mean(
            city_fraction,
            grid_west=west,
            grid_south=south,
            resolution_m=evaluation_resolution_m,
            bounds=(
                row.core_xmin,
                row.core_ymin,
                row.core_xmax,
                row.core_ymax,
            ),
        )
        for row in output.itertuples(index=False)
    ]
    return output


def prepare_validation_inputs(
    paths: PhoenixLidarPaths,
    *,
    model_fields_path: Path,
    lidar_shade_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    missing = [path for path in paths.required() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Phoenix point-cloud inputs: "
            + ", ".join(str(path) for path in missing)
        )
    sample = pd.read_csv(paths.sample_tiles)
    lidar = pd.read_csv(lidar_shade_path or paths.lidar_shade)
    file_qc = pd.read_csv(paths.file_classification)
    manifest = pd.read_csv(paths.tile_manifest)
    population, sampling_summary = reconstruct_sampling_frame(file_qc)

    sample = _tile_core_bounds(sample, manifest)
    population_counts = population["stratum"].value_counts()
    sample_counts = sample["stratum"].value_counts()
    sample["population_tiles"] = sample["stratum"].map(population_counts)
    sample["sample_tiles"] = sample["stratum"].map(sample_counts)
    sample["sampling_weight"] = (
        sample["population_tiles"] / sample["sample_tiles"]
    )

    with np.load(model_fields_path) as fields:
        sample = add_city_coverage(
            sample,
            city_fraction=fields["city_fraction"],
            city_bounds=tuple(fields["bounds_projected"]),
            evaluation_resolution_m=100.0,
        )
    lidar = lidar.loc[lidar["status"].eq("ok")].copy()
    paired = lidar.merge(
        sample[
            [
                "file",
                "stratum",
                "core_xmin",
                "core_xmax",
                "core_ymin",
                "core_ymax",
                "city_coverage",
                "population_tiles",
                "sample_tiles",
                "sampling_weight",
            ]
        ],
        on=["file", "stratum"],
        how="inner",
        validate="many_to_one",
    )
    paired["time"] = pd.to_datetime(paired["time"], utc=True)
    phoenix_time = paired["time"].dt.tz_convert("America/Phoenix")
    paired["period"] = np.select(
        [
            phoenix_time.dt.hour < 11,
            phoenix_time.dt.hour < 14,
        ],
        ["morning", "midday"],
        default="afternoon",
    )
    audit = {
        **sampling_summary,
        "sample_tiles": int(sample["file"].nunique()),
        "paired_observations": int(len(paired)),
        "complete_city_tiles_95pct": int(
            sample.loc[sample["city_coverage"] >= 0.95, "file"].nunique()
        ),
        "complete_city_tiles_80pct": int(
            sample.loc[sample["city_coverage"] >= 0.80, "file"].nunique()
        ),
        "minimum_solar_elevation_deg": float(
            paired["solar_elevation"].min()
        ),
        "maximum_solar_elevation_deg": float(
            paired["solar_elevation"].max()
        ),
    }
    return sample, paired, audit


def _shift_array(values: np.ndarray, row_shift: int, column_shift: int):
    output = np.zeros_like(values)
    ny, nx = values.shape
    source_row0 = max(0, -row_shift)
    source_row1 = min(ny, ny - row_shift)
    source_column0 = max(0, -column_shift)
    source_column1 = min(nx, nx - column_shift)
    target_row0 = max(0, row_shift)
    target_row1 = min(ny, ny + row_shift)
    target_column0 = max(0, column_shift)
    target_column1 = min(nx, nx + column_shift)
    if (
        source_row1 > source_row0
        and source_column1 > source_column0
    ):
        output[
            target_row0:target_row1,
            target_column0:target_column1,
        ] = values[
            source_row0:source_row1,
            source_column0:source_column1,
        ]
    return output


def _shadow_offsets(
    maximum_height_m: float,
    solar_azimuth_deg: float,
    solar_elevation_deg: float,
    grid_resolution_m: float,
):
    if solar_elevation_deg <= 2.0 or maximum_height_m <= 0.0:
        return
    tangent = math.tan(math.radians(solar_elevation_deg))
    maximum_steps = int(
        math.ceil(maximum_height_m / tangent / grid_resolution_m)
    )
    shadow_azimuth = math.radians((solar_azimuth_deg + 180.0) % 360.0)
    previous = None
    for step in range(1, maximum_steps + 1):
        distance_m = step * grid_resolution_m
        required_height_m = distance_m * tangent
        column_shift = int(round(math.sin(shadow_azimuth) * step))
        row_shift = int(round(-math.cos(shadow_azimuth) * step))
        offset = (row_shift, column_shift)
        if offset == (0, 0) or offset == previous:
            continue
        previous = offset
        yield required_height_m, row_shift, column_shift


def geometric_shadow_from_height(
    height_grid: np.ndarray,
    solar_azimuth_deg: float,
    solar_elevation_deg: float,
    *,
    grid_resolution_m: float,
) -> np.ndarray:
    shadow = np.zeros_like(height_grid, dtype=bool)
    maximum_height = float(np.nanmax(height_grid))
    for required_height, row_shift, column_shift in _shadow_offsets(
        maximum_height,
        solar_azimuth_deg,
        solar_elevation_deg,
        grid_resolution_m,
    ):
        caster = height_grid >= required_height
        if caster.any():
            shadow |= _shift_array(caster, row_shift, column_shift)
    return shadow


def building_cast_shadow_from_height(
    height_grid: np.ndarray,
    solar_azimuth_deg: float,
    solar_elevation_deg: float,
    *,
    grid_resolution_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cast shadow and the legacy footprint-inclusive shadow.

    Connected building labels remove each building's own footprint from its
    shifted shadow while retaining shadows falling on other buildings.
    """
    from scipy.ndimage import label

    plan = height_grid > 0.0
    components, _ = label(plan, structure=np.ones((3, 3), dtype=np.uint8))
    cast_shadow = np.zeros_like(plan)
    geometric_shadow = np.zeros_like(plan)
    maximum_height = float(np.nanmax(height_grid))
    for required_height, row_shift, column_shift in _shadow_offsets(
        maximum_height,
        solar_azimuth_deg,
        solar_elevation_deg,
        grid_resolution_m,
    ):
        caster = height_grid >= required_height
        if not caster.any():
            continue
        shifted_caster = _shift_array(caster, row_shift, column_shift)
        shifted_component = _shift_array(
            np.where(caster, components, 0),
            row_shift,
            column_shift,
        )
        geometric_shadow |= shifted_caster
        same_building = (
            shifted_component > 0
        ) & (shifted_component == components)
        cast_shadow |= shifted_caster & ~same_building
    return cast_shadow, geometric_shadow


def build_lidar_height_grids(
    laz_path: Path,
    *,
    core_bounds: tuple[float, float, float, float],
    buffer_m: float = 240.0,
    grid_resolution_m: float = 2.0,
    chunk_size: int = 1_000_000,
) -> dict[str, np.ndarray | float]:
    """Build ground, building-height and vegetation-height grids from LAZ."""
    try:
        import laspy
        from scipy.ndimage import distance_transform_edt
    except ImportError as exc:
        raise ImportError(
            "Raw point-cloud recomputation requires laspy[lazrs] and scipy."
        ) from exc

    with laspy.open(laz_path) as reader:
        tile_xmin, tile_ymin, _ = reader.header.mins
        tile_xmax, tile_ymax, _ = reader.header.maxs
    xmin = max(float(tile_xmin), core_bounds[0] - buffer_m)
    xmax = min(float(tile_xmax), core_bounds[2] + buffer_m)
    ymin = max(float(tile_ymin), core_bounds[1] - buffer_m)
    ymax = min(float(tile_ymax), core_bounds[3] + buffer_m)
    nx = int(math.ceil((xmax - xmin) / grid_resolution_m))
    ny = int(math.ceil((ymax - ymin) / grid_resolution_m))
    ground_min = np.full((ny, nx), np.inf, dtype=np.float32)
    building_maximum = np.full((ny, nx), -np.inf, dtype=np.float32)
    vegetation_maximum = np.full((ny, nx), -np.inf, dtype=np.float32)

    with laspy.open(laz_path) as reader:
        for points in reader.chunk_iterator(chunk_size):
            x = np.asarray(points.x)
            y = np.asarray(points.y)
            mask = (
                (x >= xmin)
                & (x < xmax)
                & (y >= ymin)
                & (y < ymax)
            )
            if not mask.any():
                continue
            x = x[mask]
            y = y[mask]
            z = np.asarray(points.z)[mask].astype(np.float32)
            classification = np.asarray(points.classification)[mask]
            columns = np.floor(
                (x - xmin) / grid_resolution_m
            ).astype(np.int32)
            rows = np.floor(
                (y - ymin) / grid_resolution_m
            ).astype(np.int32)
            valid = (
                (columns >= 0)
                & (columns < nx)
                & (rows >= 0)
                & (rows < ny)
            )
            columns = columns[valid]
            rows = rows[valid]
            z = z[valid]
            classification = classification[valid]
            ground = classification == 2
            if ground.any():
                np.minimum.at(
                    ground_min,
                    (rows[ground], columns[ground]),
                    z[ground],
                )
            building = classification == 6
            if building.any():
                np.maximum.at(
                    building_maximum,
                    (rows[building], columns[building]),
                    z[building],
                )
            vegetation = np.isin(classification, (3, 4, 5))
            if vegetation.any():
                np.maximum.at(
                    vegetation_maximum,
                    (rows[vegetation], columns[vegetation]),
                    z[vegetation],
                )

    valid_ground = np.isfinite(ground_min)
    if not valid_ground.any():
        raise RuntimeError(f"No ground returns in {laz_path.name}")
    nearest = distance_transform_edt(
        ~valid_ground,
        return_distances=False,
        return_indices=True,
    )
    terrain = ground_min[tuple(nearest)]
    building_height = np.where(
        np.isfinite(building_maximum),
        building_maximum - terrain,
        0.0,
    )
    vegetation_height = np.where(
        np.isfinite(vegetation_maximum),
        vegetation_maximum - terrain,
        0.0,
    )
    building_height = np.where(
        building_height > 0.5,
        building_height,
        0.0,
    ).astype(np.float32)
    vegetation_height = np.where(
        vegetation_height > 0.5,
        vegetation_height,
        0.0,
    ).astype(np.float32)
    return {
        "terrain": terrain.astype(np.float32),
        "building_height": building_height,
        "vegetation_height": vegetation_height,
        "xmin": xmin,
        "ymin": ymin,
        "xmax": xmax,
        "ymax": ymax,
        "grid_resolution_m": grid_resolution_m,
    }


def _raw_laz_path(classified_laz_path: Path) -> Path:
    return (
        classified_laz_path.parent.parent
        / "LAZ_Phoenix_Urban"
        / classified_laz_path.name
    )


def build_lidar_optical_fields(
    classified_laz_path: Path,
    *,
    grid: dict[str, np.ndarray | float],
    support_resolution_m: float = 20.0,
    minimum_valid_pulses: int = 30,
    lidar_projection_coefficient: float = 0.5,
    maximum_area_lai: float = 8.0,
    maximum_local_lai: float = 12.0,
    chunk_size: int = 1_000_000,
) -> dict[str, np.ndarray | float]:
    """Estimate an independent effective LAI field from LiDAR gap fraction.

    Classified returns define ground and vegetation. Pulse and scan-angle
    metadata are read from the matching unclassified USGS LAZ when available.
    The resulting effective LAI is independent of the MODIS LAI used by the
    city model.
    """
    try:
        import laspy
        from scipy.ndimage import distance_transform_edt
    except ImportError as exc:
        raise ImportError(
            "LiDAR optical-field estimation requires laspy[lazrs] and scipy."
        ) from exc
    if support_resolution_m <= 0.0:
        raise ValueError("support_resolution_m must be positive.")
    if lidar_projection_coefficient <= 0.0:
        raise ValueError("lidar_projection_coefficient must be positive.")

    xmin = float(grid["xmin"])
    ymin = float(grid["ymin"])
    xmax = float(grid["xmax"])
    ymax = float(grid["ymax"])
    support_nx = int(math.ceil((xmax - xmin) / support_resolution_m))
    support_ny = int(math.ceil((ymax - ymin) / support_resolution_m))
    ground_count = np.zeros((support_ny, support_nx), dtype=np.uint32)
    vegetation_count = np.zeros((support_ny, support_nx), dtype=np.uint32)
    raw_path = _raw_laz_path(classified_laz_path)
    pulse_path = raw_path if raw_path.exists() else classified_laz_path

    with laspy.open(classified_laz_path) as classified_reader, laspy.open(
        pulse_path
    ) as pulse_reader:
        if classified_reader.header.point_count != pulse_reader.header.point_count:
            raise ValueError(
                "Classified and pulse-source LAZ files have different point "
                f"counts for {classified_laz_path.name}."
            )
        classified_chunks = classified_reader.chunk_iterator(chunk_size)
        pulse_chunks = pulse_reader.chunk_iterator(chunk_size)
        scan_angle_sum = 0.0
        scan_angle_count = 0
        first_return_count = 0
        single_return_count = 0
        for classified_points, pulse_points in zip(
            classified_chunks,
            pulse_chunks,
            strict=True,
        ):
            x = np.asarray(pulse_points.x)
            y = np.asarray(pulse_points.y)
            return_number = np.asarray(pulse_points.return_number)
            number_of_returns = np.asarray(pulse_points.number_of_returns)
            classification = np.asarray(
                classified_points.classification
            )
            spatial = (
                (x >= xmin)
                & (x < xmax)
                & (y >= ymin)
                & (y < ymax)
            )
            first = spatial & (return_number == 1)
            if hasattr(pulse_points, "withheld"):
                first &= ~np.asarray(pulse_points.withheld, dtype=bool)
            if hasattr(pulse_points, "overlap"):
                first &= ~np.asarray(pulse_points.overlap, dtype=bool)
            if not first.any():
                continue
            first_return_count += int(first.sum())
            single_return_count += int(
                (first & (number_of_returns == 1)).sum()
            )
            angle_raw = np.asarray(pulse_points.scan_angle)[first]
            scan_angle_sum += float(np.abs(angle_raw).sum()) * 0.006
            scan_angle_count += int(angle_raw.size)

            first_x = x[first]
            first_y = y[first]
            first_class = classification[first]
            columns = np.floor(
                (first_x - xmin) / support_resolution_m
            ).astype(np.int32)
            rows = np.floor(
                (first_y - ymin) / support_resolution_m
            ).astype(np.int32)
            valid = (
                (columns >= 0)
                & (columns < support_nx)
                & (rows >= 0)
                & (rows < support_ny)
            )
            columns = columns[valid]
            rows = rows[valid]
            first_class = first_class[valid]
            ground = first_class == 2
            vegetation = np.isin(first_class, (3, 4, 5))
            if ground.any():
                np.add.at(
                    ground_count,
                    (rows[ground], columns[ground]),
                    1,
                )
            if vegetation.any():
                np.add.at(
                    vegetation_count,
                    (rows[vegetation], columns[vegetation]),
                    1,
                )

    valid_count = ground_count.astype(np.float64) + vegetation_count
    gap_fraction = np.divide(
        ground_count.astype(np.float64) + 0.5,
        valid_count + 1.0,
    )
    gap_fraction = np.clip(gap_fraction, 0.01, 0.99)
    scan_zenith_deg = (
        scan_angle_sum / scan_angle_count
        if scan_angle_count > 0
        else 0.0
    )
    area_lai = (
        -np.log(gap_fraction)
        * math.cos(math.radians(scan_zenith_deg))
        / lidar_projection_coefficient
    )
    area_lai = np.clip(area_lai, 0.0, maximum_area_lai)

    vegetation_plan = np.asarray(grid["vegetation_height"]) > 0.0
    resolution = float(grid["grid_resolution_m"])
    height, width = vegetation_plan.shape
    x_centers = xmin + (np.arange(width) + 0.5) * resolution
    y_centers = ymin + (np.arange(height) + 0.5) * resolution
    support_columns = np.clip(
        np.floor((x_centers - xmin) / support_resolution_m).astype(int),
        0,
        support_nx - 1,
    )
    support_rows = np.clip(
        np.floor((y_centers - ymin) / support_resolution_m).astype(int),
        0,
        support_ny - 1,
    )
    support_cell_count = np.zeros(
        (support_ny, support_nx),
        dtype=np.uint32,
    )
    support_canopy_count = np.zeros_like(support_cell_count)
    row_grid, column_grid = np.meshgrid(
        support_rows,
        support_columns,
        indexing="ij",
    )
    np.add.at(
        support_cell_count,
        (row_grid.ravel(), column_grid.ravel()),
        1,
    )
    np.add.at(
        support_canopy_count,
        (
            row_grid[vegetation_plan],
            column_grid[vegetation_plan],
        ),
        1,
    )
    canopy_fraction = np.divide(
        support_canopy_count,
        support_cell_count,
        out=np.zeros_like(support_canopy_count, dtype=np.float64),
        where=support_cell_count > 0,
    )
    reliable = (
        (valid_count >= minimum_valid_pulses)
        & (vegetation_count > 0)
        & (canopy_fraction > 0.0)
    )
    if not reliable.any():
        raise RuntimeError(
            f"No reliable LiDAR gap-fraction supports in "
            f"{classified_laz_path.name}."
        )
    nearest = distance_transform_edt(
        ~reliable,
        return_distances=False,
        return_indices=True,
    )
    filled_area_lai = area_lai[tuple(nearest)]
    filled_gap = gap_fraction[tuple(nearest)]
    filled_valid_count = valid_count[tuple(nearest)]
    local_lai_support = np.divide(
        filled_area_lai,
        canopy_fraction,
        out=np.zeros_like(filled_area_lai),
        where=canopy_fraction > 0.0,
    )
    local_lai_support = np.clip(
        local_lai_support,
        0.0,
        maximum_local_lai,
    )
    local_lai = local_lai_support[
        support_rows[:, None],
        support_columns[None, :],
    ]
    local_lai = np.where(vegetation_plan, local_lai, 0.0)
    area_lai_grid = filled_area_lai[
        support_rows[:, None],
        support_columns[None, :],
    ]
    gap_grid = filled_gap[
        support_rows[:, None],
        support_columns[None, :],
    ]
    pulse_grid = filled_valid_count[
        support_rows[:, None],
        support_columns[None, :],
    ]
    return {
        "lidar_lai_local": local_lai.astype(np.float32),
        "lidar_lai_area": area_lai_grid.astype(np.float32),
        "lidar_gap_fraction": gap_grid.astype(np.float32),
        "lidar_valid_pulse_count": pulse_grid.astype(np.float32),
        "lidar_support_resolution_m": float(support_resolution_m),
        "lidar_projection_coefficient": float(
            lidar_projection_coefficient
        ),
        "lidar_scan_zenith_deg": float(scan_zenith_deg),
        "lidar_first_return_count": float(first_return_count),
        "lidar_single_return_fraction": float(
            single_return_count / first_return_count
            if first_return_count > 0
            else float("nan")
        ),
        "lidar_used_raw_pulse_metadata": float(raw_path.exists()),
    }


def voxelize_lidar_reference(
    grid: dict[str, np.ndarray | float],
    *,
    vertical_resolution_m: float = 2.0,
    physics: OpticalParameters | None = None,
) -> VoxelScene:
    """Create an optical LiDAR voxel scene at the native horizontal grid."""
    optical = physics or OpticalParameters(
        extinction_coefficient=0.5,
        clumping_index=0.9,
        crown_fraction=0.7,
        min_vegetation_height_m=1.0,
        min_lai=0.1,
        lai_is_area_mean=False,
    )
    terrain_height = np.asarray(grid["terrain"], dtype=np.float32)
    building_height = np.asarray(
        grid["building_height"],
        dtype=np.float32,
    )
    vegetation_height = np.asarray(
        grid["vegetation_height"],
        dtype=np.float32,
    )
    local_lai = np.asarray(grid["lidar_lai_local"], dtype=np.float32)
    terrain_height = terrain_height - float(terrain_height.min())
    dz = float(vertical_resolution_m)
    ground_top = np.rint(terrain_height / dz).astype(np.int32)
    building_levels = np.where(
        building_height > 0.5,
        np.ceil(building_height / dz).astype(np.int32),
        0,
    )
    vegetation_levels = np.where(
        (vegetation_height >= optical.min_vegetation_height_m)
        & (local_lai >= optical.min_lai),
        np.ceil(vegetation_height / dz).astype(np.int32),
        0,
    )
    receiver_top = ground_top + building_levels
    vegetation_top = ground_top + vegetation_levels
    nz = int(max(receiver_top.max(), vegetation_top.max()) + 2)
    z = np.arange(nz, dtype=np.int32)[None, None, :]
    terrain = z < ground_top[:, :, None]
    building = (
        (z >= ground_top[:, :, None])
        & (z < receiver_top[:, :, None])
    )
    crown_levels = np.where(
        vegetation_levels > 0,
        np.maximum(
            1,
            np.ceil(
                vegetation_levels * optical.crown_fraction
            ).astype(np.int32),
        ),
        0,
    )
    crown_bottom = np.maximum(
        ground_top,
        vegetation_top - crown_levels,
    )
    crown_depth_m = np.maximum(crown_levels * dz, dz)
    lad = np.divide(
        local_lai,
        crown_depth_m,
        out=np.zeros_like(local_lai),
        where=crown_levels > 0,
    )
    tau_per_level = (
        optical.extinction_coefficient
        * optical.clumping_index
        * lad
        * dz
    )
    vegetation_mask = (
        (z >= crown_bottom[:, :, None])
        & (z < vegetation_top[:, :, None])
    )
    vegetation_tau = np.where(
        vegetation_mask,
        tau_per_level[:, :, None],
        0.0,
    ).astype(np.float32)
    vegetation_tau[terrain | building] = 0.0
    return VoxelScene(
        terrain=terrain,
        building=building,
        vegetation_tau=vegetation_tau,
        dx_m=float(grid["grid_resolution_m"]),
        dy_m=float(grid["grid_resolution_m"]),
        dz_m=dz,
        ground_top_index=ground_top,
        receiver_top_index=receiver_top,
        name="phoenix_lidar_optical_reference",
    )


def _core_mask(
    grid: dict[str, np.ndarray | float],
    core_bounds: tuple[float, float, float, float],
) -> np.ndarray:
    resolution = float(grid["grid_resolution_m"])
    height = np.asarray(grid["terrain"]).shape[0]
    width = np.asarray(grid["terrain"]).shape[1]
    x = float(grid["xmin"]) + (np.arange(width) + 0.5) * resolution
    y = float(grid["ymin"]) + (np.arange(height) + 0.5) * resolution
    return (
        (x[None, :] >= core_bounds[0])
        & (x[None, :] < core_bounds[2])
        & (y[:, None] >= core_bounds[1])
        & (y[:, None] < core_bounds[3])
    )


def recompute_lidar_reference(
    samples: pd.DataFrame,
    solar_records: pd.DataFrame,
    *,
    output_path: Path,
    cache_directory: Path | None = None,
    buffer_m: float = 240.0,
    grid_resolution_m: float = 2.0,
    vertical_resolution_m: float = 2.0,
    lai_support_resolution_m: float = 20.0,
    physics: OpticalParameters | None = None,
    progress=None,
) -> pd.DataFrame:
    """Recompute an optically consistent point-cloud shadow reference."""
    optical = physics or OpticalParameters(
        extinction_coefficient=0.5,
        clumping_index=0.9,
        crown_fraction=0.7,
        min_vegetation_height_m=1.0,
        min_lai=0.1,
        lai_is_area_mean=False,
    )
    if cache_directory is not None:
        cache_directory.mkdir(parents=True, exist_ok=True)
    rows = []
    sample_groups = list(samples.groupby("file", sort=True))
    for index, (file_name, sample_group) in enumerate(
        sample_groups,
        start=1,
    ):
        sample = sample_group.iloc[0]
        core_bounds = (
            float(sample["core_xmin"]),
            float(sample["core_ymin"]),
            float(sample["core_xmax"]),
            float(sample["core_ymax"]),
        )
        cache_path = (
            cache_directory / f"{Path(file_name).stem}_height_grids.npz"
            if cache_directory is not None
            else None
        )
        if cache_path is not None and cache_path.exists():
            with np.load(cache_path) as cached:
                grid = {name: cached[name] for name in cached.files}
        else:
            grid = build_lidar_height_grids(
                Path(sample["classified_laz_path"]),
                core_bounds=core_bounds,
                buffer_m=buffer_m,
                grid_resolution_m=grid_resolution_m,
            )
            if cache_path is not None:
                np.savez_compressed(cache_path, **grid)
        if "lidar_lai_local" not in grid:
            grid.update(
                build_lidar_optical_fields(
                    Path(sample["classified_laz_path"]),
                    grid=grid,
                    support_resolution_m=lai_support_resolution_m,
                )
            )
            if cache_path is not None:
                np.savez_compressed(cache_path, **grid)
        core = _core_mask(grid, core_bounds)
        cell_area = grid_resolution_m**2
        core_area = float(core.sum() * cell_area)
        building_height = np.asarray(grid["building_height"])
        vegetation_height = np.asarray(grid["vegetation_height"])
        building_plan = building_height > 0.0
        vegetation_plan = vegetation_height > 0.0
        tile_solar = solar_records.loc[solar_records["file"].eq(file_name)]
        directions = tuple(
            SolarDirection(
                azimuth_deg=float(solar.solar_azimuth),
                elevation_deg=float(solar.solar_elevation),
            )
            for solar in tile_solar.itertuples(index=False)
        )
        voxel = voxelize_lidar_reference(
            grid,
            vertical_resolution_m=vertical_resolution_m,
            physics=optical,
        )
        traced, interactions = trace_and_aggregate_directions_gpu(
            voxel,
            directions,
            aggregation_factor=1,
            return_interactions=True,
        )
        for solar, result, interaction in zip(
            tile_solar.itertuples(index=False),
            traced,
            interactions,
            strict=True,
        ):
            building_blocked = 1.0 - result.building_transmittance
            vegetation_blocked = 1.0 - result.vegetation_transmittance
            terrain_blocked = 1.0 - result.terrain_transmittance
            combined_blocked = 1.0 - result.combined_transmittance
            vegetation_geometric = result.vegetation_transmittance < 0.999999
            opaque_envelope = (
                (building_blocked > 0.5)
                | vegetation_geometric
                | (terrain_blocked > 0.5)
            )
            geometric_overlap = (
                (building_blocked > 0.5) & vegetation_geometric
            )

            def mean_value(values: np.ndarray) -> float:
                return float(np.asarray(values, dtype=float)[core].mean())

            maximum_height = max(
                float(building_height.max(initial=0.0)),
                float(vegetation_height.max(initial=0.0)),
            )
            maximum_shadow = maximum_height / math.tan(
                math.radians(float(solar.solar_elevation))
            )
            rows.append(
                {
                    "file": file_name,
                    "stratum": sample["stratum"],
                    "time": solar.time,
                    "lat": solar.lat,
                    "lon": solar.lon,
                    "solar_azimuth": solar.solar_azimuth,
                    "solar_elevation": solar.solar_elevation,
                    "status": "ok",
                    "plot_area_m2": core_area,
                    "building_plan_area_m2": mean_value(building_plan)
                    * core_area,
                    "vegetation_plan_area_m2": mean_value(vegetation_plan)
                    * core_area,
                    "building_shadow_area_m2": mean_value(building_blocked)
                    * core_area,
                    "vegetation_shadow_area_m2": mean_value(
                        vegetation_geometric
                    )
                    * core_area,
                    "total_shadow_area_m2": mean_value(opaque_envelope)
                    * core_area,
                    "overlap_shadow_area_m2": mean_value(
                        geometric_overlap
                    )
                    * core_area,
                    "building_shadow_frac": mean_value(building_blocked),
                    "building_geometric_shadow_frac": mean_value(
                        building_blocked
                    ),
                    "vegetation_shadow_frac": mean_value(
                        vegetation_geometric
                    ),
                    "total_shadow_frac": mean_value(opaque_envelope),
                    "overlap_shadow_frac": mean_value(geometric_overlap),
                    "vegetation_optical_blocked_frac": mean_value(
                        vegetation_blocked
                    ),
                    "terrain_shadow_frac": mean_value(terrain_blocked),
                    "total_optical_blocked_frac": mean_value(
                        combined_blocked
                    ),
                    "building_vegetation_optical_overlap_frac": mean_value(
                        interaction["building_vegetation_joint"]
                    ),
                    "sunlit_frac": 1.0 - mean_value(combined_blocked),
                    "building_plan_frac": mean_value(building_plan),
                    "vegetation_plan_frac": mean_value(vegetation_plan),
                    "lidar_lai_area_mean": mean_value(
                        np.asarray(grid["lidar_lai_area"])
                    ),
                    "lidar_lai_canopy_local_mean": (
                        float(
                            np.asarray(grid["lidar_lai_local"])[
                                core & vegetation_plan
                            ].mean()
                        )
                        if (core & vegetation_plan).any()
                        else 0.0
                    ),
                    "lidar_gap_fraction_mean": mean_value(
                        np.asarray(grid["lidar_gap_fraction"])
                    ),
                    "lidar_valid_pulses_mean": mean_value(
                        np.asarray(grid["lidar_valid_pulse_count"])
                    ),
                    "lidar_scan_zenith_deg": float(
                        grid["lidar_scan_zenith_deg"]
                    ),
                    "lidar_single_return_fraction": float(
                        grid["lidar_single_return_fraction"]
                    ),
                    "maximum_object_height_m": maximum_height,
                    "maximum_shadow_length_m": maximum_shadow,
                    "reference_edge_risk": maximum_shadow > buffer_m,
                    "point_cloud_buffer_m": buffer_m,
                    "point_cloud_grid_resolution_m": grid_resolution_m,
                    "point_cloud_vertical_resolution_m": (
                        vertical_resolution_m
                    ),
                    "lidar_lai_support_resolution_m": (
                        lai_support_resolution_m
                    ),
                    "lidar_extinction_coefficient": (
                        optical.extinction_coefficient
                    ),
                    "lidar_clumping_index": optical.clumping_index,
                    "lidar_crown_fraction": optical.crown_fraction,
                }
            )
        del voxel, traced, interactions
        if progress is not None:
            progress(index, len(sample_groups), file_name)
    result = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def _slice_scene(
    scene: CoarseScene,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    name: str,
) -> CoarseScene:
    return CoarseScene(
        **{
            field: getattr(scene, field)[y0:y1, x0:x1]
            for field in _SCENE_FIELDS
        },
        name=name,
    )


def _context_scene(
    bundle,
    core_bounds: tuple[float, float, float, float],
    *,
    halo_m: float,
) -> tuple[CoarseScene, float, float]:
    west, south, _, _ = bundle.bounds_projected
    coarse = float(bundle.metadata["resolution_m"])
    x0 = max(
        0,
        int(math.floor((core_bounds[0] - halo_m - west) / coarse)),
    )
    x1 = min(
        bundle.scene.shape[1],
        int(math.ceil((core_bounds[2] + halo_m - west) / coarse)),
    )
    y0 = max(
        0,
        int(math.floor((core_bounds[1] - halo_m - south) / coarse)),
    )
    y1 = min(
        bundle.scene.shape[0],
        int(math.ceil((core_bounds[3] + halo_m - south) / coarse)),
    )
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Sample core lies outside the model domain: {core_bounds}")
    return (
        _slice_scene(
            bundle.scene,
            y0,
            y1,
            x0,
            x1,
            name=f"phoenix_lidar_{y0}_{x0}",
        ),
        west + x0 * coarse,
        south + y0 * coarse,
    )


def run_matched_original_model(
    paired: pd.DataFrame,
    location_config: LocationConfig,
    *,
    resolutions_m: Iterable[float] = (5.0, 25.0, 50.0, 100.0),
    halo_m: float = 1500.0,
    vertical_resolution_m: float = 5.0,
    physics: OpticalParameters | None = None,
    random_seed: int = 20260607,
    progress=None,
) -> pd.DataFrame:
    """Run Bayer downscaling for the point-cloud plots and exact solar angles."""
    bundle = load_saved_city_bundle(location_config)
    optical = physics or OpticalParameters(
        extinction_coefficient=0.5,
        clumping_index=0.9,
        crown_fraction=0.7,
        min_vegetation_height_m=1.0,
        min_lai=0.1,
        lai_is_area_mean=True,
    )
    scales = tuple(float(value) for value in resolutions_m)
    rows: list[dict[str, float | str | pd.Timestamp]] = []
    groups = list(paired.groupby("file", sort=True))
    for tile_index, (file_name, tile) in enumerate(groups, start=1):
        first = tile.iloc[0]
        core_bounds = (
            float(first["core_xmin"]),
            float(first["core_ymin"]),
            float(first["core_xmax"]),
            float(first["core_ymax"]),
        )
        scene, context_west, context_south = _context_scene(
            bundle,
            core_bounds,
            halo_m=halo_m,
        )
        directions = tuple(
            SolarDirection(
                azimuth_deg=float(row.solar_azimuth),
                elevation_deg=float(row.solar_elevation),
            )
            for row in tile.itertuples(index=False)
        )
        local_height = max(
            float(scene.building_height_m.max(initial=0.0)),
            float(scene.vegetation_height_m.max(initial=0.0)),
        )
        local_relief = float(np.ptp(scene.terrain_height_m))
        for resolution in scales:
            grid = GridSpec(
                coarse_resolution_m=500.0,
                subcell_resolution_m=resolution,
                vertical_resolution_m=vertical_resolution_m,
                evaluation_resolution_m=resolution,
            )
            voxel = voxelize_scene(
                scene,
                grid,
                optical,
                building_method="bayer",
                vegetation_method="bayer",
                building_phase=(0, 0),
                vegetation_phase=(3, 5),
                rng=np.random.default_rng(random_seed),
            )
            results = trace_and_aggregate_directions_gpu(
                voxel,
                directions,
                aggregation_factor=1,
            )
            for source_row, result in zip(
                tile.itertuples(index=False),
                results,
            ):
                building = 1.0 - result.building_transmittance
                vegetation = 1.0 - result.vegetation_transmittance
                terrain = 1.0 - result.terrain_transmittance
                combined = 1.0 - result.combined_transmittance
                model_values = {
                    "model_building_blocked": rectangle_weighted_mean(
                        building,
                        grid_west=context_west,
                        grid_south=context_south,
                        resolution_m=resolution,
                        bounds=core_bounds,
                    ),
                    "model_vegetation_blocked": rectangle_weighted_mean(
                        vegetation,
                        grid_west=context_west,
                        grid_south=context_south,
                        resolution_m=resolution,
                        bounds=core_bounds,
                    ),
                    "model_terrain_blocked": rectangle_weighted_mean(
                        terrain,
                        grid_west=context_west,
                        grid_south=context_south,
                        resolution_m=resolution,
                        bounds=core_bounds,
                    ),
                    "model_combined_blocked": rectangle_weighted_mean(
                        combined,
                        grid_west=context_west,
                        grid_south=context_south,
                        resolution_m=resolution,
                        bounds=core_bounds,
                    ),
                }
                maximum_shadow_m = (
                    local_height + local_relief
                ) / math.tan(math.radians(float(source_row.solar_elevation)))
                rows.append(
                    {
                        "file": file_name,
                        "time": source_row.time,
                        "resolution_m": resolution,
                        "model_context_halo_m": halo_m,
                        "model_local_height_m": local_height,
                        "model_local_relief_m": local_relief,
                        "model_maximum_shadow_m": maximum_shadow_m,
                        "lidar_buffer_edge_risk": maximum_shadow_m > 100.0,
                        **model_values,
                    }
                )
            del voxel, results
        if progress is not None:
            progress(tile_index, len(groups), file_name)
    predictions = pd.DataFrame(rows)
    output = paired.merge(
        predictions,
        on=["file", "time"],
        how="inner",
        validate="one_to_many",
    )
    optical_reference = (
        "total_optical_blocked_frac"
        if "total_optical_blocked_frac" in output
        else "total_shadow_frac"
    )
    output["combined_within_lidar_envelope"] = (
        output["model_combined_blocked"]
        >= output["building_shadow_frac"]
    ) & (
        output["model_combined_blocked"]
        <= output["total_shadow_frac"]
    )
    output["combined_envelope_distance"] = np.where(
        output["model_combined_blocked"]
        < output["building_shadow_frac"],
        output["building_shadow_frac"]
        - output["model_combined_blocked"],
        np.where(
            output["model_combined_blocked"]
            > output["total_shadow_frac"],
            output["model_combined_blocked"]
            - output["total_shadow_frac"],
            0.0,
        ),
    )
    output["combined_optical_error"] = (
        output["model_combined_blocked"] - output[optical_reference]
    )
    if "vegetation_optical_blocked_frac" in output:
        output["vegetation_optical_error"] = (
            output["model_vegetation_blocked"]
            - output["vegetation_optical_blocked_frac"]
        )
    return output


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not valid.any():
        return float("nan")
    return float(np.average(values[valid], weights=weights[valid]))


def weighted_validation_metrics(
    frame: pd.DataFrame,
    *,
    reference: str,
    estimate: str,
    weight: str = "sampling_weight",
) -> dict[str, float | int]:
    data = frame[[reference, estimate, weight]].dropna()
    x = data[reference].to_numpy(dtype=float)
    y = data[estimate].to_numpy(dtype=float)
    w = data[weight].to_numpy(dtype=float)
    w = w / w.sum()
    x_mean = float(np.sum(w * x))
    y_mean = float(np.sum(w * y))
    error = y - x
    x_var = float(np.sum(w * (x - x_mean) ** 2))
    y_var = float(np.sum(w * (y - y_mean) ** 2))
    covariance = float(np.sum(w * (x - x_mean) * (y - y_mean)))
    correlation = (
        covariance / math.sqrt(x_var * y_var)
        if x_var > 0.0 and y_var > 0.0
        else float("nan")
    )
    ccc_denominator = x_var + y_var + (x_mean - y_mean) ** 2
    ccc = (
        2.0 * covariance / ccc_denominator
        if ccc_denominator > 0.0
        else float("nan")
    )
    slope = covariance / x_var if x_var > 0.0 else float("nan")
    intercept = y_mean - slope * x_mean
    return {
        "n_observations": int(len(data)),
        "n_tiles": int(frame["file"].nunique()),
        "reference_mean": x_mean,
        "estimate_mean": y_mean,
        "bias": float(np.sum(w * error)),
        "mae": float(np.sum(w * np.abs(error))),
        "rmse": float(math.sqrt(np.sum(w * error**2))),
        "pearson_r": correlation,
        "r_squared": correlation**2,
        "lin_ccc": ccc,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def _analysis_subsets(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    complete = frame.loc[frame["city_coverage"] >= 0.95]
    return {
        "primary_complete_high_sun": complete.loc[
            complete["solar_elevation"] >= 35.0
        ],
        "complete_all_sun": complete,
        "coverage80_high_sun": frame.loc[
            (frame["city_coverage"] >= 0.80)
            & (frame["solar_elevation"] >= 35.0)
        ],
        "complete_very_high_sun": complete.loc[
            complete["solar_elevation"] >= 50.0
        ],
    }


def validation_metric_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset_name, subset in _analysis_subsets(frame).items():
        for resolution, scale in subset.groupby("resolution_m"):
            building = weighted_validation_metrics(
                scale,
                reference="building_shadow_frac",
                estimate="model_building_blocked",
            )
            rows.append(
                {
                    "subset": subset_name,
                    "endpoint": "building_shadow_primary",
                    "resolution_m": float(resolution),
                    **building,
                }
            )
            if "vegetation_optical_blocked_frac" in scale:
                vegetation = weighted_validation_metrics(
                    scale,
                    reference="vegetation_optical_blocked_frac",
                    estimate="model_vegetation_blocked",
                )
                rows.append(
                    {
                        "subset": subset_name,
                        "endpoint": "vegetation_optical_primary",
                        "resolution_m": float(resolution),
                        **vegetation,
                    }
                )
            optical_reference = (
                "total_optical_blocked_frac"
                if "total_optical_blocked_frac" in scale
                else "total_shadow_frac"
            )
            optical_total = weighted_validation_metrics(
                scale,
                reference=optical_reference,
                estimate="model_combined_blocked",
            )
            rows.append(
                {
                    "subset": subset_name,
                    "endpoint": "combined_optical_primary",
                    "resolution_m": float(resolution),
                    **optical_total,
                }
            )
            total = weighted_validation_metrics(
                scale,
                reference="total_shadow_frac",
                estimate="model_combined_blocked",
            )
            rows.append(
                {
                    "subset": subset_name,
                    "endpoint": "combined_vs_opaque_upper_bound",
                    "resolution_m": float(resolution),
                    **total,
                }
            )
    return pd.DataFrame(rows)


def dose_summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    complete = frame.loc[frame["city_coverage"] >= 0.95]
    schemes = {
        "high_sun_equal_time": complete.loc[
            complete["solar_elevation"] >= 35.0
        ],
        "all_sun_equal_time": complete,
        "all_sun_horizontal_irradiance_proxy": complete,
    }
    for scheme, analysis in schemes.items():
        for resolution, scale in analysis.groupby("resolution_m"):
            weights = scale["sampling_weight"].to_numpy(float)
            if scheme == "all_sun_horizontal_irradiance_proxy":
                weights = weights * np.sin(
                    np.deg2rad(scale["solar_elevation"].to_numpy(float))
                )
            rows.append(
                {
                    "weighting_scheme": scheme,
                    "resolution_m": float(resolution),
                    "lidar_building_dose": _weighted_mean(
                        scale["building_shadow_frac"].to_numpy(float),
                        weights,
                    ),
                    "model_building_dose": _weighted_mean(
                        scale["model_building_blocked"].to_numpy(float),
                        weights,
                    ),
                    "lidar_vegetation_optical_dose": _weighted_mean(
                        scale.get(
                            "vegetation_optical_blocked_frac",
                            scale["vegetation_shadow_frac"],
                        ).to_numpy(float),
                        weights,
                    ),
                    "model_vegetation_dose": _weighted_mean(
                        scale["model_vegetation_blocked"].to_numpy(float),
                        weights,
                    ),
                    "lidar_total_optical_dose": _weighted_mean(
                        scale.get(
                            "total_optical_blocked_frac",
                            scale["total_shadow_frac"],
                        ).to_numpy(float),
                        weights,
                    ),
                    "lidar_total_opaque_dose": _weighted_mean(
                        scale["total_shadow_frac"].to_numpy(float),
                        weights,
                    ),
                    "model_combined_dose": _weighted_mean(
                        scale["model_combined_blocked"].to_numpy(float),
                        weights,
                    ),
                    "combined_inside_lidar_envelope_pct": (
                        _weighted_mean(
                            scale[
                                "combined_within_lidar_envelope"
                            ].to_numpy(float),
                            weights,
                        )
                        * 100.0
                    ),
                    "combined_envelope_mae": _weighted_mean(
                        scale[
                            "combined_envelope_distance"
                        ].to_numpy(float),
                        weights,
                    ),
                }
            )
    return pd.DataFrame(rows)


def stratified_tile_bootstrap(
    frame: pd.DataFrame,
    *,
    reference: str,
    estimate: str,
    repetitions: int = 1000,
    random_seed: int = 20260607,
) -> pd.DataFrame:
    """Bootstrap complete tile clusters within each morphology stratum."""
    rng = np.random.default_rng(random_seed)
    tiles = frame[["file", "stratum"]].drop_duplicates()
    strata = {
        stratum: group["file"].to_numpy()
        for stratum, group in tiles.groupby("stratum")
    }
    rows = []
    for repetition in range(repetitions):
        parts = []
        for files in strata.values():
            selected = rng.choice(files, size=len(files), replace=True)
            for draw_id, file_name in enumerate(selected):
                part = frame.loc[frame["file"].eq(file_name)].copy()
                part["_draw_id"] = f"{file_name}_{draw_id}"
                parts.append(part)
        replicate = pd.concat(parts, ignore_index=True)
        metrics = weighted_validation_metrics(
            replicate,
            reference=reference,
            estimate=estimate,
        )
        rows.append({"repetition": repetition, **metrics})
    return pd.DataFrame(rows)


def save_validation_outputs(
    output_directory: Path,
    *,
    samples: pd.DataFrame,
    paired: pd.DataFrame,
    audit: dict[str, int | float | str],
    bootstrap_repetitions: int = 1000,
) -> dict[str, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    metrics = validation_metric_table(paired)
    doses = dose_summary_table(paired)
    primary_25m = _analysis_subsets(paired)[
        "primary_complete_high_sun"
    ].loc[lambda data: data["resolution_m"].eq(25.0)]
    bootstrap = stratified_tile_bootstrap(
        primary_25m,
        reference="building_shadow_frac",
        estimate="model_building_blocked",
        repetitions=bootstrap_repetitions,
    )
    total_reference = (
        "total_optical_blocked_frac"
        if "total_optical_blocked_frac" in primary_25m
        else "total_shadow_frac"
    )
    total_bootstrap = stratified_tile_bootstrap(
        primary_25m,
        reference=total_reference,
        estimate="model_combined_blocked",
        repetitions=bootstrap_repetitions,
    )
    confidence = (
        bootstrap[
            ["bias", "mae", "rmse", "pearson_r", "lin_ccc"]
        ]
        .quantile([0.025, 0.5, 0.975])
        .rename_axis("quantile")
        .reset_index()
    )
    total_confidence = (
        total_bootstrap[
            ["bias", "mae", "rmse", "pearson_r", "lin_ccc"]
        ]
        .quantile([0.025, 0.5, 0.975])
        .rename_axis("quantile")
        .reset_index()
    )
    paths = {
        "sample_audit": output_directory / "sample_audit.csv",
        "paired_predictions": (
            output_directory / "phoenix_lidar_paired_predictions.csv"
        ),
        "metrics": output_directory / "validation_metrics.csv",
        "dose_summary": output_directory / "dose_summary.csv",
        "bootstrap": output_directory / "bootstrap_primary_25m.csv",
        "bootstrap_ci": output_directory / "bootstrap_primary_25m_ci.csv",
        "bootstrap_total": (
            output_directory / "bootstrap_total_optical_25m.csv"
        ),
        "bootstrap_total_ci": (
            output_directory / "bootstrap_total_optical_25m_ci.csv"
        ),
        "audit_json": output_directory / "validation_audit.json",
    }
    samples.to_csv(paths["sample_audit"], index=False)
    paired.to_csv(paths["paired_predictions"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    doses.to_csv(paths["dose_summary"], index=False)
    bootstrap.to_csv(paths["bootstrap"], index=False)
    confidence.to_csv(paths["bootstrap_ci"], index=False)
    total_bootstrap.to_csv(paths["bootstrap_total"], index=False)
    total_confidence.to_csv(paths["bootstrap_total_ci"], index=False)
    paths["audit_json"].write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return paths


def load_cached_validation(
    output_directory: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    paired = pd.read_csv(
        output_directory / "phoenix_lidar_paired_predictions.csv",
        parse_dates=["time"],
    )
    metrics = pd.read_csv(output_directory / "validation_metrics.csv")
    doses = pd.read_csv(output_directory / "dose_summary.csv")
    audit = json.loads(
        (output_directory / "validation_audit.json").read_text(
            encoding="utf-8"
        )
    )
    return paired, metrics, doses, audit
