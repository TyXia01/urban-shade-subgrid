from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .io import save_scene_npz
from .types import CoarseScene


@dataclass(frozen=True)
class LocationPaths:
    city_shapefile: Path
    lai_monthly_template: str
    lai_annual: Path
    vegetation_height: Path
    building_height: Path
    ghsl_built_surface: Path
    era5_ssrd: Path
    fdir_csv: Path
    dem: Path

    def required_paths(self, month: int) -> dict[str, Path]:
        return {
            "city_shapefile": self.city_shapefile,
            "lai_monthly": Path(
                self.lai_monthly_template.format(month=int(month))
            ),
            "lai_annual": self.lai_annual,
            "vegetation_height": self.vegetation_height,
            "building_height": self.building_height,
            "ghsl_built_surface": self.ghsl_built_surface,
            "era5_ssrd": self.era5_ssrd,
            "fdir_csv": self.fdir_csv,
            "dem": self.dem,
        }


@dataclass(frozen=True)
class LocationConfig:
    name: str
    slug: str
    city_id_field: str
    city_id: int
    projected_crs: str
    target_resolution_m: float
    buffer_m: float
    tile_size_m: float
    tile_strategy: str
    year: int
    lai_month: int
    lai_default_when_vh_strong: float
    lai_fallback_height_m: float
    output_directory: Path
    paths: LocationPaths
    raw: dict[str, Any]
    source_path: Path


@dataclass(frozen=True)
class SceneBundle:
    scene: CoarseScene
    valid_mask: np.ndarray
    transform: Any
    crs: str
    bounds_projected: tuple[float, float, float, float]
    bounds_lonlat: tuple[float, float, float, float]
    city_id: int
    city_name: str
    metadata: dict[str, Any]


def load_location_config(path: str | Path) -> LocationConfig:
    source = Path(path).resolve()
    with source.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    location = raw["location"]
    data = raw["data"]
    time = raw.get("time", {})
    model = raw.get("model", {})
    output = Path(raw.get("output", {}).get("directory", "results/location"))
    if not output.is_absolute():
        output = source.parent.parent / output
    return LocationConfig(
        name=str(location["name"]),
        slug=str(location.get("slug", str(location["name"]).lower())),
        city_id_field=str(location.get("city_id_field", "CityID3280")),
        city_id=int(location["city_id"]),
        projected_crs=str(location.get("projected_crs", "EPSG:28992")),
        target_resolution_m=float(
            location.get("target_resolution_m", 500.0)
        ),
        buffer_m=float(location.get("buffer_m", 1000.0)),
        tile_size_m=float(location.get("tile_size_m", 2000.0)),
        tile_strategy=str(location.get("tile_strategy", "dense")),
        year=int(time.get("year", 2019)),
        lai_month=int(time.get("lai_month", 7)),
        lai_default_when_vh_strong=float(
            model.get("lai_default_when_vh_strong", 1.5)
        ),
        lai_fallback_height_m=float(
            model.get("lai_fallback_height_m", 3.0)
        ),
        output_directory=output.resolve(),
        paths=LocationPaths(
            city_shapefile=Path(location["city_shapefile"]),
            lai_monthly_template=str(data["lai_monthly_template"]),
            lai_annual=Path(data["lai_annual"]),
            vegetation_height=Path(data["vegetation_height"]),
            building_height=Path(data["building_height"]),
            ghsl_built_surface=Path(data["ghsl_built_surface"]),
            era5_ssrd=Path(data["era5_ssrd"]),
            fdir_csv=Path(data["fdir_csv"]),
            dem=Path(data["dem"]),
        ),
        raw=raw,
        source_path=source,
    )


def check_location_paths(config: LocationConfig) -> dict[str, bool]:
    return {
        name: path.exists()
        for name, path in config.paths.required_paths(config.lai_month).items()
    }


def _require_geo_packages():
    try:
        import geopandas as gpd
        import rasterio
        from rasterio import features
        from rasterio.enums import Resampling
        from rasterio.transform import from_origin
        from rasterio.warp import reproject, transform_bounds
    except ImportError as exc:
        raise ImportError(
            "Amsterdam data preparation requires geopandas and rasterio. "
            "In Jupyter, select the `cupy_env (Python 3.10.20)` kernel, "
            "or install the project's optional geo dependencies."
        ) from exc
    return gpd, rasterio, features, Resampling, from_origin, reproject, transform_bounds


def load_city_boundary(config: LocationConfig):
    gpd, _, _, _, _, _, _ = _require_geo_packages()
    query = f"{config.city_id_field} = {config.city_id}"
    city = gpd.read_file(config.paths.city_shapefile, where=query)
    if city.empty:
        # Some backends do not support a SQL where clause consistently.
        all_cities = gpd.read_file(config.paths.city_shapefile)
        city = all_cities.loc[
            all_cities[config.city_id_field].astype(str)
            == str(config.city_id)
        ]
    if len(city) != 1:
        raise ValueError(
            f"Expected one city for {config.city_id_field}={config.city_id}; "
            f"found {len(city)}."
        )
    if city.crs is None:
        city = city.set_crs("EPSG:4326")
    city_lonlat = city.to_crs("EPSG:4326")
    city_projected = city.to_crs(config.projected_crs)
    return city_lonlat.reset_index(drop=True), city_projected.reset_index(drop=True)


def _aligned_bounds(
    bounds: tuple[float, float, float, float],
    resolution: float,
    buffer_m: float,
) -> tuple[float, float, float, float]:
    left, bottom, right, top = bounds
    left = math.floor((left - buffer_m) / resolution) * resolution
    bottom = math.floor((bottom - buffer_m) / resolution) * resolution
    right = math.ceil((right + buffer_m) / resolution) * resolution
    top = math.ceil((top + buffer_m) / resolution) * resolution
    return left, bottom, right, top


def _target_grid(config: LocationConfig, city_projected):
    _, _, _, _, from_origin, _, _ = _require_geo_packages()
    bounds = _aligned_bounds(
        tuple(city_projected.total_bounds),
        config.target_resolution_m,
        config.buffer_m,
    )
    left, bottom, right, top = bounds
    width = int(round((right - left) / config.target_resolution_m))
    height = int(round((top - bottom) / config.target_resolution_m))
    transform = from_origin(
        left, top, config.target_resolution_m, config.target_resolution_m
    )
    return bounds, transform, height, width


def _reproject_band(
    source_path: Path,
    *,
    destination_shape: tuple[int, int],
    destination_transform,
    destination_crs: str,
    resampling,
    source_transform=None,
) -> np.ndarray:
    _, rasterio, _, _, _, reproject, _ = _require_geo_packages()
    output = np.zeros(destination_shape, dtype=np.float32)
    with rasterio.open(source_path) as source:
        source_nodata = source.nodata
        if source_nodata is None and np.issubdtype(
            np.dtype(source.dtypes[0]), np.floating
        ):
            source_nodata = np.nan
        reproject(
            source=rasterio.band(source, 1),
            destination=output,
            src_transform=source.transform if source_transform is None else source_transform,
            src_crs=source.crs,
            src_nodata=source_nodata,
            dst_transform=destination_transform,
            dst_crs=destination_crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return output


def _read_source_window(source, destination_bounds, destination_crs):
    """Read only the source pixels intersecting a projected target grid."""
    _, rasterio, _, _, _, _, _ = _require_geo_packages()
    try:
        from pyproj import Transformer
    except ImportError as exc:
        raise ImportError("Amsterdam preparation requires pyproj.") from exc
    transformer = Transformer.from_crs(
        destination_crs,
        source.crs,
        always_xy=True,
    )
    left, bottom, right, top = transformer.transform_bounds(
        *destination_bounds,
        densify_pts=21,
    )
    affine = source.transform
    if not np.isclose(affine.b, 0.0) or not np.isclose(affine.d, 0.0):
        raise ValueError("Rotated vegetation-height rasters are unsupported.")
    col0 = max(0, math.floor((left - affine.c) / affine.a))
    col1 = min(source.width, math.ceil((right - affine.c) / affine.a))
    row0 = max(0, math.floor((top - affine.f) / affine.e))
    row1 = min(source.height, math.ceil((bottom - affine.f) / affine.e))
    if col1 <= col0 or row1 <= row0:
        raise ValueError(f"Target bounds do not intersect {source.name}.")
    window = rasterio.windows.Window(
        col_off=col0,
        row_off=row0,
        width=col1 - col0,
        height=row1 - row0,
    )
    array = source.read(1, window=window, masked=True)
    return (
        np.nan_to_num(
            array.filled(0.0).astype(np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ),
        source.window_transform(window),
    )


def _transform_bounds(
    bounds: tuple[float, float, float, float],
    source_crs: str,
    destination_crs: str,
) -> tuple[float, float, float, float]:
    try:
        from pyproj import Transformer
    except ImportError as exc:
        raise ImportError("Coordinate conversion requires pyproj.") from exc
    transformer = Transformer.from_crs(
        source_crs,
        destination_crs,
        always_xy=True,
    )
    return tuple(transformer.transform_bounds(*bounds, densify_pts=21))


def prepare_location_scene(
    config: LocationConfig,
    *,
    save: bool = True,
) -> SceneBundle:
    """
    Prepare the full city at an exact projected 500 m grid.

    Raster rows are converted from north-to-south raster order into the
    project's south-to-north internal convention before creating CoarseScene.
    """
    (
        _,
        rasterio,
        features,
        Resampling,
        _,
        reproject,
        _,
    ) = _require_geo_packages()
    missing = [
        name for name, exists in check_location_paths(config).items() if not exists
    ]
    if missing:
        raise FileNotFoundError(f"Missing input paths: {missing}")

    city_lonlat, city_projected = load_city_boundary(config)
    bounds, transform, height, width = _target_grid(config, city_projected)
    shape = (height, width)

    city_mask_north_up = features.rasterize(
        [
            (geometry, 1)
            for geometry in city_projected.geometry
            if geometry is not None and not geometry.is_empty
        ],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    ).astype(bool)

    lai_path = Path(
        config.paths.lai_monthly_template.format(month=config.lai_month)
    )
    lai_north_up = _reproject_band(
        lai_path,
        destination_shape=shape,
        destination_transform=transform,
        destination_crs=config.projected_crs,
        resampling=Resampling.average,
    )
    annual_lai_north_up = _reproject_band(
        config.paths.lai_annual,
        destination_shape=shape,
        destination_transform=transform,
        destination_crs=config.projected_crs,
        resampling=Resampling.average,
    )
    building_height_north_up = _reproject_band(
        config.paths.building_height,
        destination_shape=shape,
        destination_transform=transform,
        destination_crs=config.projected_crs,
        resampling=Resampling.average,
    )
    ghsl_north_up = _reproject_band(
        config.paths.ghsl_built_surface,
        destination_shape=shape,
        destination_transform=transform,
        destination_crs=config.projected_crs,
        resampling=Resampling.average,
    )
    dem_north_up = _reproject_band(
        config.paths.dem,
        destination_shape=shape,
        destination_transform=transform,
        destination_crs=config.projected_crs,
        resampling=Resampling.bilinear,
    )

    # Derive canopy cover and conditional vegetation height from the 30 m VH.
    # The source is a global VRT, so only its Amsterdam window is read.
    with rasterio.open(config.paths.vegetation_height) as source:
        source_height, source_window_transform = _read_source_window(
            source,
            bounds,
            config.projected_crs,
        )
        canopy_source = (source_height > 1.0).astype(np.float32)
        positive_height = np.where(canopy_source > 0.0, source_height, 0.0)
        canopy_fraction_north_up = np.zeros(shape, dtype=np.float32)
        height_area_sum_north_up = np.zeros(shape, dtype=np.float32)
        reproject(
            source=canopy_source,
            destination=canopy_fraction_north_up,
            src_transform=source_window_transform,
            src_crs=source.crs,
            src_nodata=None,
            dst_transform=transform,
            dst_crs=config.projected_crs,
            dst_nodata=0.0,
            resampling=Resampling.average,
        )
        reproject(
            source=positive_height,
            destination=height_area_sum_north_up,
            src_transform=source_window_transform,
            src_crs=source.crs,
            src_nodata=None,
            dst_transform=transform,
            dst_crs=config.projected_crs,
            dst_nodata=0.0,
            resampling=Resampling.average,
        )
    vegetation_height_north_up = np.divide(
        height_area_sum_north_up,
        canopy_fraction_north_up,
        out=np.zeros_like(height_area_sum_north_up),
        where=canopy_fraction_north_up > 1e-6,
    )

    monthly_lai_valid = np.isfinite(lai_north_up)
    annual_lai_fill = ~monthly_lai_valid & np.isfinite(annual_lai_north_up)
    lai_north_up = np.where(
        monthly_lai_valid,
        lai_north_up,
        annual_lai_north_up,
    )
    vh_lai_fallback = (
        vegetation_height_north_up > config.lai_fallback_height_m
    ) & (
        ~np.isfinite(lai_north_up) | (lai_north_up < 0.1)
    )
    lai_north_up = np.where(
        vh_lai_fallback,
        config.lai_default_when_vh_strong,
        lai_north_up,
    )

    built_fraction_north_up = np.clip(
        np.nan_to_num(ghsl_north_up, nan=0.0) / 10000.0,
        0.0,
        1.0,
    )
    building_height_north_up = np.clip(
        np.nan_to_num(building_height_north_up, nan=0.0), 0.0, 500.0
    )
    canopy_fraction_north_up = np.clip(
        np.nan_to_num(canopy_fraction_north_up, nan=0.0), 0.0, 1.0
    )
    vegetation_height_north_up = np.clip(
        np.nan_to_num(vegetation_height_north_up, nan=0.0), 0.0, 60.0
    )
    lai_north_up = np.clip(np.nan_to_num(lai_north_up, nan=0.0), 0.0, 10.0)

    if np.isfinite(dem_north_up[city_mask_north_up]).any():
        dem_fill = float(np.nanmedian(dem_north_up[city_mask_north_up]))
    else:
        dem_fill = 0.0
    dem_north_up = np.where(np.isfinite(dem_north_up), dem_north_up, dem_fill)

    for array in (
        built_fraction_north_up,
        building_height_north_up,
        canopy_fraction_north_up,
        vegetation_height_north_up,
        lai_north_up,
    ):
        array[~city_mask_north_up] = 0.0
    dem_north_up[~city_mask_north_up] = dem_fill

    # Convert north-up raster order to south-up model order.
    scene = CoarseScene(
        built_fraction=np.flipud(built_fraction_north_up),
        building_height_m=np.flipud(building_height_north_up),
        canopy_fraction=np.flipud(canopy_fraction_north_up),
        vegetation_height_m=np.flipud(vegetation_height_north_up),
        lai=np.flipud(lai_north_up),
        terrain_height_m=np.flipud(dem_north_up),
        name=f"{config.name}_{config.year}_month{config.lai_month:02d}",
    )
    valid_mask = np.flipud(city_mask_north_up)
    bounds_lonlat = _transform_bounds(
        bounds,
        config.projected_crs,
        "EPSG:4326",
    )
    metadata = {
        "city_name": config.name,
        "city_id_field": config.city_id_field,
        "city_id": config.city_id,
        "year": config.year,
        "lai_month": config.lai_month,
        "lai_default_when_vh_strong": config.lai_default_when_vh_strong,
        "lai_fallback_height_m": config.lai_fallback_height_m,
        "monthly_lai_valid_cells": int(
            (monthly_lai_valid & city_mask_north_up).sum()
        ),
        "annual_lai_fill_cells": int(
            (annual_lai_fill & city_mask_north_up).sum()
        ),
        "vh_lai_fallback_cells": int(
            (vh_lai_fallback & city_mask_north_up).sum()
        ),
        "projected_crs": config.projected_crs,
        "resolution_m": config.target_resolution_m,
        "shape": list(scene.shape),
        "bounds_projected": list(bounds),
        "bounds_lonlat": list(bounds_lonlat),
        "city_boundary_lonlat": city_lonlat.total_bounds.tolist(),
        "valid_cells": int(valid_mask.sum()),
        "input_paths": {
            name: str(path)
            for name, path in config.paths.required_paths(
                config.lai_month
            ).items()
        },
    }
    bundle = SceneBundle(
        scene=scene,
        valid_mask=valid_mask,
        transform=transform,
        crs=config.projected_crs,
        bounds_projected=tuple(bounds),
        bounds_lonlat=tuple(bounds_lonlat),
        city_id=config.city_id,
        city_name=config.name,
        metadata=metadata,
    )
    if save:
        config.output_directory.mkdir(parents=True, exist_ok=True)
        save_scene_npz(
            scene,
            config.output_directory / f"{config.slug}_full_500m_scene.npz",
        )
        np.save(
            config.output_directory / f"{config.slug}_full_valid_mask.npy",
            valid_mask,
        )
        (
            config.output_directory / f"{config.slug}_full_metadata.json"
        ).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return bundle


def select_location_tile(
    bundle: SceneBundle,
    *,
    tile_size_m: float,
    resolution_m: float,
    strategy: str = "dense",
    save_directory: str | Path | None = None,
) -> SceneBundle:
    from scipy.ndimage import uniform_filter

    cells_float = tile_size_m / resolution_m
    cells = int(round(cells_float))
    if not np.isclose(cells_float, cells) or cells < 1:
        raise ValueError("tile_size_m/resolution_m must be a positive integer.")
    if cells > bundle.scene.shape[0] or cells > bundle.scene.shape[1]:
        raise ValueError("Requested tile is larger than the city grid.")

    if strategy == "dense":
        height_scale = np.nanpercentile(
            bundle.scene.building_height_m[bundle.valid_mask], 90
        )
        height_scale = max(float(height_scale), 1.0)
        score = bundle.scene.built_fraction * (
            1.0 + bundle.scene.building_height_m / height_scale
        )
    elif strategy == "green":
        score = bundle.scene.canopy_fraction * (
            1.0 + bundle.scene.vegetation_height_m / 20.0
        )
    elif strategy == "mixed":
        score = (
            bundle.scene.built_fraction
            * bundle.scene.canopy_fraction
            * (
                1.0
                + bundle.scene.building_height_m / 50.0
                + bundle.scene.vegetation_height_m / 20.0
            )
        )
    else:
        raise ValueError(f"Unknown tile strategy: {strategy!r}.")

    score = np.where(bundle.valid_mask, score, -1e6)
    local_score = uniform_filter(score, size=cells, mode="constant", cval=-1e6)
    local_valid = uniform_filter(
        bundle.valid_mask.astype(np.float32),
        size=cells,
        mode="constant",
        cval=0.0,
    )
    local_score = np.where(local_valid >= 0.75, local_score, -np.inf)
    center_y, center_x = np.unravel_index(
        int(np.nanargmax(local_score)), local_score.shape
    )
    y0 = int(np.clip(center_y - cells // 2, 0, bundle.scene.shape[0] - cells))
    x0 = int(np.clip(center_x - cells // 2, 0, bundle.scene.shape[1] - cells))
    y1, x1 = y0 + cells, x0 + cells

    fields = {
        name: getattr(bundle.scene, name)[y0:y1, x0:x1]
        for name in (
            "built_fraction",
            "building_height_m",
            "canopy_fraction",
            "vegetation_height_m",
            "lai",
            "terrain_height_m",
        )
    }
    tile_scene = CoarseScene(
        **fields,
        name=f"{bundle.city_name}_{strategy}_{int(tile_size_m)}m",
    )
    tile_mask = bundle.valid_mask[y0:y1, x0:x1]

    left, bottom, right, top = bundle.bounds_projected
    tile_left = left + x0 * resolution_m
    tile_right = tile_left + cells * resolution_m
    tile_bottom = bottom + y0 * resolution_m
    tile_top = tile_bottom + cells * resolution_m
    tile_bounds_projected = (
        tile_left,
        tile_bottom,
        tile_right,
        tile_top,
    )
    try:
        tile_bounds_lonlat = _transform_bounds(
            tile_bounds_projected,
            bundle.crs,
            "EPSG:4326",
        )
    except ImportError:
        tile_bounds_lonlat = bundle.bounds_lonlat
    metadata = dict(bundle.metadata)
    metadata.update(
        {
            "tile_strategy": strategy,
            "tile_size_m": tile_size_m,
            "tile_indices_internal": [y0, y1, x0, x1],
            "tile_bounds_projected": [
                tile_left,
                tile_bottom,
                tile_right,
                tile_top,
            ],
            "tile_bounds_lonlat": list(tile_bounds_lonlat),
            "tile_valid_fraction": float(tile_mask.mean()),
            "tile_built_fraction_mean": float(
                tile_scene.built_fraction[tile_mask].mean()
            ),
            "tile_building_height_mean_m": float(
                tile_scene.building_height_m[tile_mask].mean()
            ),
            "tile_canopy_fraction_mean": float(
                tile_scene.canopy_fraction[tile_mask].mean()
            ),
        }
    )
    tile_bundle = SceneBundle(
        scene=tile_scene,
        valid_mask=tile_mask,
        transform=None,
        crs=bundle.crs,
        bounds_projected=tile_bounds_projected,
        bounds_lonlat=tile_bounds_lonlat,
        city_id=bundle.city_id,
        city_name=bundle.city_name,
        metadata=metadata,
    )
    if save_directory is not None:
        output = Path(save_directory)
        output.mkdir(parents=True, exist_ok=True)
        save_scene_npz(
            tile_scene,
            output / f"amsterdam_{strategy}_{int(tile_size_m)}m_scene.npz",
        )
        np.save(
            output / f"amsterdam_{strategy}_{int(tile_size_m)}m_mask.npy",
            tile_mask,
        )
        (
            output / f"amsterdam_{strategy}_{int(tile_size_m)}m_metadata.json"
        ).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return tile_bundle


def city_evaluation_fraction(
    config: LocationConfig,
    bundle: SceneBundle,
    *,
    evaluation_resolution_m: float,
    subcell_resolution_m: float,
) -> np.ndarray:
    """Rasterize the city boundary at subcell scale and aggregate to output."""
    _, _, features, _, from_origin, _, _ = _require_geo_packages()
    ratio_float = evaluation_resolution_m / subcell_resolution_m
    ratio = int(round(ratio_float))
    if not np.isclose(ratio_float, ratio) or ratio < 1:
        raise ValueError(
            "evaluation_resolution_m/subcell_resolution_m "
            "must be a positive integer."
        )
    left, bottom, right, top = bundle.bounds_projected
    width = int(round((right - left) / subcell_resolution_m))
    height = int(round((top - bottom) / subcell_resolution_m))
    transform = from_origin(
        left,
        top,
        subcell_resolution_m,
        subcell_resolution_m,
    )
    _, city_projected = load_city_boundary(config)
    mask_north_up = features.rasterize(
        [
            (geometry, 1)
            for geometry in city_projected.geometry
            if geometry is not None and not geometry.is_empty
        ],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8,
    )
    mask_south_up = np.flipud(mask_north_up).astype(np.float32)
    if height % ratio or width % ratio:
        raise ValueError("City subcell mask cannot be aggregated exactly.")
    return mask_south_up.reshape(
        height // ratio,
        ratio,
        width // ratio,
        ratio,
    ).mean(axis=(1, 3))
