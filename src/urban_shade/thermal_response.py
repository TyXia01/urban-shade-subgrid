from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .cartography import aggregate_period_blocking
from .io import load_scene_npz
from .location import (
    LocationConfig,
    load_city_boundary,
    load_location_config,
)
from .meta import random_effects_hartung_knapp


DATE_RE = re.compile(r"(20\d{2})[_-]?(\d{2})[_-]?(\d{2})")
CITY_CONFIG_NAMES = (
    "phoenix.yaml",
    "paris.yaml",
    "new_delhi.yaml",
    "madrid.yaml",
)
PIXEL_AREA_M2 = 500.0**2


def _building_geometry_proxies(
    built_fraction: np.ndarray,
    building_height_m: np.ndarray,
) -> dict[str, np.ndarray]:
    fraction = np.clip(
        np.asarray(built_fraction, dtype=float),
        0.0,
        1.0,
    )
    height = np.maximum(
        np.asarray(building_height_m, dtype=float),
        0.0,
    )
    footprint_area = fraction * PIXEL_AREA_M2
    volume = footprint_area * height
    equivalent_perimeter = 4.0 * np.sqrt(footprint_area)
    envelope_surface = footprint_area + equivalent_perimeter * height
    return {
        "building_volume_density": volume / PIXEL_AREA_M2,
        "building_surface_density": envelope_surface / PIXEL_AREA_M2,
    }


@dataclass(frozen=True)
class ThermalConfig:
    year: int
    city_config_paths: tuple[Path, ...]
    lst_t2m_directory: Path
    lst_t2m_pattern: str
    era5_city_daily_csv: Path
    wind_city_daily_csv: Path
    precipitation_city_daily_csv: Path
    gdal_bin: Path
    daily_shade_directory: Path
    daily_shade_file_pattern: str
    module_a_source_directory: Path
    module_a_python: Path
    daily_shade_voxel_dxy_m: float
    daily_shade_voxel_dz_m: float
    daily_shade_output_resolution_deg: float
    minimum_incoming_energy_j_m2_day: float
    incoming_energy_median_fraction: float
    incoming_energy_sensitivity_fractions: tuple[float, ...]
    maximum_shade_match_distance_deg: float
    minimum_city_fraction: float
    local_daylight_hours: tuple[int, ...]
    local_utc_offsets: dict[str, float]
    hot_day_quantile: float
    minimum_lst_days_annual: int
    minimum_lst_days_hot: int
    spatial_block_pixels: int
    spline_df: int
    output_directory: Path
    analysis_python: Path
    source_path: Path


def load_thermal_config(path: str | Path) -> ThermalConfig:
    source = Path(path).resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    project_root = source.parent.parent
    study = raw["study"]
    data = raw["data"]
    daily_shade = raw["daily_shade"]
    extraction = raw["extraction"]
    analysis = raw["analysis"]
    output = Path(raw["output"]["directory"])
    runtime = raw.get("runtime", {})
    if not output.is_absolute():
        output = project_root / output
    daily_shade_output = Path(daily_shade["output_directory"])
    if not daily_shade_output.is_absolute():
        daily_shade_output = project_root / daily_shade_output
    return ThermalConfig(
        year=int(study["year"]),
        city_config_paths=tuple(
            (source.parent / item).resolve()
            for item in study.get("city_configs", CITY_CONFIG_NAMES)
        ),
        lst_t2m_directory=Path(data["lst_t2m_directory"]),
        lst_t2m_pattern=str(data["lst_t2m_pattern"]),
        era5_city_daily_csv=Path(data["era5_city_daily_csv"]),
        wind_city_daily_csv=Path(data["wind_city_daily_csv"]),
        precipitation_city_daily_csv=Path(
            data["precipitation_city_daily_csv"]
        ),
        gdal_bin=Path(data["gdal_bin"]),
        daily_shade_directory=daily_shade_output.resolve(),
        daily_shade_file_pattern=str(daily_shade["file_pattern"]),
        module_a_source_directory=Path(
            daily_shade["module_a_source_directory"]
        ),
        module_a_python=Path(daily_shade["module_a_python"]),
        daily_shade_voxel_dxy_m=float(
            daily_shade.get("voxel_dxy_m", 30.0)
        ),
        daily_shade_voxel_dz_m=float(
            daily_shade.get("voxel_dz_m", 5.0)
        ),
        daily_shade_output_resolution_deg=float(
            daily_shade.get("output_resolution_deg", 0.0045)
        ),
        minimum_incoming_energy_j_m2_day=float(
            daily_shade.get(
                "minimum_incoming_energy_j_m2_day",
                0.0,
            )
        ),
        incoming_energy_median_fraction=float(
            daily_shade.get(
                "incoming_energy_median_fraction",
                0.05,
            )
        ),
        incoming_energy_sensitivity_fractions=tuple(
            float(value)
            for value in daily_shade.get(
                "incoming_energy_sensitivity_fractions",
                [0.02, 0.10],
            )
        ),
        maximum_shade_match_distance_deg=float(
            daily_shade.get("maximum_match_distance_deg", 0.0046)
        ),
        minimum_city_fraction=float(
            extraction.get("minimum_city_fraction", 0.05)
        ),
        local_daylight_hours=tuple(
            int(value)
            for value in extraction.get(
                "local_daylight_hours",
                range(10, 17),
            )
        ),
        local_utc_offsets={
            str(key): float(value)
            for key, value in extraction["local_utc_offsets"].items()
        },
        hot_day_quantile=float(
            analysis.get("hot_day_quantile", 0.9)
        ),
        minimum_lst_days_annual=int(
            analysis.get("minimum_lst_days_annual", 60)
        ),
        minimum_lst_days_hot=int(
            analysis.get("minimum_lst_days_hot", 10)
        ),
        spatial_block_pixels=int(
            analysis.get("spatial_block_pixels", 4)
        ),
        spline_df=int(analysis.get("spline_df", 4)),
        output_directory=output.resolve(),
        analysis_python=Path(
            runtime.get("analysis_python", "python")
        ),
        source_path=source,
    )


def daily_shade_path(
    config: ThermalConfig,
    city: LocationConfig,
) -> Path:
    return config.daily_shade_directory / config.daily_shade_file_pattern.format(
        city_id=city.city_id,
        year=config.year,
    )


def configured_cities(
    config: ThermalConfig,
    *,
    require_daily_shade: bool = False,
) -> list[LocationConfig]:
    cities = [
        load_location_config(path)
        for path in config.city_config_paths
    ]
    if not require_daily_shade:
        return cities
    available = [
        city
        for city in cities
        if daily_shade_path(config, city).exists()
    ]
    if len(available) < 2:
        raise ValueError(
            "At least two configured cities need completed 2019 daily "
            "Module A shade files."
        )
    return available


def _read_daily_shade_netcdf(
    config: ThermalConfig,
    city: LocationConfig,
    *,
    arrays: bool = True,
) -> dict[str, Any]:
    import shutil
    from netCDF4 import Dataset

    source_path = daily_shade_path(config, city)
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    with tempfile.TemporaryDirectory(prefix="daily_shade_nc_") as temporary:
        local_path = Path(temporary) / source_path.name
        shutil.copyfile(source_path, local_path)
        with Dataset(local_path) as source:
            result: dict[str, Any] = {
                "path": source_path,
                "n_days": int(len(source.dimensions["time"])),
                "n_points": int(len(source.dimensions["point"])),
                "city_id": int(str(getattr(source, "city_id", city.city_id))),
                "year": int(getattr(source, "year", config.year)),
                "voxel_size_xy_m": float(
                    getattr(source, "voxel_size_xy_m", np.nan)
                ),
                "voxel_size_z_m": float(
                    getattr(source, "voxel_size_z_m", np.nan)
                ),
                "input_vh_path": str(
                    getattr(source, "input_vh_path", "")
                ),
                "variables": tuple(source.variables),
            }
            if arrays:
                required = (
                    "lat",
                    "lon",
                    "E_blocked_total",
                    "E_blocked_by_buildings",
                    "E_blocked_by_vegetation",
                    "E_blocked_overlap_geom",
                    "E_incoming_total",
                    "built_fraction",
                    "building_height_m",
                    "vegetation_height_m",
                    "leaf_area_index",
                    "terrain_elevation_m",
                )
                missing = [
                    name for name in required
                    if name not in source.variables
                ]
                if missing:
                    raise ValueError(
                        f"{source_path.name} lacks variables: {missing}"
                    )
                for name in required:
                    values = source.variables[name][:]
                    if np.ma.isMaskedArray(values):
                        values = values.filled(np.nan)
                    result[name] = np.asarray(values, dtype=np.float32)
    if result["year"] != config.year or result["n_days"] != 365:
        raise ValueError(
            f"{source_path.name} must contain 365 days for {config.year}."
        )
    if result["city_id"] != city.city_id:
        raise ValueError(
            f"City ID mismatch in {source_path.name}: "
            f"{result['city_id']} != {city.city_id}."
        )
    return result


def audit_daily_shade_sources(config: ThermalConfig) -> pd.DataFrame:
    failure_reasons: dict[int, str] = {}
    failure_log = config.daily_shade_directory / "_failures.csv"
    if failure_log.exists():
        failures = pd.read_csv(failure_log)
        for record in failures.itertuples(index=False):
            try:
                failure_reasons[int(record.city_id)] = str(record.error)
            except (TypeError, ValueError):
                continue
    rows = []
    for city in configured_cities(config):
        path = daily_shade_path(config, city)
        if not path.exists():
            rows.append(
                {
                    "city": city.name,
                    "city_id": city.city_id,
                    "status": "missing",
                    "days": 0,
                    "points": 0,
                    "voxel_xy_m": np.nan,
                    "voxel_z_m": np.nan,
                    "eth_canopy_height": False,
                    "reason": failure_reasons.get(
                        city.city_id,
                        "daily shade file has not been generated",
                    ),
                    "path": str(path),
                }
            )
            continue
        metadata = _read_daily_shade_netcdf(
            config,
            city,
            arrays=False,
        )
        rows.append(
            {
                "city": city.name,
                "city_id": city.city_id,
                "status": "ready",
                "days": metadata["n_days"],
                "points": metadata["n_points"],
                "voxel_xy_m": metadata["voxel_size_xy_m"],
                "voxel_z_m": metadata["voxel_size_z_m"],
                "eth_canopy_height": (
                    "UrbanCanopyHeight_30m_2019"
                    in metadata["input_vh_path"]
                ),
                "reason": "complete",
                "path": str(path),
            }
        )
    audit = pd.DataFrame(rows)
    config.output_directory.mkdir(parents=True, exist_ok=True)
    audit.to_csv(
        config.output_directory / "daily_shade_source_audit.csv",
        index=False,
    )
    return audit


def _read_city_rows(
    path: Path,
    *,
    city_column: str,
    city_ids: set[int],
    usecols: list[str],
) -> pd.DataFrame:
    selected = []
    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        encoding="utf-8-sig",
        chunksize=200_000,
    ):
        city_values = pd.to_numeric(
            chunk[city_column],
            errors="coerce",
        )
        keep = city_values.isin(city_ids)
        if keep.any():
            frame = chunk.loc[keep].copy()
            frame[city_column] = city_values.loc[keep].astype(int)
            selected.append(frame)
    if not selected:
        raise ValueError(
            f"No requested city IDs were found in control file: {path}"
        )
    return pd.concat(selected, ignore_index=True)


def _normalise_daily_control_frame(
    frame: pd.DataFrame,
    *,
    city_column: str,
    value_column: str,
    output_column: str,
    year: int,
) -> pd.DataFrame:
    result = frame.copy()
    if {"Year", "Month", "Day"}.issubset(result.columns):
        date_parts = result[["Year", "Month", "Day"]].rename(
            columns={
                "Year": "year",
                "Month": "month",
                "Day": "day",
            }
        )
        result["date"] = pd.to_datetime(
            date_parts,
            errors="coerce",
        )
    elif "date" in result.columns:
        result["date"] = pd.to_datetime(
            result["date"],
            errors="coerce",
        )
    else:
        raise ValueError("Daily control data have no usable date fields.")
    result = result.rename(
        columns={
            city_column: "city_id",
            value_column: output_column,
        }
    )
    result["city_id"] = pd.to_numeric(
        result["city_id"],
        errors="coerce",
    ).astype("Int64")
    result[output_column] = pd.to_numeric(
        result[output_column],
        errors="coerce",
    )
    result = result[
        result["date"].dt.year.eq(int(year))
    ][["city_id", "date", output_column]].dropna(
        subset=["city_id", "date"]
    )
    result["city_id"] = result["city_id"].astype(int)
    duplicates = result.duplicated(["city_id", "date"], keep=False)
    if duplicates.any():
        duplicate_keys = (
            result.loc[duplicates, ["city_id", "date"]]
            .drop_duplicates()
            .head(5)
            .to_dict("records")
        )
        raise ValueError(
            "Control data contain duplicate city-date rows: "
            f"{duplicate_keys}"
        )
    return result.sort_values(["city_id", "date"]).reset_index(drop=True)


def load_daily_weather_controls(
    config: ThermalConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cities = [
        load_location_config(path)
        for path in config.city_config_paths
    ]
    city_ids = {city.city_id for city in cities}
    city_lookup = {
        city.city_id: (city.name, city.slug)
        for city in cities
    }

    era5_raw = _read_city_rows(
        config.era5_city_daily_csv,
        city_column="city_id",
        city_ids=city_ids,
        usecols=["city_id", "date", "TCC_mean", "SSRD_MJ"],
    )
    era5 = _normalise_daily_control_frame(
        era5_raw,
        city_column="city_id",
        value_column="SSRD_MJ",
        output_column="ssrd_mj_m2_day",
        year=config.year,
    )
    cloud = _normalise_daily_control_frame(
        era5_raw,
        city_column="city_id",
        value_column="TCC_mean",
        output_column="tcc_fraction",
        year=config.year,
    )
    weather = era5.merge(
        cloud,
        on=["city_id", "date"],
        how="outer",
        validate="one_to_one",
    )

    wind_raw = _read_city_rows(
        config.wind_city_daily_csv,
        city_column="CityID3280",
        city_ids=city_ids,
        usecols=[
            "CityID3280",
            "Year",
            "Month",
            "Day",
            "mean",
        ],
    )
    wind = _normalise_daily_control_frame(
        wind_raw,
        city_column="CityID3280",
        value_column="mean",
        output_column="wind_speed_m_s",
        year=config.year,
    )
    weather = weather.merge(
        wind,
        on=["city_id", "date"],
        how="outer",
        validate="one_to_one",
    )

    precipitation_raw = _read_city_rows(
        config.precipitation_city_daily_csv,
        city_column="CityID3280",
        city_ids=city_ids,
        usecols=[
            "CityID3280",
            "Year",
            "Month",
            "Day",
            "mean",
        ],
    )
    precipitation = _normalise_daily_control_frame(
        precipitation_raw,
        city_column="CityID3280",
        value_column="mean",
        output_column="precip_source_native",
        year=config.year,
    )
    weather = weather.merge(
        precipitation,
        on=["city_id", "date"],
        how="outer",
        validate="one_to_one",
    )

    weather["city"] = weather["city_id"].map(
        lambda value: city_lookup[int(value)][0]
    )
    weather["slug"] = weather["city_id"].map(
        lambda value: city_lookup[int(value)][1]
    )
    weather = weather.sort_values(["city_id", "date"]).reset_index(
        drop=True
    )

    source_metadata = {
        "ssrd_mj_m2_day": (
            config.era5_city_daily_csv,
            "MJ m-2 day-1",
        ),
        "tcc_fraction": (
            config.era5_city_daily_csv,
            "fraction (0-1)",
        ),
        "wind_speed_m_s": (
            config.wind_city_daily_csv,
            "m s-1",
        ),
        "precip_source_native": (
            config.precipitation_city_daily_csv,
            "source-native daily accumulation; z-scored in models",
        ),
    }
    expected_dates = pd.date_range(
        f"{config.year}-01-01",
        f"{config.year}-12-31",
        freq="D",
    )
    audit_rows = []
    for city in cities:
        city_frame = weather[weather["city_id"] == city.city_id]
        for variable, (path, unit) in source_metadata.items():
            values = city_frame[variable]
            available_dates = set(
                city_frame.loc[values.notna(), "date"]
            )
            audit_rows.append(
                {
                    "city": city.name,
                    "city_id": city.city_id,
                    "variable": variable,
                    "source_path": str(path),
                    "unit": unit,
                    "expected_days": len(expected_dates),
                    "available_days": int(values.notna().sum()),
                    "missing_days": int(
                        len(set(expected_dates) - available_dates)
                    ),
                    "duplicate_city_dates": 0,
                    "first_date": (
                        city_frame.loc[values.notna(), "date"].min()
                    ),
                    "last_date": (
                        city_frame.loc[values.notna(), "date"].max()
                    ),
                    "minimum": float(values.min()),
                    "mean": float(values.mean()),
                    "p95": float(values.quantile(0.95)),
                    "maximum": float(values.max()),
                    "complete": bool(
                        values.notna().sum() == len(expected_dates)
                    ),
                }
            )
    audit = pd.DataFrame(audit_rows)
    if not audit["complete"].all():
        incomplete = audit.loc[
            ~audit["complete"],
            ["city", "variable", "missing_days"],
        ]
        raise ValueError(
            "Weather-control coverage is incomplete:\n"
            + incomplete.to_string(index=False)
        )

    config.output_directory.mkdir(parents=True, exist_ok=True)
    weather.to_csv(
        config.output_directory / "city_daily_weather_controls_2019.csv",
        index=False,
    )
    audit.to_csv(
        config.output_directory / "weather_control_audit.csv",
        index=False,
    )
    return weather, audit


def _date_from_name(path: Path) -> pd.Timestamp:
    match = DATE_RE.search(path.stem)
    if match is None:
        raise ValueError(f"No YYYYMMDD date found in {path.name}.")
    return pd.Timestamp(
        year=int(match.group(1)),
        month=int(match.group(2)),
        day=int(match.group(3)),
    )


def discover_daily_files(
    directory: Path,
    pattern: str,
    year: int,
) -> pd.DataFrame:
    rows = [
        {"date": _date_from_name(path), "path": path}
        for path in directory.glob(pattern)
    ]
    table = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    expected = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    if len(table) != len(expected):
        raise ValueError(
            f"Expected {len(expected)} daily files in {directory}; "
            f"found {len(table)}."
        )
    if not table["date"].equals(pd.Series(expected, name="date")):
        missing = expected.difference(table["date"])
        duplicates = table.loc[
            table["date"].duplicated(keep=False),
            "date",
        ].tolist()
        raise ValueError(
            f"Daily file dates are incomplete or duplicated; "
            f"missing={missing.tolist()}, duplicates={duplicates}."
        )
    return table


def audit_thermal_sources(config: ThermalConfig) -> pd.DataFrame:
    import rasterio

    thermal = discover_daily_files(
        config.lst_t2m_directory,
        config.lst_t2m_pattern,
        config.year,
    )
    with rasterio.open(thermal.loc[0, "path"]) as source:
        raster_row = {
            "source": "LST",
            "files": len(thermal),
            "first_date": thermal["date"].min(),
            "last_date": thermal["date"].max(),
            "crs": str(source.crs),
            "spatial_resolution": (
                f"{source.res[0]:.9f} x {source.res[1]:.9f} degrees"
            ),
            "time_steps_per_file": 1,
            "variables": "Band 1 LST (C)",
        }
    audit = pd.DataFrame([raster_row])
    config.output_directory.mkdir(parents=True, exist_ok=True)
    audit.to_csv(config.output_directory / "source_audit.csv", index=False)
    return audit


def _gdal_executable(config: ThermalConfig, name: str) -> Path:
    executable = config.gdal_bin / f"{name}.exe"
    if not executable.exists():
        raise FileNotFoundError(f"Missing GDAL executable: {executable}")
    return executable


def _run_command(command: list[str]) -> None:
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n"
            f"{completed.stderr.strip()}"
        )


def _window_for_bounds(
    transform,
    width: int,
    height: int,
    bounds: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    west, south, east, north = map(float, bounds)
    column0 = max(0, int(math.floor((west - transform.c) / transform.a)))
    column1 = min(width, int(math.ceil((east - transform.c) / transform.a)))
    row0 = max(0, int(math.floor((north - transform.f) / transform.e)))
    row1 = min(height, int(math.ceil((south - transform.f) / transform.e)))
    return column0, row0, column1 - column0, row1 - row0


def _weighted_reproject(
    values_south_up: np.ndarray,
    weights_south_up: np.ndarray,
    bounds_projected: tuple[float, float, float, float],
    source_crs: str,
    destination_transform,
    destination_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    values = np.asarray(values_south_up, dtype=np.float32)
    weights = np.asarray(weights_south_up, dtype=np.float32)
    if values.shape != weights.shape:
        raise ValueError("values and weights must share a shape.")
    height, width = values.shape
    source_transform = from_bounds(
        *map(float, bounds_projected),
        width,
        height,
    )
    numerator = np.flipud(values * weights)
    denominator = np.flipud(weights)
    destination_numerator = np.zeros(destination_shape, dtype=np.float32)
    destination_denominator = np.zeros(destination_shape, dtype=np.float32)
    for source, destination in (
        (numerator, destination_numerator),
        (denominator, destination_denominator),
    ):
        reproject(
            source=source,
            destination=destination,
            src_transform=source_transform,
            src_crs=source_crs,
            src_nodata=None,
            dst_transform=destination_transform,
            dst_crs="EPSG:4326",
            dst_nodata=0.0,
            resampling=Resampling.average,
        )
    output = np.divide(
        destination_numerator,
        destination_denominator,
        out=np.full(destination_shape, np.nan, dtype=np.float32),
        where=destination_denominator > 1e-6,
    )
    return output, np.clip(destination_denominator, 0.0, 1.0)


def prepare_city_static_grid(
    city_config: LocationConfig,
    sample_raster: Path,
    minimum_city_fraction: float,
) -> dict[str, Any]:
    import rasterio

    city_lonlat, _ = load_city_boundary(city_config)
    with rasterio.open(sample_raster) as source:
        column0, row0, width, height = _window_for_bounds(
            source.transform,
            source.width,
            source.height,
            tuple(city_lonlat.total_bounds),
        )
        window = rasterio.windows.Window(
            column0,
            row0,
            width,
            height,
        )
        destination_transform = rasterio.windows.transform(
            window,
            source.transform,
        )
    field_path = (
        city_config.output_directory
        / f"{city_config.slug}_full_100m_fields.npz"
    )
    scene_path = (
        city_config.output_directory
        / f"{city_config.slug}_full_500m_scene.npz"
    )
    metadata_path = (
        city_config.output_directory
        / f"{city_config.slug}_full_metadata.json"
    )
    with np.load(field_path) as fields:
        combined = fields["combined_blocked"].astype(np.float32)
        source_city_fraction = fields["city_fraction"].astype(np.float32)
        bounds_projected = tuple(fields["bounds_projected"].tolist())
        azimuth_deg = fields["azimuth_deg"].astype(float)
    mean_shade = combined.mean(axis=0)
    period_shade = aggregate_period_blocking(combined, azimuth_deg)
    destination_shape = (height, width)
    shade_mean, climate_city_fraction = _weighted_reproject(
        mean_shade,
        source_city_fraction,
        bounds_projected,
        city_config.projected_crs,
        destination_transform,
        destination_shape,
    )
    shade_periods = {
        name: _weighted_reproject(
            values,
            source_city_fraction,
            bounds_projected,
            city_config.projected_crs,
            destination_transform,
            destination_shape,
        )[0]
        for name, values in period_shade.items()
    }

    scene = load_scene_npz(scene_path, name=city_config.slug)
    coarse_fraction = source_city_fraction.reshape(
        scene.shape[0],
        5,
        scene.shape[1],
        5,
    ).mean(axis=(1, 3))
    morphology = {}
    for name in (
        "built_fraction",
        "building_height_m",
        "canopy_fraction",
        "vegetation_height_m",
        "lai",
        "terrain_height_m",
    ):
        morphology[name] = _weighted_reproject(
            getattr(scene, name),
            coarse_fraction,
            bounds_projected,
            city_config.projected_crs,
            destination_transform,
            destination_shape,
        )[0]

    selected = (
        (climate_city_fraction >= minimum_city_fraction)
        & np.isfinite(shade_mean)
    )
    local_rows, local_columns = np.where(selected)
    global_rows = local_rows + row0
    global_columns = local_columns + column0
    longitude = (
        destination_transform.c
        + (local_columns + 0.5) * destination_transform.a
    )
    latitude = (
        destination_transform.f
        + (local_rows + 0.5) * destination_transform.e
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    output = {
        "city": city_config.name,
        "slug": city_config.slug,
        "city_id": city_config.city_id,
        "projected_crs": city_config.projected_crs,
        "source_window": (column0, row0, width, height),
        "destination_transform": tuple(destination_transform),
        "grid_shape": destination_shape,
        "global_row": global_rows.astype(np.int32),
        "global_column": global_columns.astype(np.int32),
        "local_row": local_rows.astype(np.int32),
        "local_column": local_columns.astype(np.int32),
        "longitude": longitude.astype(np.float64),
        "latitude": latitude.astype(np.float64),
        "city_fraction": climate_city_fraction[selected].astype(np.float32),
        "shade_mean": shade_mean[selected].astype(np.float32),
        "shade_morning": shade_periods["morning"][selected].astype(np.float32),
        "shade_midday": shade_periods["midday"][selected].astype(np.float32),
        "shade_evening": shade_periods["evening"][selected].astype(np.float32),
        "bounds_lonlat": tuple(city_lonlat.total_bounds),
        "centroid_lon": float(city_lonlat.geometry.iloc[0].centroid.x),
        "centroid_lat": float(city_lonlat.geometry.iloc[0].centroid.y),
        "city_area_km2_model": float(
            source_city_fraction.sum() * 0.01
        ),
        "coarse_shape": tuple(scene.shape),
        "field_metadata": metadata,
    }
    output.update(
        {
            name: values[selected].astype(np.float32)
            for name, values in morphology.items()
        }
    )
    return output


def prepare_city_daily_shade_grid(
    config: ThermalConfig,
    city: LocationConfig,
    sample_raster: Path,
) -> dict[str, Any]:
    import rasterio
    from affine import Affine
    from rasterio.features import rasterize
    from shapely.geometry import mapping

    shade = _read_daily_shade_netcdf(config, city)
    longitude = shade["lon"].astype(float)
    latitude = shade["lat"].astype(float)
    city_lonlat, _ = load_city_boundary(city)
    geometry = city_lonlat.geometry.iloc[0]

    with rasterio.open(sample_raster) as source:
        transform = source.transform
        if not np.isclose(transform.b, 0.0) or not np.isclose(
            transform.d,
            0.0,
        ):
            raise ValueError("Rotated thermal rasters are unsupported.")
        global_columns = np.floor(
            (longitude - transform.c) / transform.a
        ).astype(np.int64)
        global_rows = np.floor(
            (latitude - transform.f) / transform.e
        ).astype(np.int64)
        in_raster = (
            (global_rows >= 0)
            & (global_rows < source.height)
            & (global_columns >= 0)
            & (global_columns < source.width)
        )
        if not in_raster.any():
            raise ValueError(
                f"No Module A points intersect the thermal raster for "
                f"{city.name}."
            )
        candidate_indices = np.where(in_raster)[0]
        rows = global_rows[candidate_indices]
        columns = global_columns[candidate_indices]
        centre_x = transform.c + (columns + 0.5) * transform.a
        centre_y = transform.f + (rows + 0.5) * transform.e
        distance = (
            (longitude[candidate_indices] - centre_x) ** 2
            + (latitude[candidate_indices] - centre_y) ** 2
        )
        keys = rows * source.width + columns
        closest_order = np.argsort(distance)
        _, first = np.unique(
            keys[closest_order],
            return_index=True,
        )
        point_indices = candidate_indices[closest_order[first]]
        point_order = np.lexsort(
            (
                global_columns[point_indices],
                global_rows[point_indices],
            )
        )
        point_indices = point_indices[point_order]
        rows = global_rows[point_indices]
        columns = global_columns[point_indices]

        row0 = int(rows.min())
        row1 = int(rows.max()) + 1
        column0 = int(columns.min())
        column1 = int(columns.max()) + 1
        height = row1 - row0
        width = column1 - column0
        window = rasterio.windows.Window(
            column0,
            row0,
            width,
            height,
        )
        destination_transform = rasterio.windows.transform(
            window,
            source.transform,
        )

    supersample = 10
    high_resolution_transform = destination_transform * Affine.scale(
        1.0 / supersample,
        1.0 / supersample,
    )
    high_resolution_mask = rasterize(
        [(mapping(geometry), 1)],
        out_shape=(height * supersample, width * supersample),
        transform=high_resolution_transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    city_fraction_grid = high_resolution_mask.reshape(
        height,
        supersample,
        width,
        supersample,
    ).mean(axis=(1, 3))
    local_rows = rows - row0
    local_columns = columns - column0
    point_city_fraction = city_fraction_grid[local_rows, local_columns]
    keep = point_city_fraction >= config.minimum_city_fraction
    if not keep.any():
        raise ValueError(
            f"No daily-shade points meet the city-fraction threshold for "
            f"{city.name}."
        )
    point_indices = point_indices[keep]
    rows = rows[keep]
    columns = columns[keep]
    local_rows = local_rows[keep]
    local_columns = local_columns[keep]
    point_city_fraction = point_city_fraction[keep].astype(np.float32)

    incoming = shade["E_incoming_total"][:, point_indices].astype(np.float32)
    blocked = shade["E_blocked_total"][:, point_indices].astype(np.float32)
    city_daily_incoming = _weighted_mean_axis(
        incoming.astype(float),
        point_city_fraction.astype(float),
    )
    positive_city_daily = city_daily_incoming[
        np.isfinite(city_daily_incoming) & (city_daily_incoming > 0.0)
    ]
    incoming_median = (
        float(np.median(positive_city_daily))
        if len(positive_city_daily)
        else 0.0
    )
    incoming_threshold = max(
        config.minimum_incoming_energy_j_m2_day,
        config.incoming_energy_median_fraction * incoming_median,
    )
    raw_valid_energy = (
        np.isfinite(incoming)
        & np.isfinite(blocked)
        & (incoming > 0.0)
    )
    shade_daily_raw = np.divide(
        blocked,
        incoming,
        out=np.full(blocked.shape, np.nan, dtype=np.float32),
        where=raw_valid_energy,
    )
    shade_daily_raw = np.clip(shade_daily_raw, 0.0, 1.0)
    valid_city_day = (
        np.isfinite(city_daily_incoming)
        & (city_daily_incoming >= incoming_threshold)
    )
    valid_energy = (
        raw_valid_energy
        & valid_city_day[:, None]
    )
    shade_daily = np.where(valid_energy, shade_daily_raw, np.nan)

    def radiation_weighted_fraction(variable: str) -> np.ndarray:
        numerator = shade[variable][:, point_indices].astype(np.float64)
        numerator = np.where(valid_energy, numerator, np.nan)
        denominator = np.where(valid_energy, incoming, np.nan)
        return np.divide(
            np.nansum(numerator, axis=0),
            np.nansum(denominator, axis=0),
            out=np.full(len(point_indices), np.nan, dtype=np.float64),
            where=np.nansum(denominator, axis=0) > 0.0,
        ).astype(np.float32)

    annual_shade = radiation_weighted_fraction("E_blocked_total")
    building_shade = radiation_weighted_fraction(
        "E_blocked_by_buildings"
    )
    vegetation_shade = radiation_weighted_fraction(
        "E_blocked_by_vegetation"
    )
    overlap_shade = radiation_weighted_fraction(
        "E_blocked_overlap_geom"
    )
    lai = shade["leaf_area_index"][point_indices].astype(np.float32)
    canopy_fraction = np.clip(
        1.0 - np.exp(-0.5 * np.maximum(lai, 0.0)),
        0.0,
        1.0,
    ).astype(np.float32)
    selected_lon = longitude[point_indices]
    selected_lat = latitude[point_indices]
    return {
        "city": city.name,
        "slug": city.slug,
        "city_id": city.city_id,
        "projected_crs": city.projected_crs,
        "source_window": (column0, row0, width, height),
        "destination_transform": tuple(destination_transform),
        "grid_shape": (height, width),
        "global_row": rows.astype(np.int32),
        "global_column": columns.astype(np.int32),
        "local_row": local_rows.astype(np.int32),
        "local_column": local_columns.astype(np.int32),
        "longitude": selected_lon.astype(np.float64),
        "latitude": selected_lat.astype(np.float64),
        "city_fraction": point_city_fraction,
        "shade_mean": annual_shade,
        "shade_annual": annual_shade,
        "shade_daily": shade_daily,
        "shade_daily_raw": shade_daily_raw,
        "incoming_daily_j_m2": incoming,
        "city_incoming_daily_j_m2": city_daily_incoming.astype(
            np.float64
        ),
        "incoming_energy_valid_city_day": valid_city_day.astype(
            np.uint8
        ),
        "incoming_energy_city_daily_median_j_m2": np.asarray(
            incoming_median,
            dtype=np.float64,
        ),
        "incoming_energy_threshold_j_m2": np.asarray(
            incoming_threshold,
            dtype=np.float64,
        ),
        "incoming_energy_threshold_fraction": np.asarray(
            config.incoming_energy_median_fraction,
            dtype=np.float64,
        ),
        "shade_building_annual": building_shade,
        "shade_vegetation_annual": vegetation_shade,
        "shade_overlap_annual": overlap_shade,
        "built_fraction": shade["built_fraction"][point_indices],
        "building_height_m": shade["building_height_m"][point_indices],
        "canopy_fraction": canopy_fraction,
        "vegetation_height_m": shade["vegetation_height_m"][point_indices],
        "lai": lai,
        "terrain_height_m": shade["terrain_elevation_m"][point_indices],
        "bounds_lonlat": tuple(city_lonlat.total_bounds),
        "centroid_lon": float(city_lonlat.geometry.iloc[0].centroid.x),
        "centroid_lat": float(city_lonlat.geometry.iloc[0].centroid.y),
        "city_area_km2_model": np.nan,
        "coarse_shape": (height, width),
        "field_metadata": {
            "shade_source": str(daily_shade_path(config, city)),
            "shade_time_basis": "2019 daily",
            "exposure_definition": (
                "E_blocked_total / E_incoming_total"
            ),
        },
    }


def _save_city_thermal_npz(
    path: Path,
    static: dict[str, Any],
    dates: pd.Series,
    lst_window: np.ndarray,
) -> None:
    rows = static["local_row"]
    columns = static["local_column"]
    lst = lst_window[:, rows, columns].astype(np.float32)
    invalid = ~np.isfinite(lst) | (lst < -100.0) | (lst > 100.0)
    lst[invalid] = np.nan
    array_fields = {
        key: value
        for key, value in static.items()
        if isinstance(value, np.ndarray)
    }
    np.savez_compressed(
        path,
        date=dates.dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        lst_c=lst,
        city=np.asarray(static["city"]),
        slug=np.asarray(static["slug"]),
        city_id=np.asarray(static["city_id"]),
        projected_crs=np.asarray(static["projected_crs"]),
        source_window=np.asarray(static["source_window"], dtype=np.int32),
        grid_shape=np.asarray(static["grid_shape"], dtype=np.int32),
        bounds_lonlat=np.asarray(static["bounds_lonlat"], dtype=np.float64),
        centroid_lon=np.asarray(static["centroid_lon"]),
        centroid_lat=np.asarray(static["centroid_lat"]),
        **array_fields,
    )


def extract_lst_t2m(
    config: ThermalConfig,
    cities: list[LocationConfig],
    static_grids: dict[str, dict[str, Any]],
) -> list[Path]:
    import rasterio

    daily = discover_daily_files(
        config.lst_t2m_directory,
        config.lst_t2m_pattern,
        config.year,
    )
    config.output_directory.mkdir(parents=True, exist_ok=True)
    gdalbuildvrt = _gdal_executable(config, "gdalbuildvrt")
    gdal_translate = _gdal_executable(config, "gdal_translate")
    outputs = []
    with tempfile.TemporaryDirectory(
        prefix="thermal_extract_",
        dir=config.output_directory,
    ) as temporary:
        temporary_path = Path(temporary)
        file_list = temporary_path / "daily_files.txt"
        file_list.write_text(
            "\n".join(str(path) for path in daily["path"]) + "\n",
            encoding="ascii",
        )
        vrt = temporary_path / "lst.vrt"
        _run_command(
            [
                str(gdalbuildvrt),
                "-q",
                "-separate",
                "-b",
                "1",
                "-input_file_list",
                str(file_list),
                str(vrt),
            ]
        )
        for city in cities:
            static = static_grids[city.slug]
            column0, row0, width, height = static["source_window"]
            crop = temporary_path / f"{city.slug}_lst.tif"
            _run_command(
                [
                    str(gdal_translate),
                    "-q",
                    "-srcwin",
                    str(column0),
                    str(row0),
                    str(width),
                    str(height),
                    "-of",
                    "GTiff",
                    "-co",
                    "COMPRESS=NONE",
                    str(vrt),
                    str(crop),
                ]
            )
            with rasterio.open(crop) as source:
                lst = source.read().astype(np.float32)
            crop.unlink()
            destination = (
                config.output_directory
                / f"{city.slug}_daily_thermal_2019.npz"
            )
            _save_city_thermal_npz(
                destination,
                static,
                daily["date"],
                lst,
            )
            outputs.append(destination)
    return outputs


def _bilinear_point_series(
    variable,
    longitude: np.ndarray,
    latitude: np.ndarray,
    target_lon: float,
    target_lat: float,
) -> np.ndarray:
    longitude_resolution = float(longitude[1] - longitude[0])
    latitude_resolution = float(latitude[0] - latitude[1])
    column_position = (target_lon - float(longitude[0])) / longitude_resolution
    row_position = (float(latitude[0]) - target_lat) / latitude_resolution
    column0 = int(np.clip(math.floor(column_position), 0, len(longitude) - 2))
    row0 = int(np.clip(math.floor(row_position), 0, len(latitude) - 2))
    column_weight = column_position - column0
    row_weight = row_position - row0
    values = np.asarray(
        variable[:, row0 : row0 + 2, column0 : column0 + 2],
        dtype=np.float64,
    )
    values[values < -1e20] = np.nan
    top = (
        values[:, 0, 0] * (1.0 - column_weight)
        + values[:, 0, 1] * column_weight
    )
    bottom = (
        values[:, 1, 0] * (1.0 - column_weight)
        + values[:, 1, 1] * column_weight
    )
    return top * (1.0 - row_weight) + bottom * row_weight


def prepare_thermal_inputs(
    config: ThermalConfig,
) -> tuple[pd.DataFrame, list[Path]]:
    import rasterio

    cities = configured_cities(config, require_daily_shade=True)
    daily = discover_daily_files(
        config.lst_t2m_directory,
        config.lst_t2m_pattern,
        config.year,
    )
    sample = daily.loc[0, "path"]
    static_grids = {
        city.slug: prepare_city_daily_shade_grid(
            config,
            city,
            sample,
        )
        for city in cities
    }
    with rasterio.open(sample) as source:
        pixel_area_at_latitude = {
            city.slug: (
                (source.res[0] * 111.32)
                * (
                    source.res[1]
                    * 111.32
                    * math.cos(
                        math.radians(
                            static_grids[city.slug]["centroid_lat"]
                        )
                    )
                )
            )
            for city in cities
        }
    support_rows = []
    for city in cities:
        static = static_grids[city.slug]
        support_rows.append(
            {
                "city": city.name,
                "slug": city.slug,
                "city_id": city.city_id,
                "climate_pixels": len(static["shade_mean"]),
                "equivalent_full_pixels": float(
                    static["city_fraction"].sum()
                ),
                "approximate_city_area_km2": float(
                    static["city_fraction"].sum()
                    * pixel_area_at_latitude[city.slug]
                ),
                "shade_mean": float(
                    np.average(
                        static["shade_mean"],
                        weights=static["city_fraction"],
                    )
                ),
                "shade_p10": float(
                    np.nanquantile(static["shade_mean"], 0.1)
                ),
                "shade_p90": float(
                    np.nanquantile(static["shade_mean"], 0.9)
                ),
                "shade_source": "2019 daily Module A",
            }
        )
    support = pd.DataFrame(support_rows)
    config.output_directory.mkdir(parents=True, exist_ok=True)
    support.to_csv(
        config.output_directory / "city_spatial_support.csv",
        index=False,
    )
    thermal_paths = extract_lst_t2m(
        config,
        cities,
        static_grids,
    )
    return support, thermal_paths


def _weighted_mean_axis(
    values: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    valid = np.isfinite(values)
    numerator = np.nansum(
        np.where(valid, values, 0.0) * weights[None, :],
        axis=1,
    )
    denominator = np.sum(valid * weights[None, :], axis=1)
    return np.divide(
        numerator,
        denominator,
        out=np.full(values.shape[0], np.nan),
        where=denominator > 0.0,
    )


def _radiation_weighted_shade(
    shade_daily: np.ndarray,
    incoming_daily: np.ndarray,
    day_mask: np.ndarray,
) -> np.ndarray:
    shade = np.asarray(shade_daily, dtype=float)
    incoming = np.asarray(incoming_daily, dtype=float)
    selected = np.asarray(day_mask, dtype=bool)
    if shade.shape != incoming.shape:
        raise ValueError("Daily shade and incoming energy must share a shape.")
    if shade.ndim != 2 or selected.shape != (shade.shape[0],):
        raise ValueError("Expected day x pixel arrays and one day mask.")
    valid = (
        np.isfinite(shade[selected])
        & np.isfinite(incoming[selected])
        & (incoming[selected] > 0.0)
    )
    selected_incoming = np.where(valid, incoming[selected], np.nan)
    selected_blocked = np.where(
        valid,
        shade[selected] * incoming[selected],
        np.nan,
    )
    denominator = np.nansum(selected_incoming, axis=0)
    return np.divide(
        np.nansum(selected_blocked, axis=0),
        denominator,
        out=np.full(shade.shape[1], np.nan),
        where=denominator > 0.0,
    )


def _nanmean_axis0(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    mean = np.divide(
        np.nansum(values, axis=0),
        count,
        out=np.full(values.shape[1], np.nan, dtype=np.float64),
        where=count > 0,
    )
    return mean, count


def _zscore(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    mean = np.average(values[valid], weights=weights[valid])
    variance = np.average(
        (values[valid] - mean) ** 2,
        weights=weights[valid],
    )
    scale = math.sqrt(max(float(variance), 1e-12))
    return (values - mean) / scale


def _load_city_array(path: Path) -> dict[str, Any]:
    with np.load(path) as source:
        return {name: source[name] for name in source.files}


def build_pixel_summary(
    config: ThermalConfig,
    weather_controls: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pixel_tables = []
    daily_tables = []
    for city in configured_cities(config, require_daily_shade=True):
        data = _load_city_array(
            config.output_directory
            / f"{city.slug}_daily_thermal_2019.npz"
        )
        dates = pd.to_datetime(data["date"].astype(str))
        weights = data["city_fraction"].astype(float)
        lst = data["lst_c"].astype(float)
        city_lst = _weighted_mean_axis(lst, weights)
        hot_threshold = float(
            np.nanquantile(city_lst, config.hot_day_quantile)
        )
        hot = city_lst >= hot_threshold
        shade_daily = data["shade_daily"].astype(float)
        shade_daily_raw = data.get(
            "shade_daily_raw",
            data["shade_daily"],
        ).astype(float)
        incoming_daily = data["incoming_daily_j_m2"].astype(float)
        city_incoming_daily = _weighted_mean_axis(
            incoming_daily,
            weights,
        )
        incoming_median = float(
            np.asarray(
                data.get(
                    "incoming_energy_city_daily_median_j_m2",
                    np.nanmedian(
                        city_incoming_daily
                    ),
                )
            )
        )
        primary_threshold = max(
            config.minimum_incoming_energy_j_m2_day,
            config.incoming_energy_median_fraction * incoming_median,
        )
        primary_energy_day = (
            np.isfinite(city_incoming_daily)
            & (city_incoming_daily >= primary_threshold)
        )
        shade_annual = _radiation_weighted_shade(
            shade_daily_raw,
            incoming_daily,
            primary_energy_day,
        )
        shade_hot = _radiation_weighted_shade(
            shade_daily_raw,
            incoming_daily,
            hot & primary_energy_day,
        )
        city_shade_daily = _weighted_mean_axis(shade_daily, weights)
        lst_mean, lst_count = _nanmean_axis0(lst)
        lst_hot_mean, lst_hot_count = _nanmean_axis0(lst[hot])
        lst_mean[lst_count < config.minimum_lst_days_annual] = np.nan
        lst_hot_mean[
            lst_hot_count < config.minimum_lst_days_hot
        ] = np.nan
        row = data["global_row"].astype(int)
        column = data["global_column"].astype(int)
        block = (
            (row // config.spatial_block_pixels).astype(str)
            + "_"
            + (column // config.spatial_block_pixels).astype(str)
        )
        pixel = pd.DataFrame(
            {
                "city": city.name,
                "slug": city.slug,
                "pixel_id": [
                    f"{city.slug}_{r}_{c}"
                    for r, c in zip(row, column)
                ],
                "block_id": [f"{city.slug}_{item}" for item in block],
                "global_row": row,
                "global_column": column,
                "longitude": data["longitude"],
                "latitude": data["latitude"],
                "city_fraction": weights,
                "shade_mean": shade_annual,
                "shade_annual": shade_annual,
                "shade_hot": shade_hot,
                "shade_hot_energy_05pct": shade_hot,
                "shade_annual_energy_05pct": shade_annual,
                "incoming_energy_threshold_j_m2": primary_threshold,
                "shade_building_annual": data[
                    "shade_building_annual"
                ],
                "shade_vegetation_annual": data[
                    "shade_vegetation_annual"
                ],
                "shade_overlap_annual": data[
                    "shade_overlap_annual"
                ],
                "built_fraction": data["built_fraction"],
                "building_height_m": data["building_height_m"],
                "canopy_fraction": data["canopy_fraction"],
                "vegetation_height_m": data["vegetation_height_m"],
                "lai": data["lai"],
                "terrain_height_m": data["terrain_height_m"],
                "lst_mean_c": lst_mean,
                "lst_hot_mean_c": lst_hot_mean,
                "lst_valid_days": lst_count,
                "lst_hot_valid_days": lst_hot_count,
                "hot_day_threshold_lst_c": hot_threshold,
            }
        )
        geometry = _building_geometry_proxies(
            pixel["built_fraction"].to_numpy(float),
            pixel["building_height_m"].to_numpy(float),
        )
        for name, values in geometry.items():
            pixel[name] = values
        for fraction in config.incoming_energy_sensitivity_fractions:
            label = f"{int(round(fraction * 100)):02d}pct"
            threshold = max(
                config.minimum_incoming_energy_j_m2_day,
                fraction * incoming_median,
            )
            valid_energy_day = (
                np.isfinite(city_incoming_daily)
                & (city_incoming_daily >= threshold)
            )
            pixel[f"shade_annual_energy_{label}"] = (
                _radiation_weighted_shade(
                    shade_daily_raw,
                    incoming_daily,
                    valid_energy_day,
                )
            )
            pixel[f"shade_hot_energy_{label}"] = (
                _radiation_weighted_shade(
                    shade_daily_raw,
                    incoming_daily,
                    hot & valid_energy_day,
                )
            )
        for name in (
            "built_fraction",
            "building_height_m",
            "building_volume_density",
            "building_surface_density",
            "canopy_fraction",
            "vegetation_height_m",
            "lai",
            "terrain_height_m",
            "longitude",
            "latitude",
        ):
            pixel[f"{name}_z"] = _zscore(
                pixel[name].to_numpy(float),
                weights,
            )
        pixel_tables.append(pixel)
        daily_tables.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "city": city.name,
                    "slug": city.slug,
                    "city_id": city.city_id,
                    "city_lst_mean_c": city_lst,
                    "city_shade_daily": city_shade_daily,
                    "city_incoming_daily_j_m2": city_incoming_daily,
                    "incoming_energy_threshold_j_m2": primary_threshold,
                    "incoming_energy_valid_primary": primary_energy_day,
                    "hot_day": hot,
                }
            )
        )
    pixels = pd.concat(pixel_tables, ignore_index=True)
    daily = pd.concat(daily_tables, ignore_index=True)
    if weather_controls is not None:
        control_columns = [
            "city_id",
            "date",
            "ssrd_mj_m2_day",
            "tcc_fraction",
            "wind_speed_m_s",
            "precip_source_native",
        ]
        daily = daily.merge(
            weather_controls[control_columns],
            on=["city_id", "date"],
            how="left",
            validate="one_to_one",
        )
    pixels.to_csv(
        config.output_directory / "pixel_thermal_summary.csv",
        index=False,
    )
    daily.to_csv(
        config.output_directory / "city_daily_thermal_summary.csv",
        index=False,
    )
    completeness = (
        pixels.groupby("city", sort=False)
        .agg(
            climate_pixels=("pixel_id", "size"),
            annual_lst_eligible_pixels=(
                "lst_mean_c",
                lambda values: int(values.notna().sum()),
            ),
            hot_day_lst_eligible_pixels=(
                "lst_hot_mean_c",
                lambda values: int(values.notna().sum()),
            ),
            median_lst_valid_days=("lst_valid_days", "median"),
            median_lst_hot_valid_days=(
                "lst_hot_valid_days",
                "median",
            ),
        )
        .reset_index()
    )
    completeness["annual_lst_eligible_pct"] = (
        100.0
        * completeness["annual_lst_eligible_pixels"]
        / completeness["climate_pixels"]
    )
    completeness["hot_day_lst_eligible_pct"] = (
        100.0
        * completeness["hot_day_lst_eligible_pixels"]
        / completeness["climate_pixels"]
    )
    completeness.to_csv(
        config.output_directory / "data_completeness.csv",
        index=False,
    )
    return pixels, daily


def _fit_spline_response(
    data: pd.DataFrame,
    outcome: str,
    spline_df: int,
    model_name: str,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    import statsmodels.api as sm
    from patsy import build_design_matrices, dmatrix
    from scipy.stats import norm

    spatial_covariates = [
        "longitude_z",
        "latitude_z",
    ]
    morphology_covariates = [
        "built_fraction_z",
        "building_height_m_z",
        "building_volume_density_z",
        "building_surface_density_z",
        "canopy_fraction_z",
        "vegetation_height_m_z",
        "lai_z",
        "terrain_height_m_z",
    ]
    if model_name == "unadjusted":
        covariates: list[str] = []
    elif model_name == "spatial_adjusted":
        covariates = spatial_covariates
    elif model_name == "morphology_adjusted":
        covariates = spatial_covariates + morphology_covariates
    else:
        raise ValueError(f"Unknown dose-response model: {model_name}")
    columns = [
        outcome,
        "shade_mean",
        "city_fraction",
        "block_id",
        *covariates,
    ]
    frame = data[columns].replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 100:
        raise ValueError(f"Insufficient rows for {outcome}: {len(frame)}")
    right_hand_side = (
        f"bs(shade_mean, df={spline_df}, degree=3, "
        "include_intercept=False)"
    )
    if covariates:
        right_hand_side += " + " + " + ".join(covariates)
    if model_name in {"spatial_adjusted", "morphology_adjusted"}:
        right_hand_side += (
            " + I(longitude_z ** 2) + I(latitude_z ** 2)"
            " + longitude_z:latitude_z"
        )
    design = dmatrix(
        right_hand_side,
        frame,
        return_type="dataframe",
    )
    fitted = sm.WLS(
        frame[outcome],
        design,
        weights=frame["city_fraction"],
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": frame["block_id"]},
    )
    p05, p10, p25, p75, p90, p95 = np.nanquantile(
        frame["shade_mean"],
        [0.05, 0.10, 0.25, 0.75, 0.90, 0.95],
    )
    shade_grid = np.linspace(p05, p95, 60)
    prediction_frame = pd.DataFrame({"shade_mean": shade_grid})
    for name in covariates:
        prediction_frame[name] = 0.0
    prediction_design = np.asarray(
        build_design_matrices(
            [design.design_info],
            prediction_frame,
        )[0]
    )
    parameters = fitted.params.to_numpy()
    covariance = fitted.cov_params().to_numpy()
    prediction = prediction_design @ parameters
    variance = np.einsum(
        "ij,jk,ik->i",
        prediction_design,
        covariance,
        prediction_design,
    )
    standard_error = np.sqrt(np.maximum(variance, 0.0))
    curve = pd.DataFrame(
        {
            "shade_mean": shade_grid,
            "prediction_c": prediction,
            "ci_low_c": prediction - 1.96 * standard_error,
            "ci_high_c": prediction + 1.96 * standard_error,
        }
    )
    contrast_frame = pd.DataFrame({"shade_mean": [p10, p90]})
    for name in covariates:
        contrast_frame[name] = 0.0
    contrast_design = np.asarray(
        build_design_matrices(
            [design.design_info],
            contrast_frame,
        )[0]
    )
    contrast_vector = contrast_design[1] - contrast_design[0]
    contrast = float(contrast_vector @ parameters)
    contrast_se = float(
        np.sqrt(
            max(
                contrast_vector @ covariance @ contrast_vector,
                0.0,
            )
        )
    )

    derivative_step = max((p95 - p05) / 200.0, 1e-4)

    def derivative_vector(shade_value: float) -> np.ndarray:
        lower = max(p05, shade_value - derivative_step)
        upper = min(p95, shade_value + derivative_step)
        derivative_frame = pd.DataFrame(
            {"shade_mean": [lower, upper]}
        )
        for name in covariates:
            derivative_frame[name] = 0.0
        derivative_design = np.asarray(
            build_design_matrices(
                [design.design_info],
                derivative_frame,
            )[0]
        )
        return (
            derivative_design[1] - derivative_design[0]
        ) / max(upper - lower, 1e-12)

    low_derivative = derivative_vector(float(p25))
    high_derivative = derivative_vector(float(p75))
    slope_scale = 0.1
    low_slope_vector = low_derivative * slope_scale
    high_slope_vector = high_derivative * slope_scale
    attenuation_vector = high_slope_vector - low_slope_vector

    def estimate_and_error(
        vector: np.ndarray,
    ) -> tuple[float, float]:
        estimate = float(vector @ parameters)
        error = float(
            np.sqrt(max(vector @ covariance @ vector, 0.0))
        )
        return estimate, error

    low_slope, low_slope_se = estimate_and_error(low_slope_vector)
    high_slope, high_slope_se = estimate_and_error(
        high_slope_vector
    )
    attenuation, attenuation_se = estimate_and_error(
        attenuation_vector
    )
    p_negative = float(
        norm.cdf(contrast / max(contrast_se, 1e-12))
    )
    p_low_negative = float(
        norm.cdf(low_slope / max(low_slope_se, 1e-12))
    )
    p_high_negative = float(
        norm.cdf(high_slope / max(high_slope_se, 1e-12))
    )
    p_slope_change_negative = float(
        norm.cdf(
            attenuation / max(attenuation_se, 1e-12)
        )
    )
    summary = {
        "n_pixels": len(frame),
        "n_spatial_blocks": frame["block_id"].nunique(),
        "shade_p10": float(p10),
        "shade_p25": float(p25),
        "shade_p75": float(p75),
        "shade_p90": float(p90),
        "delta_p90_minus_p10_c": contrast,
        "contrast_standard_error": contrast_se,
        "ci_low_c": contrast - 1.96 * contrast_se,
        "ci_high_c": contrast + 1.96 * contrast_se,
        "p_two_sided": float(
            2.0
            * (
                1.0
                - norm.cdf(
                    abs(contrast / max(contrast_se, 1e-12))
                )
            )
        ),
        "p_negative": p_negative,
        "supports_negative_hypothesis": bool(
            contrast < 0.0 and p_negative < 0.05
        ),
        "slope_p25_c_per_0_1_shade": low_slope,
        "slope_p25_standard_error": low_slope_se,
        "p_slope_p25_negative": p_low_negative,
        "slope_p75_c_per_0_1_shade": high_slope,
        "slope_p75_standard_error": high_slope_se,
        "p_slope_p75_negative": p_high_negative,
        "slope_change_p75_minus_p25_c_per_0_1_shade": (
            attenuation
        ),
        "slope_change_standard_error": attenuation_se,
        "p_slope_change_negative": p_slope_change_negative,
        "supports_increasingly_negative_slope": bool(
            attenuation < 0.0
            and p_slope_change_negative < 0.05
        ),
        "supports_negative_steepening_hypothesis": bool(
            contrast < 0.0
            and p_negative < 0.05
            and low_slope < 0.0
            and high_slope < 0.0
            and attenuation < 0.0
            and p_slope_change_negative < 0.05
        ),
    }
    return curve, summary


def fit_dose_response_models(
    config: ThermalConfig,
    pixels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outcomes = {
        "lst_mean_c": ("LST", "annual"),
        "lst_hot_mean_c": ("LST", "hot_days"),
    }
    curves = []
    contrasts = []
    for city, city_data in pixels.groupby("city", sort=False):
        for outcome, (metric, period) in outcomes.items():
            model_data = city_data.copy()
            if period == "hot_days":
                model_data["shade_mean"] = model_data["shade_hot"]
            else:
                model_data["shade_mean"] = model_data["shade_annual"]
            for model_name in (
                "unadjusted",
                "spatial_adjusted",
                "morphology_adjusted",
            ):
                curve, summary = _fit_spline_response(
                    model_data,
                    outcome,
                    config.spline_df,
                    model_name,
                )
                curve.insert(0, "city", city)
                curve["metric"] = metric
                curve["period"] = period
                curve["model"] = model_name
                curves.append(curve)
                contrasts.append(
                    {
                        "city": city,
                        "metric": metric,
                        "period": period,
                        "model": model_name,
                        **summary,
                    }
                )
    curves_frame = pd.concat(curves, ignore_index=True)
    contrasts_frame = pd.DataFrame(contrasts)
    curves_frame.to_csv(
        config.output_directory / "dose_response_curves.csv",
        index=False,
    )
    contrasts_frame.to_csv(
        config.output_directory / "dose_response_contrasts.csv",
        index=False,
    )
    return curves_frame, contrasts_frame


def fit_energy_threshold_sensitivity(
    config: ThermalConfig,
    pixels: pd.DataFrame,
) -> pd.DataFrame:
    """Repeat the primary hot-day LST spline at 2%, 5%, and 10% cutoffs."""
    fractions = sorted(
        {
            config.incoming_energy_median_fraction,
            *config.incoming_energy_sensitivity_fractions,
        }
    )
    rows: list[dict[str, Any]] = []
    for fraction in fractions:
        label = f"{int(round(fraction * 100)):02d}pct"
        exposure_column = f"shade_hot_energy_{label}"
        if exposure_column not in pixels.columns:
            continue
        city_rows = []
        for city, city_data in pixels.groupby("city", sort=False):
            model_data = city_data.copy()
            model_data["shade_mean"] = model_data[exposure_column]
            _, summary = _fit_spline_response(
                model_data,
                "lst_hot_mean_c",
                config.spline_df,
                "spatial_adjusted",
            )
            row = {
                "scope": "city",
                "city": city,
                "incoming_energy_fraction": fraction,
                "exposure_column": exposure_column,
                **summary,
            }
            city_rows.append(row)
            rows.append(row)
        city_frame = pd.DataFrame(city_rows)
        contrast = _random_effects_meta(
            city_frame["delta_p90_minus_p10_c"].to_numpy(),
            city_frame["contrast_standard_error"].to_numpy(),
        )
        slope_change = _random_effects_meta(
            city_frame[
                "slope_change_p75_minus_p25_c_per_0_1_shade"
            ].to_numpy(),
            city_frame["slope_change_standard_error"].to_numpy(),
        )
        rows.append(
            {
                "scope": "random_effects_meta",
                "city": "Pooled cities",
                "incoming_energy_fraction": fraction,
                "exposure_column": exposure_column,
                "n_pixels": int(city_frame["n_pixels"].sum()),
                "n_spatial_blocks": int(
                    city_frame["n_spatial_blocks"].sum()
                ),
                "delta_p90_minus_p10_c": contrast[
                    "effect_c_per_0_1_shade"
                ],
                "contrast_standard_error": contrast["standard_error"],
                "ci_low_c": contrast["ci_low_c"],
                "ci_high_c": contrast["ci_high_c"],
                "p_two_sided": contrast["p_two_sided"],
                "p_negative": contrast["p_negative"],
                "slope_change_p75_minus_p25_c_per_0_1_shade": (
                    slope_change["effect_c_per_0_1_shade"]
                ),
                "slope_change_standard_error": slope_change[
                    "standard_error"
                ],
                "p_slope_change_negative": slope_change["p_negative"],
                "contrast_tau_squared": contrast["tau_squared"],
                "contrast_i_squared_pct": contrast["i_squared_pct"],
                "contrast_prediction_low_c": contrast[
                    "prediction_low_c"
                ],
                "contrast_prediction_high_c": contrast[
                    "prediction_high_c"
                ],
                "slope_change_tau_squared": slope_change["tau_squared"],
                "slope_change_i_squared_pct": slope_change[
                    "i_squared_pct"
                ],
                "slope_change_prediction_low_c": slope_change[
                    "prediction_low_c"
                ],
                "slope_change_prediction_high_c": slope_change[
                    "prediction_high_c"
                ],
                "meta_method": contrast["meta_method"],
            }
        )
    results = pd.DataFrame(rows)
    results.to_csv(
        config.output_directory
        / "incoming_energy_threshold_sensitivity.csv",
        index=False,
    )
    return results


def _random_effects_meta(
    effects: np.ndarray,
    standard_errors: np.ndarray,
) -> dict[str, float]:
    pooled = random_effects_hartung_knapp(
        effects,
        standard_errors,
    )
    return {
        "meta_method": pooled["method"],
        "effect_c_per_0_1_shade": pooled["estimate"],
        "standard_error": pooled["standard_error"],
        "ci_low_c": pooled["ci_low"],
        "ci_high_c": pooled["ci_high"],
        "p_two_sided": pooled["p_two_sided"],
        "p_negative": pooled["p_negative"],
        "tau_squared": pooled["tau_squared"],
        "i_squared_pct": pooled["i_squared_pct"],
        "q_statistic": pooled["q_statistic"],
        "prediction_low_c": pooled["prediction_low"],
        "prediction_high_c": pooled["prediction_high"],
    }


def fit_primary_temperature_hypothesis(
    config: ThermalConfig,
    pixels: pd.DataFrame,
) -> pd.DataFrame:
    import statsmodels.api as sm
    from scipy.stats import norm

    rows = []
    specifications = (
        (
            "annual_LST",
            "annual_radiation_weighted_shade",
            "lst_mean_c",
            "shade_annual",
            "primary",
        ),
        (
            "hot_day_LST",
            "hot_day_radiation_weighted_shade",
            "lst_hot_mean_c",
            "shade_hot",
            "sensitivity",
        ),
    )
    for outcome_name, exposure_name, outcome, exposure, role in specifications:
        for city, frame in pixels.groupby("city", sort=False):
            model_frame = frame[
                [
                    outcome,
                    exposure,
                    "city_fraction",
                    "block_id",
                    "longitude_z",
                    "latitude_z",
                ]
            ].replace([np.inf, -np.inf], np.nan).dropna()
            design = pd.DataFrame(
                {
                    "intercept": 1.0,
                    "shade_mean": model_frame[exposure],
                    "longitude_z": model_frame["longitude_z"],
                    "latitude_z": model_frame["latitude_z"],
                    "longitude_z2": model_frame["longitude_z"] ** 2,
                    "latitude_z2": model_frame["latitude_z"] ** 2,
                    "longitude_latitude": (
                        model_frame["longitude_z"]
                        * model_frame["latitude_z"]
                    ),
                }
            )
            fitted = sm.WLS(
                model_frame[outcome],
                design,
                weights=model_frame["city_fraction"],
            ).fit(
                cov_type="cluster",
                cov_kwds={"groups": model_frame["block_id"]},
            )
            effect = float(fitted.params["shade_mean"] * 0.1)
            standard_error = float(fitted.bse["shade_mean"] * 0.1)
            z_score = effect / max(standard_error, 1e-12)
            rows.append(
                {
                    "scope": "city",
                    "city": city,
                    "outcome": outcome_name,
                    "exposure": exposure_name,
                    "analysis_role": role,
                    "model": "spatial_adjusted_total_association",
                    "n_pixels": len(model_frame),
                    "n_spatial_blocks": model_frame[
                        "block_id"
                    ].nunique(),
                    "effect_c_per_0_1_shade": effect,
                    "standard_error": standard_error,
                    "ci_low_c": effect - 1.96 * standard_error,
                    "ci_high_c": effect + 1.96 * standard_error,
                    "p_two_sided": float(
                        2.0 * (1.0 - norm.cdf(abs(z_score)))
                    ),
                    "p_negative": float(norm.cdf(z_score)),
                    "supports_negative_hypothesis": bool(
                        effect < 0.0 and norm.cdf(z_score) < 0.05
                    ),
                    "tau_squared": np.nan,
                    "i_squared_pct": np.nan,
                    "q_statistic": np.nan,
                }
            )
    city_results = pd.DataFrame(rows)
    pooled_rows = []
    for keys, frame in city_results.groupby(
        ["outcome", "exposure", "analysis_role", "model"],
        sort=False,
    ):
        outcome_name, exposure_name, role, model_name = keys
        pooled = _random_effects_meta(
            frame["effect_c_per_0_1_shade"].to_numpy(),
            frame["standard_error"].to_numpy(),
        )
        pooled_rows.append(
            {
                "scope": "random_effects_meta",
                "city": "Pooled cities",
                "outcome": outcome_name,
                "exposure": exposure_name,
                "analysis_role": role,
                "model": model_name,
                "n_pixels": int(frame["n_pixels"].sum()),
                "n_spatial_blocks": int(
                    frame["n_spatial_blocks"].sum()
                ),
                **pooled,
                "supports_negative_hypothesis": bool(
                    pooled["effect_c_per_0_1_shade"] < 0.0
                    and pooled["p_negative"] < 0.05
                ),
            }
        )
    results = pd.concat(
        [city_results, pd.DataFrame(pooled_rows)],
        ignore_index=True,
    )
    results.to_csv(
        config.output_directory
        / "temperature_linear_sensitivity_tests.csv",
        index=False,
    )
    return results


def fit_temperature_shape_hypothesis(
    config: ThermalConfig,
    contrasts: pd.DataFrame,
) -> pd.DataFrame:
    """Test negative association and an increasingly negative slope."""
    specifications = (
        (
            "annual",
            "annual_LST",
            "annual_radiation_weighted_shade",
            "primary",
        ),
        (
            "hot_days",
            "hot_day_LST",
            "hot_day_radiation_weighted_shade",
            "sensitivity",
        ),
    )
    result_frames = []
    for period, outcome, exposure, role in specifications:
        city_results = contrasts.query(
            "metric == 'LST' and period == @period "
            "and model == 'spatial_adjusted'"
        ).copy()
        if city_results.empty:
            raise ValueError(
                "No spatially adjusted LST spline results exist for "
                f"{period}."
            )
        city_results.insert(0, "scope", "city")
        city_results["outcome"] = outcome
        city_results["exposure"] = exposure
        city_results["analysis_role"] = role
        city_results["supports_negative_relationship"] = (
            (city_results["delta_p90_minus_p10_c"] < 0.0)
            & (city_results["p_negative"] < 0.05)
        )
        city_results["supports_joint_hypothesis"] = city_results[
            "supports_negative_steepening_hypothesis"
        ]

        contrast_meta = _random_effects_meta(
            city_results["delta_p90_minus_p10_c"].to_numpy(),
            city_results["contrast_standard_error"].to_numpy(),
        )
        low_meta = _random_effects_meta(
            city_results["slope_p25_c_per_0_1_shade"].to_numpy(),
            city_results["slope_p25_standard_error"].to_numpy(),
        )
        high_meta = _random_effects_meta(
            city_results["slope_p75_c_per_0_1_shade"].to_numpy(),
            city_results["slope_p75_standard_error"].to_numpy(),
        )
        slope_change_meta = _random_effects_meta(
            city_results[
                "slope_change_p75_minus_p25_c_per_0_1_shade"
            ].to_numpy(),
            city_results[
                "slope_change_standard_error"
            ].to_numpy(),
        )
        p_slope_change_negative = float(
            slope_change_meta["p_negative"]
        )
        pooled = {
            "scope": "random_effects_meta",
            "city": "Pooled cities",
            "metric": "LST",
            "period": period,
            "model": "spatial_adjusted",
            "outcome": outcome,
            "exposure": exposure,
            "analysis_role": role,
            "n_pixels": int(city_results["n_pixels"].sum()),
            "n_spatial_blocks": int(
                city_results["n_spatial_blocks"].sum()
            ),
            "shade_p10": np.nan,
            "shade_p25": np.nan,
            "shade_p75": np.nan,
            "shade_p90": np.nan,
            "delta_p90_minus_p10_c": contrast_meta[
                "effect_c_per_0_1_shade"
            ],
            "contrast_standard_error": contrast_meta[
                "standard_error"
            ],
            "ci_low_c": contrast_meta["ci_low_c"],
            "ci_high_c": contrast_meta["ci_high_c"],
            "p_two_sided": contrast_meta["p_two_sided"],
            "p_negative": contrast_meta["p_negative"],
            "supports_negative_hypothesis": bool(
                contrast_meta["effect_c_per_0_1_shade"] < 0.0
                and contrast_meta["p_negative"] < 0.05
            ),
            "slope_p25_c_per_0_1_shade": low_meta[
                "effect_c_per_0_1_shade"
            ],
            "slope_p25_standard_error": low_meta["standard_error"],
            "p_slope_p25_negative": low_meta["p_negative"],
            "slope_p75_c_per_0_1_shade": high_meta[
                "effect_c_per_0_1_shade"
            ],
            "slope_p75_standard_error": high_meta["standard_error"],
            "p_slope_p75_negative": high_meta["p_negative"],
            "slope_change_p75_minus_p25_c_per_0_1_shade": (
                slope_change_meta["effect_c_per_0_1_shade"]
            ),
            "slope_change_standard_error": slope_change_meta[
                "standard_error"
            ],
            "p_slope_change_negative": (
                p_slope_change_negative
            ),
            "supports_increasingly_negative_slope": bool(
                slope_change_meta["effect_c_per_0_1_shade"] < 0.0
                and p_slope_change_negative < 0.05
            ),
            "supports_negative_steepening_hypothesis": bool(
                contrast_meta["effect_c_per_0_1_shade"] < 0.0
                and contrast_meta["p_negative"] < 0.05
                and low_meta["effect_c_per_0_1_shade"] < 0.0
                and high_meta["effect_c_per_0_1_shade"] < 0.0
                and slope_change_meta[
                    "effect_c_per_0_1_shade"
                ] < 0.0
                and p_slope_change_negative < 0.05
            ),
            "supports_negative_relationship": bool(
                contrast_meta["effect_c_per_0_1_shade"] < 0.0
                and contrast_meta["p_negative"] < 0.05
            ),
            "supports_joint_hypothesis": bool(
                contrast_meta["effect_c_per_0_1_shade"] < 0.0
                and contrast_meta["p_negative"] < 0.05
                and low_meta["effect_c_per_0_1_shade"] < 0.0
                and high_meta["effect_c_per_0_1_shade"] < 0.0
                and slope_change_meta[
                    "effect_c_per_0_1_shade"
                ] < 0.0
                and p_slope_change_negative < 0.05
            ),
            "contrast_tau_squared": contrast_meta["tau_squared"],
            "contrast_i_squared_pct": contrast_meta[
                "i_squared_pct"
            ],
            "contrast_prediction_low_c": contrast_meta[
                "prediction_low_c"
            ],
            "contrast_prediction_high_c": contrast_meta[
                "prediction_high_c"
            ],
            "meta_method": contrast_meta["meta_method"],
            "slope_change_tau_squared": slope_change_meta[
                "tau_squared"
            ],
            "slope_change_i_squared_pct": slope_change_meta[
                "i_squared_pct"
            ],
            "slope_change_prediction_low_c": slope_change_meta[
                "prediction_low_c"
            ],
            "slope_change_prediction_high_c": slope_change_meta[
                "prediction_high_c"
            ],
        }
        city_results["contrast_tau_squared"] = np.nan
        city_results["contrast_i_squared_pct"] = np.nan
        city_results["slope_change_tau_squared"] = np.nan
        city_results["slope_change_i_squared_pct"] = np.nan
        city_results["contrast_prediction_low_c"] = np.nan
        city_results["contrast_prediction_high_c"] = np.nan
        city_results["slope_change_prediction_low_c"] = np.nan
        city_results["slope_change_prediction_high_c"] = np.nan
        city_results["meta_method"] = ""
        result_frames.append(
            pd.concat(
                [city_results, pd.DataFrame([pooled])],
                ignore_index=True,
                sort=False,
            )
        )
    results = pd.concat(result_frames, ignore_index=True, sort=False)
    results.to_csv(
        config.output_directory / "temperature_hypothesis_tests.csv",
        index=False,
    )
    return results


def evaluate_bayer_hypothesis(
    config: ThermalConfig,
) -> pd.DataFrame:
    project_root = config.source_path.parent.parent
    source_directory = (
        project_root
        / "results"
        / "bayer_sensitivity"
        / "total_dose_accuracy"
    )
    required = {
        "accuracy_summary": "total_dose_accuracy_summary.csv",
        "equivalence": "total_dose_equivalence_tests.csv",
        "method_comparison": "total_dose_method_comparisons.csv",
        "resolution_robustness": (
            "total_dose_resolution_robustness.csv"
        ),
    }
    missing = [
        filename
        for filename in required.values()
        if not (source_directory / filename).exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Run scripts/run_bayer_sensitivity.py before thermal "
            f"analysis. Missing: {missing}"
        )
    frames = []
    for test_family, filename in required.items():
        frame = pd.read_csv(source_directory / filename)
        frame.insert(0, "test_family", test_family)
        frames.append(frame)
    tests = pd.concat(frames, ignore_index=True, sort=False)
    tests["reference"] = "controlled_high_resolution_shadow"
    tests.to_csv(
        config.output_directory / "bayer_hypothesis_comparisons.csv",
        index=False,
    )
    return tests


def _weighted_regression(
    y: np.ndarray,
    x: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    valid = (
        np.isfinite(y)
        & np.all(np.isfinite(x), axis=1)
        & np.isfinite(weights)
        & (weights > 0.0)
    )
    y_valid = y[valid]
    x_valid = x[valid]
    weight_valid = weights[valid]
    if len(y_valid) <= x.shape[1] + 5:
        return (
            np.full(x.shape[1], np.nan),
            np.full(x.shape[1], np.nan),
            float(len(y_valid)),
        )
    square_root_weight = np.sqrt(weight_valid)
    weighted_x = x_valid * square_root_weight[:, None]
    weighted_y = y_valid * square_root_weight
    coefficients, _, _, _ = np.linalg.lstsq(
        weighted_x,
        weighted_y,
        rcond=None,
    )
    residual = y_valid - x_valid @ coefficients
    degrees_freedom = max(len(y_valid) - x_valid.shape[1], 1)
    variance = float(
        np.sum(weight_valid * residual**2) / degrees_freedom
    )
    covariance = variance * np.linalg.pinv(weighted_x.T @ weighted_x)
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    return coefficients, standard_errors, float(len(y_valid))


def estimate_daily_shade_slopes(
    config: ThermalConfig,
    daily_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import statsmodels.api as sm
    from scipy.stats import norm

    rows = []
    for city in configured_cities(config, require_daily_shade=True):
        data = _load_city_array(
            config.output_directory
            / f"{city.slug}_daily_thermal_2019.npz"
        )
        dates = pd.to_datetime(data["date"].astype(str))
        weights = data["city_fraction"].astype(float)
        shade_daily = data["shade_daily"].astype(float)
        covariate_arrays = {
            "built_fraction": data["built_fraction"].astype(float),
            "building_height_m": data["building_height_m"].astype(float),
            "canopy_fraction": data["canopy_fraction"].astype(float),
            "vegetation_height_m": data[
                "vegetation_height_m"
            ].astype(float),
            "lai": data["lai"].astype(float),
            "terrain_height_m": data["terrain_height_m"].astype(float),
            "longitude": data["longitude"].astype(float),
            "latitude": data["latitude"].astype(float),
        }
        covariate_arrays.update(
            _building_geometry_proxies(
                covariate_arrays["built_fraction"],
                covariate_arrays["building_height_m"],
            )
        )
        standardized = {
            name: _zscore(values, weights)
            for name, values in covariate_arrays.items()
        }
        values = data["lst_c"].astype(float)
        for day_index, date in enumerate(dates):
            shade = shade_daily[day_index]
            unadjusted_x = np.column_stack(
                [np.ones(len(shade)), shade]
            )
            spatial_adjusted_x = np.column_stack(
                [
                    np.ones(len(shade)),
                    shade,
                    standardized["longitude"],
                    standardized["latitude"],
                    standardized["longitude"] ** 2,
                    standardized["latitude"] ** 2,
                    (
                        standardized["longitude"]
                        * standardized["latitude"]
                    ),
                ]
            )
            morphology_adjusted_x = np.column_stack(
                [
                    np.ones(len(shade)),
                    shade,
                    standardized["built_fraction"],
                    standardized["building_height_m"],
                    standardized["building_volume_density"],
                    standardized["building_surface_density"],
                    standardized["canopy_fraction"],
                    standardized["vegetation_height_m"],
                    standardized["lai"],
                    standardized["terrain_height_m"],
                    standardized["longitude"],
                    standardized["latitude"],
                    standardized["longitude"] ** 2,
                    standardized["latitude"] ** 2,
                    (
                        standardized["longitude"]
                        * standardized["latitude"]
                    ),
                ]
            )
            for model_name, design in (
                ("unadjusted", unadjusted_x),
                ("spatial_adjusted", spatial_adjusted_x),
                ("morphology_adjusted", morphology_adjusted_x),
            ):
                coefficients, standard_errors, n_pixels = (
                    _weighted_regression(
                        values[day_index],
                        design,
                        weights,
                    )
                )
                rows.append(
                    {
                        "date": date,
                        "city": city.name,
                        "slug": city.slug,
                        "metric": "LST",
                        "model": model_name,
                        "n_pixels": int(n_pixels),
                        "slope_c_per_unit_shade": coefficients[1],
                        "slope_se": standard_errors[1],
                        "slope_c_per_0_1_shade": (
                            coefficients[1] * 0.1
                        ),
                    }
                )
    slopes = pd.DataFrame(rows).merge(
        daily_summary,
        on=["date", "city", "slug"],
        how="left",
        validate="many_to_one",
    )
    slopes.to_csv(
        config.output_directory / "daily_shade_slopes.csv",
        index=False,
    )
    effects = []
    weather_adjusted = []
    for keys, frame in slopes.groupby(
        ["city", "metric", "model"],
        sort=False,
    ):
        city, metric, model_name = keys
        specifications = {
            "season_only": ["season_sin", "season_cos"],
            "weather_adjusted": [
                "ssrd_z",
                "tcc_z",
                "wind_z",
                "log1p_precip_z",
                "season_sin",
                "season_cos",
            ],
        }
        base_columns = [
            "slope_c_per_0_1_shade",
            "ssrd_mj_m2_day",
            "tcc_fraction",
            "wind_speed_m_s",
            "precip_source_native",
            "date",
            "n_pixels",
        ]
        for adjustment, columns in specifications.items():
            selected_columns = list(base_columns)
            model_frame = frame[selected_columns].replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()
            if len(model_frame) < 30:
                continue
            day_of_year = model_frame["date"].dt.dayofyear.to_numpy(
                float
            )
            predictors = pd.DataFrame(index=model_frame.index)
            predictors["ssrd_z"] = model_frame["ssrd_mj_m2_day"]
            predictors["tcc_z"] = model_frame["tcc_fraction"]
            predictors["wind_z"] = model_frame["wind_speed_m_s"]
            predictors["log1p_precip_z"] = np.log1p(
                model_frame["precip_source_native"].clip(lower=0.0)
            )
            predictors["season_sin"] = np.sin(
                2.0 * np.pi * day_of_year / 365.25
            )
            predictors["season_cos"] = np.cos(
                2.0 * np.pi * day_of_year / 365.25
            )
            for column in predictors.columns:
                values = predictors[column].to_numpy(float)
                scale = float(np.nanstd(values))
                predictors[column] = values - float(np.nanmean(values))
                if scale > 1e-12:
                    predictors[column] = predictors[column] / scale
            design = pd.DataFrame(
                {"intercept": np.ones(len(model_frame))},
                index=model_frame.index,
            )
            for column in columns:
                design[column] = predictors[column]
            fitted = sm.WLS(
                model_frame["slope_c_per_0_1_shade"],
                design,
                weights=np.sqrt(model_frame["n_pixels"]),
            ).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
            mean_effect = float(fitted.params["intercept"])
            mean_standard_error = float(fitted.bse["intercept"])
            z_score = mean_effect / max(mean_standard_error, 1e-12)
            weather_adjusted.append(
                {
                    "scope": "city",
                    "city": city,
                    "metric": metric,
                    "spatial_model": model_name,
                    "adjustment": adjustment,
                    "n_days": len(model_frame),
                    "effect_c_per_0_1_shade": mean_effect,
                    "standard_error": mean_standard_error,
                    "ci_low_c": (
                        mean_effect - 1.96 * mean_standard_error
                    ),
                    "ci_high_c": (
                        mean_effect + 1.96 * mean_standard_error
                    ),
                    "p_two_sided": float(
                        2.0 * (1.0 - norm.cdf(abs(z_score)))
                    ),
                    "p_negative": float(norm.cdf(z_score)),
                    "supports_negative_hypothesis": bool(
                        mean_effect < 0.0
                        and norm.cdf(z_score) < 0.05
                    ),
                    "condition_number": float(
                        np.linalg.cond(design.to_numpy(float))
                    ),
                    "tau_squared": np.nan,
                    "i_squared_pct": np.nan,
                    "q_statistic": np.nan,
                }
            )
    effects_frame = pd.DataFrame(effects)
    weather_frame = pd.DataFrame(weather_adjusted)
    pooled_rows = []
    for keys, frame in weather_frame.groupby(
        ["metric", "spatial_model", "adjustment"],
        sort=False,
    ):
        metric, spatial_model, adjustment = keys
        pooled = _random_effects_meta(
            frame["effect_c_per_0_1_shade"].to_numpy(float),
            frame["standard_error"].to_numpy(float),
        )
        pooled_rows.append(
            {
                "scope": "random_effects_meta",
                "city": "Pooled cities",
                "metric": metric,
                "spatial_model": spatial_model,
                "adjustment": adjustment,
                "n_days": int(frame["n_days"].sum()),
                **pooled,
                "supports_negative_hypothesis": bool(
                    pooled["effect_c_per_0_1_shade"] < 0.0
                    and pooled["p_negative"] < 0.05
                ),
                "condition_number": np.nan,
            }
        )
    weather_frame = pd.concat(
        [weather_frame, pd.DataFrame(pooled_rows)],
        ignore_index=True,
    )
    weather_frame.to_csv(
        config.output_directory
        / "weather_adjusted_daily_shade_effects.csv",
        index=False,
    )
    return slopes, effects_frame, weather_frame


def _figure_style():
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(
        style="white",
        rc={
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "axes.grid": False,
            "text.color": "#1F2430",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "font.family": "sans-serif",
        },
    )
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"


def save_dose_response_figure(
    curves: pd.DataFrame,
    pixels: pd.DataFrame,
    metric: str,
    path: Path,
    *,
    period: str = "annual",
) -> Path:
    import matplotlib.pyplot as plt

    _figure_style()
    from matplotlib.lines import Line2D

    cities = list(pixels["city"].drop_duplicates())
    n_columns = 2
    n_rows = int(math.ceil(len(cities) / n_columns))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(13, 4.8 * n_rows),
        sharey=False,
        squeeze=False,
    )
    unadjusted_color = "#7A828F"
    primary_color = "#5477C4"
    morphology_color = "#CC6F47"
    outcome_columns = {
        ("LST", "annual"): "lst_mean_c",
        ("LST", "hot_days"): "lst_hot_mean_c",
    }
    exposure_columns = {
        "annual": "shade_annual",
        "hot_days": "shade_hot",
    }
    period_labels = {
        "annual": "Annual",
        "hot_days": "Hot-day",
    }
    exposure_labels = {
        "annual": "Annual radiation-weighted shade fraction",
        "hot_days": "Hot-day radiation-weighted shade fraction",
    }
    outcome = outcome_columns[(metric, period)]
    exposure = exposure_columns[period]
    subset = curves[
        (curves["metric"] == metric)
        & (curves["period"] == period)
    ]
    for axis, city in zip(axes.flat, cities):
        for model_name, color, line_style in (
            ("unadjusted", unadjusted_color, ":"),
            ("spatial_adjusted", primary_color, "-"),
            ("morphology_adjusted", morphology_color, "--"),
        ):
            city_curve = subset[
                (subset["city"] == city)
                & (subset["model"] == model_name)
            ]
            axis.fill_between(
                city_curve["shade_mean"],
                city_curve["ci_low_c"],
                city_curve["ci_high_c"],
                color=color,
                alpha=0.10,
                linewidth=0,
            )
            axis.plot(
                city_curve["shade_mean"],
                city_curve["prediction_c"],
                color=color,
                linewidth=2.0,
                linestyle=line_style,
            )
        city_pixels = pixels[
            (pixels["city"] == city)
            & pixels[outcome].notna()
        ].copy()
        city_pixels["shade_exposure"] = city_pixels[exposure]
        city_pixels["shade_bin"] = pd.qcut(
            city_pixels["shade_exposure"],
            q=10,
            duplicates="drop",
        )
        binned = (
            city_pixels.groupby("shade_bin", observed=True)
            .apply(
                lambda frame: pd.Series(
                    {
                        "shade": np.average(
                            frame["shade_exposure"],
                            weights=frame["city_fraction"],
                        ),
                        "temperature": np.average(
                            frame[outcome],
                            weights=frame["city_fraction"],
                        ),
                    }
                ),
                include_groups=False,
            )
            .reset_index(drop=True)
        )
        axis.scatter(
            binned["shade"],
            binned["temperature"],
            s=28,
            facecolor="#FFFFFF",
            edgecolor="#7A828F",
            linewidth=1.2,
            zorder=3,
        )
        axis.set_title(city, loc="left", fontsize=13, fontweight="bold")
        axis.set_xlabel(exposure_labels[period])
        axis.set_ylabel(
            f"{period_labels[period]} mean {metric} (deg C)"
        )
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.flat[len(cities):]:
        axis.set_visible(False)
    figure.suptitle(
        (
            f"{period_labels[period]} spatial shade-{metric} "
            "response curves"
        ),
        x=0.08,
        y=0.98,
        ha="left",
        fontsize=18,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.945,
        (
            "Cubic splines with spatial-block robust 95% intervals. "
            "Open points are unadjusted shade-decile means."
        ),
        color="#6F768A",
        fontsize=10.5,
    )
    figure.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=unadjusted_color,
                linewidth=2,
                linestyle=":",
                label="Unadjusted association",
            ),
            Line2D(
                [0],
                [0],
                color=primary_color,
                linewidth=2,
                label="Primary spatial-adjusted total association",
            ),
            Line2D(
                [0],
                [0],
                color=morphology_color,
                linewidth=2,
                linestyle="--",
                label="Morphology-adjusted sensitivity",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#FFFFFF",
                markeredgecolor="#7A828F",
                label="Observed shade-decile mean",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.58, 0.925),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    figure.tight_layout(rect=(0.04, 0.04, 0.98, 0.88))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=600)
    plt.close(figure)
    return path


def save_contrast_figure(
    contrasts: pd.DataFrame,
    path: Path,
    *,
    period: str = "annual",
    metrics: tuple[str, ...] = ("LST",),
) -> Path:
    import matplotlib.pyplot as plt

    _figure_style()
    frame = contrasts[
        (contrasts["period"] == period)
        & (contrasts["model"] == "spatial_adjusted")
        & (contrasts["metric"].isin(metrics))
    ].copy()
    frame["label"] = frame["city"] + " - " + frame["metric"]
    frame = frame.sort_values(
        ["metric", "delta_p90_minus_p10_c"]
    ).reset_index(drop=True)
    colors = {
        "LST": "#CC6F47",
    }
    figure, axis = plt.subplots(figsize=(10, 6.5))
    positions = np.arange(len(frame))
    for index, row in frame.iterrows():
        axis.plot(
            [row["ci_low_c"], row["ci_high_c"]],
            [index, index],
            color=colors[row["metric"]],
            linewidth=1.5,
        )
        axis.scatter(
            row["delta_p90_minus_p10_c"],
            index,
            s=48,
            color=colors[row["metric"]],
            edgecolor="#1F2430",
            linewidth=0.5,
            zorder=3,
        )
    axis.axvline(0.0, color="#464C55", linewidth=1.0)
    axis.set_yticks(positions, frame["label"])
    axis.set_xlabel(
        "Predicted temperature difference: shade P90 minus P10 (deg C)"
    )
    axis.set_ylabel("")
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title(
        (
            "Annual temperature contrast across the shade gradient"
            if period == "annual"
            else "Hot-day temperature contrast across the shade gradient"
        ),
        loc="left",
        fontsize=17,
        fontweight="bold",
        pad=28,
    )
    axis.text(
        0.0,
        1.02,
        (
            "Primary spatial-adjusted models; negative values mean cooler "
            "conditions at higher modeled shade."
        ),
        transform=axis.transAxes,
        color="#6F768A",
        fontsize=10.5,
        va="bottom",
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=600)
    plt.close(figure)
    return path


def save_model_adjustment_comparison_figure(
    contrasts: pd.DataFrame,
    path: Path,
    *,
    period: str = "annual",
) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _figure_style()
    frame = contrasts[
        (contrasts["period"] == period)
        & (contrasts["metric"] == "LST")
        & contrasts["model"].isin(
            ["spatial_adjusted", "morphology_adjusted"]
        )
    ].copy()
    model_labels = {
        "spatial_adjusted": "Spatial adjusted",
        "morphology_adjusted": "Building-environment adjusted",
    }
    colors = {
        "spatial_adjusted": "#5477C4",
        "morphology_adjusted": "#CC6F47",
    }
    city_order = frame["city"].drop_duplicates().tolist()
    y_base = np.arange(len(city_order), dtype=float)[::-1]
    offsets = {
        "spatial_adjusted": 0.12,
        "morphology_adjusted": -0.12,
    }
    figure, axis = plt.subplots(figsize=(9.8, 6.2))
    for model_name in ("spatial_adjusted", "morphology_adjusted"):
        model_frame = (
            frame[frame["model"] == model_name]
            .set_index("city")
            .reindex(city_order)
        )
        y = y_base + offsets[model_name]
        for position, (_, row) in zip(y, model_frame.iterrows()):
            axis.plot(
                [row["ci_low_c"], row["ci_high_c"]],
                [position, position],
                color=colors[model_name],
                linewidth=2.0,
                alpha=0.92,
            )
        axis.scatter(
            model_frame["delta_p90_minus_p10_c"],
            y,
            s=58,
            color=colors[model_name],
            edgecolor="#464C55",
            linewidth=0.7,
            zorder=3,
        )
    axis.axvline(0.0, color="#464C55", linewidth=1.0)
    axis.set_yticks(y_base, city_order)
    axis.set_xlabel(
        "Annual LST contrast: shade P90 minus P10 (deg C)"
    )
    figure.suptitle(
        "Effect of controlling building environment",
        x=0.08,
        y=0.975,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.905,
        (
            "Negative values indicate lower annual LST at higher "
            "shade.\nControls: built fraction/height, volume/surface "
            "density, LAI, vegetation height, canopy and terrain."
        ),
        color="#6F768A",
        fontsize=9.8,
        va="top",
    )
    figure.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color=colors[model_name],
                markerfacecolor=colors[model_name],
                markeredgecolor="#464C55",
                linewidth=2.0,
                label=label,
            )
            for model_name, label in model_labels.items()
        ],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.02),
        ncol=2,
    )
    axis.spines[["top", "right", "left"]].set_visible(False)
    figure.tight_layout(rect=(0.04, 0.12, 0.98, 0.78))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=600)
    plt.close(figure)
    return path


def save_weather_adjusted_effect_figure(
    weather_effects: pd.DataFrame,
    path: Path,
) -> Path:
    import matplotlib.pyplot as plt

    _figure_style()
    frame = weather_effects[
        (weather_effects["metric"] == "LST")
        & (weather_effects["spatial_model"] == "spatial_adjusted")
        & (weather_effects["adjustment"] == "weather_adjusted")
    ].copy()
    city_order = (
        frame.loc[frame["scope"] == "city", "city"].drop_duplicates().tolist()
        + ["Pooled cities"]
    )
    frame["city"] = pd.Categorical(
        frame["city"],
        categories=city_order,
        ordered=True,
    )
    frame = frame.sort_values("city")
    positions = np.arange(len(frame))[::-1]
    colors = [
        "#CC6F47" if scope == "random_effects_meta" else "#5477C4"
        for scope in frame["scope"]
    ]
    figure, axis = plt.subplots(figsize=(9.5, 5.8))
    for position, (_, row), color in zip(
        positions,
        frame.iterrows(),
        colors,
    ):
        axis.errorbar(
            row["effect_c_per_0_1_shade"],
            position,
            xerr=np.array(
                [
                    [
                        row["effect_c_per_0_1_shade"]
                        - row["ci_low_c"]
                    ],
                    [
                        row["ci_high_c"]
                        - row["effect_c_per_0_1_shade"]
                    ],
                ]
            ),
            fmt="none",
            ecolor=color,
            elinewidth=2.0,
            capsize=4,
            capthick=1.4,
        )
    axis.scatter(
        frame["effect_c_per_0_1_shade"],
        positions,
        s=[
            90 if scope == "random_effects_meta" else 58
            for scope in frame["scope"]
        ],
        color=colors,
        edgecolor="#464C55",
        linewidth=0.7,
        zorder=3,
    )
    axis.axvline(0.0, color="#464C55", linewidth=1.0)
    axis.set_yticks(positions, frame["city"].astype(str))
    axis.set_xlabel(
        "Weather-adjusted daily LST slope per 0.1 shade (deg C)"
    )
    figure.suptitle(
        "Daily shade-LST association at mean weather conditions",
        x=0.08,
        y=0.98,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.925,
        (
            "HAC 95% confidence intervals; controls: SSRD, wind, "
            "cloud cover, log precipitation and annual cycle"
        ),
        color="#6F768A",
        fontsize=10,
    )
    axis.spines[["top", "right", "left"]].set_visible(False)
    figure.tight_layout(rect=(0.03, 0.03, 0.98, 0.88))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=600)
    plt.close(figure)
    return path


def save_hypothesis_summary_figure(
    bayer_tests: pd.DataFrame,
    temperature_tests: pd.DataFrame,
    path: Path,
) -> Path:
    import matplotlib.pyplot as plt

    _figure_style()
    figure, axes = plt.subplots(1, 2, figsize=(14, 6.5))

    bayer_frame = bayer_tests[
        bayer_tests["test_family"] == "accuracy_summary"
    ].copy()
    bayer_frame["resolution_m"] = pd.to_numeric(
        bayer_frame["resolution_m"],
        errors="coerce",
    )
    method_order = [
        "bayer",
        "blue_noise",
        "threshold",
        "bernoulli_ensemble",
        "continuous",
    ]
    colors = {
        "bayer": "#2E4780",
        "blue_noise": "#168486",
        "threshold": "#CC6F47",
        "bernoulli_ensemble": "#5E9C76",
        "continuous": "#9A7CB5",
    }
    for method in method_order:
        method_frame = bayer_frame[
            bayer_frame["method"] == method
        ].sort_values("resolution_m")
        axes[0].plot(
            method_frame["resolution_m"],
            method_frame["mean_absolute_total_dose_error"],
            marker="o",
            linewidth=2.0,
            color=colors[method],
            label=method.replace("_", " ").title(),
        )
    margin = float(
        bayer_frame["equivalence_margin_absolute"].dropna().iloc[0]
    )
    axes[0].axhline(
        margin,
        color="#464C55",
        linewidth=1.0,
        linestyle="--",
    )
    axes[0].set_xticks([5, 25, 50, 100])
    axes[0].set_xlabel("Subgrid resolution (m)")
    axes[0].set_ylabel("Mean absolute city-wide dose error")
    axes[0].set_title(
        "H1: city-wide shade-dose accuracy",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    axes[0].legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
    )
    axes[0].spines[["top", "right"]].set_visible(False)

    temperature_frame = temperature_tests[
        temperature_tests["period"] == "annual"
    ].copy()
    temperature_frame["display"] = temperature_frame["city"].replace(
        {"Pooled cities": "Pooled random effects"}
    )
    display_order = (
        temperature_frame.loc[
            temperature_frame["scope"] == "city",
            "display",
        ].drop_duplicates().tolist()
        + ["Pooled random effects"]
    )
    temperature_frame = (
        temperature_frame.set_index("display")
        .reindex(display_order)
        .reset_index()
    )
    y_positions = np.arange(len(temperature_frame))
    for index, row in temperature_frame.iterrows():
        is_pooled = row["scope"] == "random_effects_meta"
        color = "#2E4780" if is_pooled else "#5477C4"
        axes[1].plot(
            [row["ci_low_c"], row["ci_high_c"]],
            [index, index],
            color=color,
            linewidth=2.0 if is_pooled else 1.4,
        )
        axes[1].scatter(
            row["delta_p90_minus_p10_c"],
            index,
            s=65 if is_pooled else 45,
            color=color,
            edgecolor="#1F2430",
            linewidth=0.6,
            zorder=3,
            label=(
                "P90-P10 temperature contrast"
                if index == 0
                else None
            ),
        )
        slope_change = row[
            "slope_change_p75_minus_p25_c_per_0_1_shade"
        ]
        slope_change_se = row[
            "slope_change_standard_error"
        ]
        axes[1].plot(
            [
                slope_change - 1.96 * slope_change_se,
                slope_change + 1.96 * slope_change_se,
            ],
            [index + 0.18, index + 0.18],
            color="#CC6F47",
            linewidth=2.0 if is_pooled else 1.4,
        )
        axes[1].scatter(
            slope_change,
            index + 0.18,
            marker="s",
            s=60 if is_pooled else 40,
            color="#CC6F47",
            edgecolor="#1F2430",
            linewidth=0.6,
            zorder=3,
            label=(
                "Slope change (P75 minus P25)"
                if index == 0
                else None
            ),
        )
    axes[1].axvline(0.0, color="#464C55", linewidth=1.0)
    axes[1].set_yticks(y_positions, display_order)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Annual LST response (deg C)")
    axes[1].set_title(
        "H2: negative response and decreasing slope",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    axes[1].legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=1,
    )
    axes[1].spines[["top", "right"]].set_visible(False)

    figure.suptitle(
        "Pre-specified hypothesis tests for Bayer shading and temperature",
        x=0.07,
        y=0.98,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    figure.text(
        0.07,
        0.935,
        (
            "H1 margin is 0.02 absolute shade dose. For H2, negative "
            "temperature contrast and negative slope change support "
            "the joint hypothesis."
        ),
        color="#6F768A",
        fontsize=10.5,
    )
    figure.tight_layout(rect=(0.04, 0.13, 0.98, 0.89))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=600)
    plt.close(figure)
    return path


def _remove_obsolete_non_lst_outputs(config: ThermalConfig) -> None:
    for name in (
        "city_daily_mrt_2019.csv",
        "mrt_effect_modification.csv",
        "mrt_effect_modification.png",
        "mrt_effect_modification.tif",
        "shade_t2m_annual_dose_response.png",
        "shade_t2m_annual_dose_response.tif",
        "shade_t2m_dose_response.png",
        "shade_t2m_dose_response.tif",
    ):
        path = config.output_directory / name
        if path.exists():
            path.unlink()


def run_thermal_dose_response(
    config: ThermalConfig,
    *,
    extract: bool = False,
) -> dict[str, Any]:
    _remove_obsolete_non_lst_outputs(config)
    cities = configured_cities(config, require_daily_shade=True)
    expected = [
        config.output_directory
        / f"{city.slug}_daily_thermal_2019.npz"
        for city in cities
    ]
    support_path = config.output_directory / "city_spatial_support.csv"
    audit_path = config.output_directory / "source_audit.csv"
    shade_audit_path = (
        config.output_directory / "daily_shade_source_audit.csv"
    )
    dynamic_arrays_ready = True
    for path in expected:
        if not path.exists():
            dynamic_arrays_ready = False
            break
        with np.load(path) as source:
            if not {
                "shade_daily",
                "shade_daily_raw",
                "incoming_daily_j_m2",
                "shade_annual",
                "incoming_energy_city_daily_median_j_m2",
            }.issubset(source.files):
                dynamic_arrays_ready = False
                break
            if "t2m_c" in source.files:
                dynamic_arrays_ready = False
                break
    needs_extraction = (
        extract
        or not dynamic_arrays_ready
        or not support_path.exists()
        or not audit_path.exists()
        or not shade_audit_path.exists()
    )
    if needs_extraction:
        audit = audit_thermal_sources(config)
        shade_audit = audit_daily_shade_sources(config)
        support, _ = prepare_thermal_inputs(config)
    else:
        audit = pd.read_csv(
            audit_path,
            parse_dates=["first_date", "last_date"],
        )
        support = pd.read_csv(support_path)
        shade_audit = pd.read_csv(shade_audit_path)
    weather_controls, weather_audit = load_daily_weather_controls(
        config
    )
    pixels, daily = build_pixel_summary(
        config,
        weather_controls,
    )
    curves, contrasts = fit_dose_response_models(config, pixels)
    energy_threshold_sensitivity = fit_energy_threshold_sensitivity(
        config,
        pixels,
    )
    bayer_tests = evaluate_bayer_hypothesis(config)
    linear_temperature_tests = fit_primary_temperature_hypothesis(
        config,
        pixels,
    )
    temperature_tests = fit_temperature_shape_hypothesis(
        config,
        contrasts,
    )
    slopes, effects, weather_effects = estimate_daily_shade_slopes(
        config,
        daily,
    )
    figure_paths = [
        save_dose_response_figure(
            curves,
            pixels,
            "LST",
            config.output_directory / "shade_lst_dose_response.png",
            period="annual",
        ),
        save_dose_response_figure(
            curves,
            pixels,
            "LST",
            config.output_directory
            / "shade_lst_annual_dose_response.png",
            period="annual",
        ),
        save_dose_response_figure(
            curves,
            pixels,
            "LST",
            config.output_directory
            / "shade_lst_hot_day_sensitivity.png",
            period="hot_days",
        ),
        save_contrast_figure(
            contrasts,
            config.output_directory / "shade_temperature_contrasts.png",
            period="annual",
            metrics=("LST",),
        ),
        save_contrast_figure(
            contrasts,
            config.output_directory
            / "shade_lst_annual_temperature_contrasts.png",
            period="annual",
            metrics=("LST",),
        ),
        save_contrast_figure(
            contrasts,
            config.output_directory
            / "shade_lst_hot_day_temperature_contrasts.png",
            period="hot_days",
            metrics=("LST",),
        ),
        save_model_adjustment_comparison_figure(
            contrasts,
            config.output_directory
            / "shade_lst_annual_model_adjustment_comparison.png",
            period="annual",
        ),
        save_weather_adjusted_effect_figure(
            weather_effects,
            config.output_directory
            / "weather_adjusted_daily_shade_effects.png",
        ),
        save_hypothesis_summary_figure(
            bayer_tests,
            temperature_tests,
            config.output_directory / "hypothesis_summary.png",
        ),
    ]
    return {
        "audit": audit,
        "shade_audit": shade_audit,
        "support": support,
        "weather_controls": weather_controls,
        "weather_audit": weather_audit,
        "pixels": pixels,
        "daily": daily,
        "curves": curves,
        "contrasts": contrasts,
        "energy_threshold_sensitivity": energy_threshold_sensitivity,
        "bayer_tests": bayer_tests,
        "temperature_tests": temperature_tests,
        "linear_temperature_tests": linear_temperature_tests,
        "slopes": slopes,
        "effects": effects,
        "weather_effects": weather_effects,
        "figures": figure_paths,
    }
