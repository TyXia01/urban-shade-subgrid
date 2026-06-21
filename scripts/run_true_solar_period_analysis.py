from __future__ import annotations

import argparse
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from urban_shade.location import load_city_boundary, load_location_config  # noqa: E402
from urban_shade.thermal_response import load_thermal_config  # noqa: E402
from urban_shade.cartography import reproject_blocking_to_wgs84  # noqa: E402


PERIOD_WINDOWS = OrderedDict(
    [
        ("morning", (8.0, 11.0)),
        ("midday", (11.0, 14.0)),
        ("evening", (14.0, 17.0)),
    ]
)

COMPONENT_SPECS = OrderedDict(
    [
        ("total", ("Total shade", "combined_blocked")),
        ("building", ("Building shade", "building_blocked")),
        ("vegetation", ("Vegetation shade", "vegetation_blocked")),
        ("overlap", ("Building-vegetation overlap", "building_vegetation_joint")),
    ]
)


def set_geo_environment() -> None:
    conda_env = os.environ.get("CUPY_ENV_PREFIX") or os.environ.get("CONDA_PREFIX", "")
    conda_prefix = Path(conda_env) if conda_env else Path("__missing_cupy_env__")
    if conda_prefix.exists():
        os.environ.setdefault("CONDA_PREFIX", str(conda_prefix))
        for key, relative in {
            "GDAL_DATA": ("Library", "share", "gdal"),
            "PROJ_LIB": ("Library", "share", "proj"),
        }.items():
            candidate = conda_prefix.joinpath(*relative)
            if candidate.exists():
                os.environ.setdefault(key, str(candidate))


def true_solar_minutes(times: pd.DatetimeIndex, lon_deg: float) -> np.ndarray:
    doy = times.dayofyear.to_numpy(dtype=np.float64)
    utc_hour = (
        times.hour.to_numpy(dtype=np.float64)
        + times.minute.to_numpy(dtype=np.float64) / 60.0
        + times.second.to_numpy(dtype=np.float64) / 3600.0
    )
    gamma = 2.0 * math.pi / 365.0 * (doy - 1.0 + (utc_hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    return np.mod(utc_hour * 60.0 + eqtime + 4.0 * lon_deg, 1440.0)


def solar_position_deg(
    times: pd.DatetimeIndex,
    lat_deg: float,
    lon_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    doy = times.dayofyear.to_numpy(dtype=np.float64)
    utc_hour = (
        times.hour.to_numpy(dtype=np.float64)
        + times.minute.to_numpy(dtype=np.float64) / 60.0
        + times.second.to_numpy(dtype=np.float64) / 3600.0
    )
    gamma = 2.0 * math.pi / 365.0 * (doy - 1.0 + (utc_hour - 12.0) / 24.0)
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    true_solar_min = np.mod(utc_hour * 60.0 + eqtime + 4.0 * lon_deg, 1440.0)
    hour_angle = np.radians(true_solar_min / 4.0 - 180.0)
    lat = math.radians(lat_deg)
    sin_elev = (
        math.sin(lat) * np.sin(decl)
        + math.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    )
    sin_elev = np.clip(sin_elev, -1.0, 1.0)
    elevation = np.arcsin(sin_elev)
    cos_elev = np.maximum(np.cos(elevation), 1e-10)
    sin_az = -np.cos(decl) * np.sin(hour_angle) / cos_elev
    cos_az = (np.sin(decl) - math.sin(lat) * sin_elev) / (
        cos_elev * max(math.cos(lat), 1e-10)
    )
    azimuth = np.arctan2(sin_az, cos_az)
    return (np.degrees(azimuth) + 360.0) % 360.0, np.degrees(elevation)


def direction_vectors(azimuth_deg: np.ndarray, elevation_deg: np.ndarray) -> np.ndarray:
    az = np.radians(azimuth_deg.astype(float))
    el = np.radians(elevation_deg.astype(float))
    cos_el = np.cos(el)
    return np.column_stack(
        [
            cos_el * np.sin(az),
            cos_el * np.cos(az),
            np.sin(el),
        ]
    )


def read_ssrd_series(path: Path, lat: float, lon: float) -> tuple[pd.DatetimeIndex, np.ndarray, str]:
    import xarray as xr

    dataset = xr.open_dataset(path, decode_times=False, cache=False, engine="netcdf4")
    try:
        candidates = ("ssrd", "SSR", "ssr", "surface_solar_radiation_downwards")
        name = next(item for item in candidates if item in dataset.data_vars)
        da = dataset[name]
        lat_name = "latitude" if "latitude" in da.dims else "lat"
        lon_name = "longitude" if "longitude" in da.dims else "lon"
        time_name = "valid_time" if "valid_time" in da.dims else "time"
        grid_lons = dataset[lon_name].values
        target_lon = lon % 360.0 if np.nanmin(grid_lons) >= 0.0 else lon
        values = da.sel(
            {lat_name: lat, lon_name: target_lon},
            method="nearest",
        ).values.astype(np.float64)
        times_raw = dataset[time_name].values
        units = str(dataset[time_name].attrs.get("units", ""))
        if "since 1970-01-01" in units:
            times = pd.to_datetime(times_raw, unit="s", utc=False)
        else:
            times = pd.to_datetime(times_raw)
        values = np.nan_to_num(values, nan=0.0, posinf=8.0e6, neginf=0.0)
        units_radiation = str(da.attrs.get("units", ""))
        if units_radiation.lower().replace(" ", "") in {
            "wm**-2",
            "wm-2",
            "w/m2",
            "wm^-2",
        }:
            values = values * 3600.0
        return pd.DatetimeIndex(times), np.clip(values, 0.0, 8.0e6), units_radiation
    finally:
        dataset.close()


def nearest_direction_index(
    solar_azimuth: np.ndarray,
    solar_elevation: np.ndarray,
    direction_azimuth: np.ndarray,
    direction_elevation: np.ndarray,
) -> np.ndarray:
    solar = direction_vectors(solar_azimuth, solar_elevation)
    directions = direction_vectors(direction_azimuth, direction_elevation)
    # Use explicit component-wise dot products. On this Windows geospatial
    # environment a tiny BLAS-backed matrix multiply can terminate Python
    # without a traceback, while the equivalent ufunc expression is stable.
    similarity = (
        solar[:, None, 0] * directions[None, :, 0]
        + solar[:, None, 1] * directions[None, :, 1]
        + solar[:, None, 2] * directions[None, :, 2]
    )
    return np.argmax(similarity, axis=1).astype(np.int32)


def soft_direction_weight_matrix(
    solar_azimuth: np.ndarray,
    solar_elevation: np.ndarray,
    direction_azimuth: np.ndarray,
    direction_elevation: np.ndarray,
    *,
    sigma_deg: float = 18.0,
) -> np.ndarray:
    solar = direction_vectors(solar_azimuth, solar_elevation)
    directions = direction_vectors(direction_azimuth, direction_elevation)
    similarity = (
        solar[:, None, 0] * directions[None, :, 0]
        + solar[:, None, 1] * directions[None, :, 1]
        + solar[:, None, 2] * directions[None, :, 2]
    )
    similarity = np.clip(similarity, -1.0, 1.0)
    angular_distance = np.degrees(np.arccos(similarity))
    weights = np.exp(-0.5 * (angular_distance / float(sigma_deg)) ** 2)
    weights[solar_elevation <= 2.0, :] = 0.0
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(
        weights,
        total,
        out=np.zeros_like(weights, dtype=np.float64),
        where=total > 0.0,
    )


def block_direction_means(
    fields: np.ndarray,
    weights: np.ndarray,
    valid: np.ndarray,
    *,
    block_size_cells: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    fields = np.asarray(fields, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float64)
    keep = np.asarray(valid, dtype=bool) & np.isfinite(weights) & (weights > 0.0)
    rows, cols = np.where(keep)
    if len(rows) == 0:
        return np.empty((fields.shape[0], 0), dtype=np.float64), np.empty(0, dtype=np.float64)
    block_rows = rows // int(block_size_cells)
    block_cols = cols // int(block_size_cells)
    n_block_cols = int(block_cols.max()) + 1
    block_id = block_rows * n_block_cols + block_cols
    n_blocks = int(block_id.max()) + 1
    denominator_full = np.bincount(
        block_id,
        weights=weights[keep],
        minlength=n_blocks,
    )
    active = denominator_full > 0.0
    denominator = denominator_full[active]
    block_values = np.full((fields.shape[0], int(active.sum())), np.nan, dtype=np.float64)
    for direction in range(fields.shape[0]):
        numerator_full = np.bincount(
            block_id,
            weights=fields[direction][keep].astype(np.float64) * weights[keep],
            minlength=n_blocks,
        )
        means_full = np.divide(
            numerator_full,
            denominator_full,
            out=np.full(n_blocks, np.nan, dtype=np.float64),
            where=denominator_full > 0.0,
        )
        block_values[direction] = means_full[active]
    return block_values, denominator


def weighted_period_fields(
    combined: np.ndarray,
    direction_index: np.ndarray,
    weights: np.ndarray,
    period_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_direction = combined.shape[0]
    direction_weights = np.zeros(n_direction, dtype=np.float64)
    for direction in range(n_direction):
        selected = period_mask & (direction_index == direction)
        direction_weights[direction] = float(np.nansum(weights[selected]))
    total = direction_weights.sum()
    if total <= 0.0:
        return np.full(combined.shape[1:], np.nan, dtype=np.float32), direction_weights
    fractions = (direction_weights / total).astype(np.float32)
    field = np.zeros(combined.shape[1:], dtype=np.float32)
    for idx, fraction in enumerate(fractions):
        if fraction != 0.0:
            field += np.float32(fraction) * combined[idx].astype(np.float32)
    return field.astype(np.float32), direction_weights


def annual_weighted_field(combined: np.ndarray, direction_index: np.ndarray, weights: np.ndarray) -> np.ndarray:
    daylight = weights > 0.0
    field, _ = weighted_period_fields(combined, direction_index, weights, daylight)
    return field


def weighted_stats(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(keep):
        return {"mean": np.nan, "median": np.nan, "p10": np.nan, "p90": np.nan}
    v = values[keep].astype(float)
    w = weights[keep].astype(float)
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return {
        "mean": float(np.average(v, weights=w)),
        "median": float(v[np.searchsorted(cdf, 0.5, side="left")]),
        "p10": float(v[np.searchsorted(cdf, 0.1, side="left")]),
        "p90": float(v[np.searchsorted(cdf, 0.9, side="left")]),
    }


def block_bootstrap_mean_ci(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    block_size_cells: int = 50,
    n_bootstrap: int = 1000,
    seed: int = 12345,
) -> tuple[float, float, int]:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(keep):
        return np.nan, np.nan, 0
    rows, cols = np.where(keep)
    block_rows = rows // int(block_size_cells)
    block_cols = cols // int(block_size_cells)
    n_block_cols = int(block_cols.max()) + 1
    block_id = block_rows * n_block_cols + block_cols
    n_blocks = int(block_id.max()) + 1
    numerator = np.bincount(
        block_id,
        weights=values[keep] * weights[keep],
        minlength=n_blocks,
    )
    denominator = np.bincount(
        block_id,
        weights=weights[keep],
        minlength=n_blocks,
    )
    active = denominator > 0.0
    numerator = numerator[active]
    denominator = denominator[active]
    n_active = int(len(numerator))
    if n_active < 2:
        mean = float(np.sum(numerator) / np.sum(denominator))
        return mean, mean, n_active
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, n_active, size=(int(n_bootstrap), n_active))
    sampled_num = numerator[samples].sum(axis=1)
    sampled_den = denominator[samples].sum(axis=1)
    estimates = np.divide(
        sampled_num,
        sampled_den,
        out=np.full_like(sampled_num, np.nan, dtype=np.float64),
        where=sampled_den > 0.0,
    )
    low, high = np.nanquantile(estimates, [0.025, 0.975])
    return float(low), float(high), n_active


def bootstrap_weighted_blocks(
    block_values: np.ndarray,
    block_weights: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 12345,
) -> tuple[float, float, float, int]:
    values = np.asarray(block_values, dtype=np.float64)
    weights = np.asarray(block_weights, dtype=np.float64)
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    values = values[keep]
    weights = weights[keep]
    if values.size == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(np.average(values, weights=weights))
    if values.size < 2:
        return mean, mean, mean, int(values.size)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, values.size, size=(int(n_bootstrap), values.size))
    sampled_values = values[samples]
    sampled_weights = weights[samples]
    estimates = np.divide(
        (sampled_values * sampled_weights).sum(axis=1),
        sampled_weights.sum(axis=1),
        out=np.full(int(n_bootstrap), np.nan, dtype=np.float64),
        where=sampled_weights.sum(axis=1) > 0.0,
    )
    low, high = np.nanquantile(estimates, [0.025, 0.975])
    return mean, float(low), float(high), int(values.size)


def period_label(period: str) -> str:
    return {"morning": "Morning", "midday": "Midday", "evening": "Evening"}[period]


def iter_configured_cities(config_path: Path, city_ids: Iterable[int] | None) -> list:
    thermal = load_thermal_config(config_path)
    cities = [load_location_config(path) for path in thermal.city_config_paths]
    if city_ids:
        wanted = set(city_ids)
        cities = [city for city in cities if city.city_id in wanted]
    return cities


def run(config_path: Path, output_dir: Path, city_ids: Iterable[int] | None) -> None:
    set_geo_environment()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    temporal_curve_rows = []
    continuous_curve_rows = []
    weight_rows = []
    audit_rows = []
    cities = iter_configured_cities(config_path, city_ids)
    thermal = load_thermal_config(config_path)
    for city in cities:
        print(f"[TRUE_SOLAR] {city.name}", flush=True)
        city_lonlat, _ = load_city_boundary(city)
        centroid = city_lonlat.geometry.iloc[0].centroid
        lat = float(centroid.y)
        lon = float(centroid.x)
        ssr_path = city.paths.era5_ssrd
        times, ssrd, ssrd_units = read_ssrd_series(ssr_path, lat, lon)
        year_mask = times.year == thermal.year
        times = times[year_mask]
        ssrd = ssrd[year_mask]
        solar_az, solar_el = solar_position_deg(times, lat, lon)
        solar_min = true_solar_minutes(times, lon)
        daylight = (solar_el > 2.0) & (ssrd > 0.0)

        source = city.output_directory / f"{city.slug}_full_100m_fields.npz"
        with np.load(source) as data:
            combined = data["combined_blocked"].astype(np.float32)
            component_source_arrays = {
                key: data[array_name].astype(np.float32)
                for key, (_, array_name) in COMPONENT_SPECS.items()
            }
            city_fraction = data["city_fraction"].astype(np.float32)
            bounds_projected = data["bounds_projected"].astype(np.float64)
            bounds_lonlat = data["bounds_lonlat"].astype(np.float64)
            azimuth_deg = data["azimuth_deg"].astype(float)
            elevation_deg = data["elevation_deg"].astype(float)
        nearest = nearest_direction_index(
            solar_az,
            solar_el,
            azimuth_deg,
            elevation_deg,
        )
        soft_direction_weights = soft_direction_weight_matrix(
            solar_az,
            solar_el,
            azimuth_deg,
            elevation_deg,
        )
        solar_hour = solar_min / 60.0
        continuous_edges = np.arange(5.0, 19.0001, 0.5, dtype=np.float64)
        continuous_centers = (continuous_edges[:-1] + continuous_edges[1:]) / 2.0
        period_arrays: dict[str, np.ndarray] = {}
        annual = annual_weighted_field(combined, nearest, np.where(daylight, ssrd, 0.0))
        valid_cells = city_fraction > 0.01
        annual_stats = weighted_stats(annual[valid_cells], city_fraction[valid_cells])
        block_component_means = {
            component: block_direction_means(
                component_source_arrays[component],
                city_fraction,
                valid_cells,
            )
            for component in COMPONENT_SPECS
        }
        for component, (component_label, _) in COMPONENT_SPECS.items():
            component_block_means, component_block_weights = block_component_means[component]
            for bin_index, (left_hour, right_hour, center_hour) in enumerate(
                zip(continuous_edges[:-1], continuous_edges[1:], continuous_centers)
            ):
                bin_mask = daylight & (solar_hour >= left_hour) & (solar_hour < right_hour)
                hour_weights = np.where(bin_mask, ssrd, 0.0).astype(np.float64)
                total_hour_weight = float(np.nansum(hour_weights))
                if total_hour_weight <= 0.0 or component_block_means.shape[1] == 0:
                    continue
                direction_weights_continuous = (
                    soft_direction_weights * hour_weights[:, None]
                ).sum(axis=0)
                direction_total = float(direction_weights_continuous.sum())
                if direction_total <= 0.0:
                    continue
                direction_fractions = direction_weights_continuous / direction_total
                block_values = np.zeros(component_block_means.shape[1], dtype=np.float64)
                for direction, fraction in enumerate(direction_fractions):
                    if fraction != 0.0:
                        block_values += fraction * component_block_means[direction]
                mean, ci_low, ci_high, n_blocks = bootstrap_weighted_blocks(
                    block_values,
                    component_block_weights,
                    seed=city.city_id * 100000
                    + bin_index * 100
                    + len(component),
                )
                continuous_curve_rows.append(
                    {
                        "city": city.name,
                        "slug": city.slug,
                        "city_id": city.city_id,
                        "component": component,
                        "component_label": component_label,
                        "solar_time_hour": float(center_hour),
                        "solar_time_left_hour": float(left_hour),
                        "solar_time_right_hour": float(right_hour),
                        "weighted_mean": mean,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "valid_hours": int(bin_mask.sum()),
                        "ssrd_weight_j_m2": total_hour_weight,
                        "bootstrap_spatial_blocks": n_blocks,
                        "direction_interpolation": "solar-vector Gaussian soft interpolation",
                        "direction_sigma_deg": 18.0,
                    }
                )
        for period, (start_hour, end_hour) in PERIOD_WINDOWS.items():
            mask = daylight & (solar_min >= start_hour * 60.0) & (solar_min < end_hour * 60.0)
            field, direction_weights = weighted_period_fields(
                combined,
                nearest,
                np.where(daylight, ssrd, 0.0),
                mask,
            )
            period_arrays[period] = field
            stats = weighted_stats(field[valid_cells], city_fraction[valid_cells])
            ci_low, ci_high, n_blocks = block_bootstrap_mean_ci(
                np.where(valid_cells, field, np.nan),
                np.where(valid_cells, city_fraction, np.nan),
                seed=city.city_id * 100 + len(period),
            )
            contrast = stats["mean"] - annual_stats["mean"]
            summary_rows.append(
                {
                    "city": city.name,
                    "slug": city.slug,
                    "city_id": city.city_id,
                    "period": period,
                    "period_label": period_label(period),
                    "true_solar_start_hour": start_hour,
                    "true_solar_end_hour": end_hour,
                    "weighted_mean": stats["mean"],
                    "weighted_median": stats["median"],
                    "weighted_p10": stats["p10"],
                    "weighted_p90": stats["p90"],
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "bootstrap_spatial_blocks": n_blocks,
                    "annual_weighted_mean": annual_stats["mean"],
                    "mean_minus_annual": contrast,
                    "valid_hours": int(mask.sum()),
                    "ssrd_weight_j_m2": float(np.nansum(ssrd[mask])),
                    "valid_cells": int(valid_cells.sum()),
                    "city_fraction_sum": float(np.nansum(city_fraction[valid_cells])),
                    "source": str(source),
                    "ssrd_source": str(ssr_path),
                }
            )
            for component, (component_label, _) in COMPONENT_SPECS.items():
                component_field, _ = weighted_period_fields(
                    component_source_arrays[component],
                    nearest,
                    np.where(daylight, ssrd, 0.0),
                    mask,
                )
                component_stats = weighted_stats(
                    component_field[valid_cells],
                    city_fraction[valid_cells],
                )
                component_ci_low, component_ci_high, component_blocks = (
                    block_bootstrap_mean_ci(
                        np.where(valid_cells, component_field, np.nan),
                        np.where(valid_cells, city_fraction, np.nan),
                        seed=city.city_id * 1000 + len(period) * 10 + len(component),
                    )
                )
                temporal_curve_rows.append(
                    {
                        "city": city.name,
                        "slug": city.slug,
                        "city_id": city.city_id,
                        "period": period,
                        "period_label": period_label(period),
                        "period_index": list(PERIOD_WINDOWS).index(period),
                        "true_solar_start_hour": start_hour,
                        "true_solar_end_hour": end_hour,
                        "component": component,
                        "component_label": component_label,
                        "weighted_mean": component_stats["mean"],
                        "weighted_median": component_stats["median"],
                        "weighted_p10": component_stats["p10"],
                        "weighted_p90": component_stats["p90"],
                        "ci_low": component_ci_low,
                        "ci_high": component_ci_high,
                        "bootstrap_spatial_blocks": component_blocks,
                        "valid_cells": int(valid_cells.sum()),
                        "city_fraction_sum": float(np.nansum(city_fraction[valid_cells])),
                    }
                )
            total_weight = float(direction_weights.sum())
            for idx, weight in enumerate(direction_weights):
                weight_rows.append(
                    {
                        "city": city.name,
                        "slug": city.slug,
                        "period": period,
                        "direction_index": idx,
                        "azimuth_deg": float(azimuth_deg[idx]),
                        "elevation_deg": float(elevation_deg[idx]),
                        "ssrd_weight_j_m2": float(weight),
                        "period_weight_fraction": (
                            float(weight / total_weight)
                            if total_weight > 0.0
                            else np.nan
                        ),
                    }
                )
        np.savez_compressed(
            output_dir / f"{city.slug}_true_solar_period_fields.npz",
            city=np.asarray(city.name),
            slug=np.asarray(city.slug),
            city_id=np.asarray(city.city_id),
            period_order=np.asarray(list(PERIOD_WINDOWS), dtype="U16"),
            annual=annual.astype(np.float32),
            morning=period_arrays["morning"].astype(np.float32),
            midday=period_arrays["midday"].astype(np.float32),
            evening=period_arrays["evening"].astype(np.float32),
            city_fraction=city_fraction.astype(np.float32),
            bounds_projected=bounds_projected.astype(np.float64),
            bounds_lonlat=bounds_lonlat.astype(np.float64),
            projected_crs=np.asarray(city.projected_crs),
        )
        wgs84_arrays: dict[str, np.ndarray] = {}
        wgs84_fraction: np.ndarray | None = None
        wgs84_bounds: tuple[float, float, float, float] | None = None
        for name, field in {"annual": annual, **period_arrays}.items():
            values_wgs84, fraction_wgs84, bounds_wgs84 = reproject_blocking_to_wgs84(
                field,
                city_fraction,
                tuple(bounds_projected.tolist()),
                city.projected_crs,
            )
            wgs84_arrays[f"{name}_wgs84"] = values_wgs84.astype(np.float32)
            if wgs84_fraction is None:
                wgs84_fraction = fraction_wgs84.astype(np.float32)
                wgs84_bounds = tuple(float(value) for value in bounds_wgs84)
        np.savez_compressed(
            output_dir / f"{city.slug}_true_solar_period_wgs84.npz",
            city=np.asarray(city.name),
            slug=np.asarray(city.slug),
            city_id=np.asarray(city.city_id),
            period_order=np.asarray(["annual", *PERIOD_WINDOWS.keys()], dtype="U16"),
            city_fraction_wgs84=wgs84_fraction,
            bounds_wgs84=np.asarray(wgs84_bounds, dtype=np.float64),
            **wgs84_arrays,
        )
        audit_rows.append(
            {
                "city": city.name,
                "slug": city.slug,
                "city_id": city.city_id,
                "centroid_lon": lon,
                "centroid_lat": lat,
                "n_hours": int(len(times)),
                "daylight_weighted_hours": int(daylight.sum()),
                "ssrd_units": ssrd_units,
                "period_design": "true solar time, 08-11/11-14/14-17",
                "direction_assignment": "nearest available 9-direction ray-traced field",
            }
        )
    summary = pd.DataFrame(summary_rows)
    temporal_curves = pd.DataFrame(temporal_curve_rows)
    continuous_curves = pd.DataFrame(continuous_curve_rows)
    weights = pd.DataFrame(weight_rows)
    audit = pd.DataFrame(audit_rows)
    summary.to_csv(output_dir / "true_solar_period_summary.csv", index=False)
    temporal_curves.to_csv(
        output_dir / "true_solar_temporal_curve_summary.csv",
        index=False,
    )
    continuous_curves.to_csv(
        output_dir / "true_solar_continuous_curve_summary.csv",
        index=False,
    )
    weights.to_csv(output_dir / "true_solar_direction_weights.csv", index=False)
    audit.to_csv(output_dir / "true_solar_period_audit.csv", index=False)
    print(summary.to_string(index=False))
    print(f"[TRUE_SOLAR] outputs: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute morning/midday/evening shade fields with true solar time."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "thermal_dose_response.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "true_solar_time_periods",
    )
    parser.add_argument("--city-ids", nargs="*", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, args.output_dir, args.city_ids)


if __name__ == "__main__":
    main()
