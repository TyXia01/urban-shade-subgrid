from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .thermal_response import (
    ThermalConfig,
    _building_geometry_proxies,
    _fit_spline_response,
    _load_city_array,
    _random_effects_meta,
    _weighted_regression,
    _zscore,
    configured_cities,
)


@dataclass(frozen=True)
class ComponentSpec:
    key: str
    label: str
    source_column: str
    color: str


COMPONENT_SPECS = (
    ComponentSpec(
        "building",
        "Building shade",
        "shade_building_annual",
        "#5477C4",
    ),
    ComponentSpec(
        "vegetation",
        "Vegetation shade",
        "shade_vegetation_annual",
        "#0F9D75",
    ),
)

SPATIAL_COVARIATES = [
    "longitude_z",
    "latitude_z",
]
MORPHOLOGY_COVARIATES = [
    "built_fraction_z",
    "building_height_m_z",
    "building_volume_density_z",
    "building_surface_density_z",
    "canopy_fraction_z",
    "vegetation_height_m_z",
    "lai_z",
    "terrain_height_m_z",
]


def _ensure_component_inputs(pixels: pd.DataFrame) -> pd.DataFrame:
    frame = pixels.copy()
    required = {
        "city",
        "slug",
        "block_id",
        "city_fraction",
        "lst_mean_c",
        "shade_building_annual",
        "shade_vegetation_annual",
        "shade_overlap_annual",
        "built_fraction",
        "building_height_m",
        "canopy_fraction",
        "vegetation_height_m",
        "lai",
        "terrain_height_m",
        "longitude",
        "latitude",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Pixel summary lacks required columns: {missing}")

    if {
        "building_volume_density",
        "building_surface_density",
    }.difference(frame.columns):
        geometry = _building_geometry_proxies(
            frame["built_fraction"].to_numpy(float),
            frame["building_height_m"].to_numpy(float),
        )
        for name, values in geometry.items():
            frame[name] = values

    zscore_columns = [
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
    ]
    for _, index in frame.groupby("city", sort=False).groups.items():
        rows = np.asarray(list(index), dtype=int)
        weights = frame.loc[rows, "city_fraction"].to_numpy(float)
        for name in zscore_columns:
            target = f"{name}_z"
            if target not in frame.columns:
                frame.loc[rows, target] = _zscore(
                    frame.loc[rows, name].to_numpy(float),
                    weights,
                )
    for spec in COMPONENT_SPECS:
        frame[spec.source_column] = frame[spec.source_column].clip(0.0, 1.0)
    frame["shade_overlap_annual"] = frame["shade_overlap_annual"].clip(
        0.0,
        1.0,
    )
    return frame


def _design_matrix(
    data: pd.DataFrame,
    *,
    focal_column: str,
    controls: list[str],
    other_exposures: list[str] | None = None,
) -> pd.DataFrame:
    other_exposures = other_exposures or []
    design = pd.DataFrame(index=data.index)
    design["intercept"] = 1.0
    design["component_shade"] = data[focal_column]
    for column in other_exposures:
        design[column] = data[column]
    for column in controls:
        design[column] = data[column]
    if "longitude_z" in controls and "latitude_z" in controls:
        design["longitude_z2"] = data["longitude_z"] ** 2
        design["latitude_z2"] = data["latitude_z"] ** 2
        design["longitude_latitude"] = (
            data["longitude_z"] * data["latitude_z"]
        )
    return design


def _fit_component_linear_effect(
    data: pd.DataFrame,
    *,
    outcome: str,
    focal_column: str,
    controls: list[str],
    other_exposures: list[str] | None = None,
) -> dict[str, float | int | bool]:
    import statsmodels.api as sm
    from scipy.stats import norm

    columns = [
        outcome,
        focal_column,
        "city_fraction",
        "block_id",
        *controls,
        *(other_exposures or []),
    ]
    frame = data[columns].replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 100:
        raise ValueError(
            f"Insufficient complete rows for {outcome}/{focal_column}: "
            f"{len(frame)}"
        )
    design = _design_matrix(
        frame,
        focal_column=focal_column,
        controls=controls,
        other_exposures=other_exposures,
    )
    fitted = sm.WLS(
        frame[outcome],
        design,
        weights=frame["city_fraction"],
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": frame["block_id"]},
    )
    effect = float(fitted.params["component_shade"] * 0.1)
    standard_error = float(fitted.bse["component_shade"] * 0.1)
    z_score = effect / max(standard_error, 1e-12)
    return {
        "n_pixels": int(len(frame)),
        "n_spatial_blocks": int(frame["block_id"].nunique()),
        "effect_c_per_0_1_component_shade": effect,
        "standard_error": standard_error,
        "ci_low_c": effect - 1.96 * standard_error,
        "ci_high_c": effect + 1.96 * standard_error,
        "p_two_sided": float(2.0 * (1.0 - norm.cdf(abs(z_score)))),
        "p_negative": float(norm.cdf(z_score)),
        "supports_cooling": bool(effect < 0.0 and norm.cdf(z_score) < 0.05),
        "condition_number": float(np.linalg.cond(design.to_numpy(float))),
    }


def _with_pooled_rows(
    city_results: pd.DataFrame,
    *,
    grouping_columns: list[str],
    effect_column: str,
) -> pd.DataFrame:
    pooled_rows = []
    for keys, group in city_results.groupby(grouping_columns, sort=False):
        pooled = _random_effects_meta(
            group[effect_column].to_numpy(float),
            group["standard_error"].to_numpy(float),
        )
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(grouping_columns, keys, strict=False))
        row.update(
            {
                "scope": "random_effects_meta",
                "city": "Pooled cities",
                effect_column: pooled["effect_c_per_0_1_shade"],
                "standard_error": pooled["standard_error"],
                "ci_low_c": pooled["ci_low_c"],
                "ci_high_c": pooled["ci_high_c"],
                "p_two_sided": pooled["p_two_sided"],
                "p_negative": pooled["p_negative"],
                "supports_cooling": bool(
                    pooled["effect_c_per_0_1_shade"] < 0.0
                    and pooled["p_negative"] < 0.05
                ),
                "tau_squared": pooled["tau_squared"],
                "i_squared_pct": pooled["i_squared_pct"],
                "q_statistic": pooled["q_statistic"],
                "prediction_low_c": pooled["prediction_low_c"],
                "prediction_high_c": pooled["prediction_high_c"],
                "meta_method": pooled["meta_method"],
                "condition_number": np.nan,
            }
        )
        if "n_pixels" in group.columns:
            row["n_pixels"] = int(group["n_pixels"].sum())
        if "n_spatial_blocks" in group.columns:
            row["n_spatial_blocks"] = int(group["n_spatial_blocks"].sum())
        if "n_days" in group.columns:
            row["n_days"] = int(group["n_days"].sum())
        pooled_rows.append(row)
    return pd.concat(
        [city_results, pd.DataFrame(pooled_rows)],
        ignore_index=True,
        sort=False,
    )


def component_distribution_summary(pixels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for city, city_data in pixels.groupby("city", sort=False):
        weights = city_data["city_fraction"].to_numpy(float)
        valid_weight = np.isfinite(weights) & (weights > 0.0)
        for spec in COMPONENT_SPECS:
            values = city_data[spec.source_column].to_numpy(float)
            valid = valid_weight & np.isfinite(values)
            quantiles = (
                np.nanquantile(values[valid], [0.10, 0.50, 0.90])
                if valid.any()
                else [np.nan, np.nan, np.nan]
            )
            weighted_mean = (
                float(np.average(values[valid], weights=weights[valid]))
                if valid.any()
                else np.nan
            )
            rows.append(
                {
                    "city": city,
                    "component": spec.key,
                    "component_label": spec.label,
                    "n_pixels": int(valid.sum()),
                    "mean_component_shade": weighted_mean,
                    "p10_component_shade": float(quantiles[0]),
                    "median_component_shade": float(quantiles[1]),
                    "p90_component_shade": float(quantiles[2]),
                    "zero_fraction": float((values[valid] <= 1e-6).mean())
                    if valid.any()
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def fit_annual_component_linear_effects(
    pixels: pd.DataFrame,
) -> pd.DataFrame:
    frame = _ensure_component_inputs(pixels)
    rows: list[dict[str, Any]] = []
    model_specs = (
        ("spatial_adjusted", SPATIAL_COVARIATES, []),
        (
            "morphology_adjusted",
            SPATIAL_COVARIATES + MORPHOLOGY_COVARIATES,
            [],
        ),
        (
            "component_mutual_adjusted",
            SPATIAL_COVARIATES + MORPHOLOGY_COVARIATES,
            [
                "shade_building_annual",
                "shade_vegetation_annual",
                "shade_overlap_annual",
            ],
        ),
    )
    for city, city_data in frame.groupby("city", sort=False):
        for spec in COMPONENT_SPECS:
            for model_name, controls, adjustment_columns in model_specs:
                other_exposures = [
                    column
                    for column in adjustment_columns
                    if column != spec.source_column
                ]
                if model_name != "component_mutual_adjusted":
                    other_exposures = []
                summary = _fit_component_linear_effect(
                    city_data,
                    outcome="lst_mean_c",
                    focal_column=spec.source_column,
                    controls=controls,
                    other_exposures=other_exposures,
                )
                rows.append(
                    {
                        "scope": "city",
                        "city": city,
                        "metric": "LST",
                        "period": "annual",
                        "component": spec.key,
                        "component_label": spec.label,
                        "exposure_column": spec.source_column,
                        "model": model_name,
                        **summary,
                    }
                )
    city_results = pd.DataFrame(rows)
    return _with_pooled_rows(
        city_results,
        grouping_columns=[
            "metric",
            "period",
            "component",
            "component_label",
            "exposure_column",
            "model",
        ],
        effect_column="effect_c_per_0_1_component_shade",
    )


def fit_annual_component_dose_responses(
    pixels: pd.DataFrame,
    *,
    spline_df: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = _ensure_component_inputs(pixels)
    curves = []
    contrasts = []
    for city, city_data in frame.groupby("city", sort=False):
        for spec in COMPONENT_SPECS:
            model_data = city_data.copy()
            model_data["shade_mean"] = model_data[spec.source_column]
            for model_name in ("spatial_adjusted", "morphology_adjusted"):
                curve, summary = _fit_spline_response(
                    model_data,
                    "lst_mean_c",
                    spline_df,
                    model_name,
                )
                curve.insert(0, "city", city)
                curve["metric"] = "LST"
                curve["period"] = "annual"
                curve["component"] = spec.key
                curve["component_label"] = spec.label
                curve["model"] = model_name
                curves.append(curve)
                contrasts.append(
                    {
                        "scope": "city",
                        "city": city,
                        "metric": "LST",
                        "period": "annual",
                        "component": spec.key,
                        "component_label": spec.label,
                        "exposure_column": spec.source_column,
                        "model": model_name,
                        **summary,
                    }
                )
    contrast_frame = pd.DataFrame(contrasts)
    pooled_rows = []
    for keys, group in contrast_frame.groupby(
        [
            "metric",
            "period",
            "component",
            "component_label",
            "exposure_column",
            "model",
        ],
        sort=False,
    ):
        pooled = _random_effects_meta(
            group["delta_p90_minus_p10_c"].to_numpy(float),
            group["contrast_standard_error"].to_numpy(float),
        )
        metric, period, component, label, exposure, model = keys
        pooled_rows.append(
            {
                "scope": "random_effects_meta",
                "city": "Pooled cities",
                "metric": metric,
                "period": period,
                "component": component,
                "component_label": label,
                "exposure_column": exposure,
                "model": model,
                "n_pixels": int(group["n_pixels"].sum()),
                "n_spatial_blocks": int(group["n_spatial_blocks"].sum()),
                "delta_p90_minus_p10_c": pooled[
                    "effect_c_per_0_1_shade"
                ],
                "contrast_standard_error": pooled["standard_error"],
                "ci_low_c": pooled["ci_low_c"],
                "ci_high_c": pooled["ci_high_c"],
                "p_two_sided": pooled["p_two_sided"],
                "p_negative": pooled["p_negative"],
                "supports_negative_hypothesis": bool(
                    pooled["effect_c_per_0_1_shade"] < 0.0
                    and pooled["p_negative"] < 0.05
                ),
                "tau_squared": pooled["tau_squared"],
                "i_squared_pct": pooled["i_squared_pct"],
                "q_statistic": pooled["q_statistic"],
                "prediction_low_c": pooled["prediction_low_c"],
                "prediction_high_c": pooled["prediction_high_c"],
                "meta_method": pooled["meta_method"],
            }
        )
    curves_frame = pd.concat(curves, ignore_index=True)
    contrasts_frame = pd.concat(
        [contrast_frame, pd.DataFrame(pooled_rows)],
        ignore_index=True,
        sort=False,
    )
    return curves_frame, contrasts_frame


def _daily_component_designs(
    data: dict[str, Any],
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    covariate_arrays = {
        "built_fraction": data["built_fraction"].astype(float),
        "building_height_m": data["building_height_m"].astype(float),
        "canopy_fraction": data["canopy_fraction"].astype(float),
        "vegetation_height_m": data["vegetation_height_m"].astype(float),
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
    spatial = np.column_stack(
        [
            standardized["longitude"],
            standardized["latitude"],
            standardized["longitude"] ** 2,
            standardized["latitude"] ** 2,
            standardized["longitude"] * standardized["latitude"],
        ]
    )
    morphology = np.column_stack(
        [
            standardized["built_fraction"],
            standardized["building_height_m"],
            standardized["building_volume_density"],
            standardized["building_surface_density"],
            standardized["canopy_fraction"],
            standardized["vegetation_height_m"],
            standardized["lai"],
            standardized["terrain_height_m"],
        ]
    )
    return {"spatial": spatial, "morphology": morphology}


def estimate_daily_component_slopes(
    config: ThermalConfig,
    daily_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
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
        designs = _daily_component_designs(data, weights)
        building = data["shade_building_annual"].astype(float)
        vegetation = data["shade_vegetation_annual"].astype(float)
        overlap = data["shade_overlap_annual"].astype(float)
        component_values = {
            "building": building,
            "vegetation": vegetation,
        }
        for day_index, date in enumerate(dates):
            y = data["lst_c"].astype(float)[day_index]
            for spec in COMPONENT_SPECS:
                exposure = component_values[spec.key]
                unadjusted_x = np.column_stack(
                    [np.ones(len(exposure)), exposure]
                )
                spatial_x = np.column_stack(
                    [np.ones(len(exposure)), exposure, designs["spatial"]]
                )
                morphology_x = np.column_stack(
                    [
                        np.ones(len(exposure)),
                        exposure,
                        designs["spatial"],
                        designs["morphology"],
                    ]
                )
                for model_name, design in (
                    ("unadjusted", unadjusted_x),
                    ("spatial_adjusted", spatial_x),
                    ("morphology_adjusted", morphology_x),
                ):
                    coefficients, standard_errors, n_pixels = (
                        _weighted_regression(y, design, weights)
                    )
                    rows.append(
                        {
                            "date": date,
                            "city": city.name,
                            "slug": city.slug,
                            "metric": "LST",
                            "component": spec.key,
                            "component_label": spec.label,
                            "model": model_name,
                            "n_pixels": int(n_pixels),
                            "slope_c_per_unit_component_shade": (
                                coefficients[1]
                            ),
                            "slope_se": standard_errors[1],
                            "slope_c_per_0_1_component_shade": (
                                coefficients[1] * 0.1
                            ),
                        }
                    )
            mutual_x = np.column_stack(
                [
                    np.ones(len(building)),
                    building,
                    vegetation,
                    overlap,
                    designs["spatial"],
                    designs["morphology"],
                ]
            )
            coefficients, standard_errors, n_pixels = _weighted_regression(
                y,
                mutual_x,
                weights,
            )
            for spec, coefficient_index in (
                (COMPONENT_SPECS[0], 1),
                (COMPONENT_SPECS[1], 2),
            ):
                rows.append(
                    {
                        "date": date,
                        "city": city.name,
                        "slug": city.slug,
                        "metric": "LST",
                        "component": spec.key,
                        "component_label": spec.label,
                        "model": "component_mutual_adjusted",
                        "n_pixels": int(n_pixels),
                        "slope_c_per_unit_component_shade": coefficients[
                            coefficient_index
                        ],
                        "slope_se": standard_errors[coefficient_index],
                        "slope_c_per_0_1_component_shade": (
                            coefficients[coefficient_index] * 0.1
                        ),
                    }
                )
    slopes = pd.DataFrame(rows).merge(
        daily_summary,
        on=["date", "city", "slug"],
        how="left",
        validate="many_to_one",
    )

    effects = []
    for keys, frame in slopes.groupby(
        ["city", "metric", "component", "component_label", "model"],
        sort=False,
    ):
        city, metric, component, component_label, model_name = keys
        specifications = {
            "season_only": [
                "season_sin",
                "season_cos",
            ],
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
            "slope_c_per_0_1_component_shade",
            "ssrd_mj_m2_day",
            "tcc_fraction",
            "wind_speed_m_s",
            "precip_source_native",
            "date",
            "n_pixels",
        ]
        for adjustment, columns in specifications.items():
            model_frame = frame[base_columns].replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()
            if len(model_frame) < 30:
                continue
            day_of_year = model_frame["date"].dt.dayofyear.to_numpy(float)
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
                model_frame["slope_c_per_0_1_component_shade"],
                design,
                weights=np.sqrt(model_frame["n_pixels"]),
            ).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
            effect = float(fitted.params["intercept"])
            standard_error = float(fitted.bse["intercept"])
            z_score = effect / max(standard_error, 1e-12)
            effects.append(
                {
                    "scope": "city",
                    "city": city,
                    "metric": metric,
                    "component": component,
                    "component_label": component_label,
                    "model": model_name,
                    "adjustment": adjustment,
                    "n_days": int(len(model_frame)),
                    "effect_c_per_0_1_component_shade": effect,
                    "standard_error": standard_error,
                    "ci_low_c": effect - 1.96 * standard_error,
                    "ci_high_c": effect + 1.96 * standard_error,
                    "p_two_sided": float(
                        2.0 * (1.0 - norm.cdf(abs(z_score)))
                    ),
                    "p_negative": float(norm.cdf(z_score)),
                    "supports_cooling": bool(
                        effect < 0.0 and norm.cdf(z_score) < 0.05
                    ),
                    "condition_number": float(
                        np.linalg.cond(design.to_numpy(float))
                    ),
                }
            )
    city_effects = pd.DataFrame(effects)
    effects_frame = _with_pooled_rows(
        city_effects,
        grouping_columns=[
            "metric",
            "component",
            "component_label",
            "model",
            "adjustment",
        ],
        effect_column="effect_c_per_0_1_component_shade",
    )
    return slopes, effects_frame


def _plot_style() -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(
        style="white",
        rc={
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "axes.grid": False,
        },
    )
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "axes.titlecolor": "#1F2430",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "text.color": "#1F2430",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
        }
    )
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"


def _component_colors() -> dict[str, str]:
    return {spec.key: spec.color for spec in COMPONENT_SPECS}


def save_component_cooling_summary_figure(
    annual_effects: pd.DataFrame,
    daily_effects: pd.DataFrame,
    path: Path,
    *,
    annual_model: str = "morphology_adjusted",
    daily_model: str = "morphology_adjusted",
) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _plot_style()
    colors = _component_colors()
    panels = [
        (
            "Annual LST",
            annual_effects[
                (annual_effects["period"] == "annual")
                & (annual_effects["metric"] == "LST")
                & (annual_effects["model"] == annual_model)
            ].copy(),
        ),
        (
            "Daily LST, weather adjusted",
            daily_effects[
                (daily_effects["adjustment"] == "weather_adjusted")
                & (daily_effects["metric"] == "LST")
                & (daily_effects["model"] == daily_model)
            ].copy(),
        ),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 5.8), sharex=True)
    city_order = [
        city
        for city in annual_effects["city"].drop_duplicates().tolist()
        if city != "Pooled cities"
    ]
    city_order.append("Pooled cities")
    y_base = np.arange(len(city_order), dtype=float)[::-1]
    offsets = {"building": 0.12, "vegetation": -0.12}
    for axis, (title, frame) in zip(axes, panels, strict=False):
        for component in ("building", "vegetation"):
            component_frame = (
                frame[frame["component"] == component]
                .set_index("city")
                .reindex(city_order)
            )
            y = y_base + offsets[component]
            for position, (_, row) in zip(y, component_frame.iterrows()):
                if not np.isfinite(row["effect_c_per_0_1_component_shade"]):
                    continue
                axis.plot(
                    [row["ci_low_c"], row["ci_high_c"]],
                    [position, position],
                    color=colors[component],
                    linewidth=2.0,
                    alpha=0.92,
                )
            axis.scatter(
                component_frame["effect_c_per_0_1_component_shade"],
                y,
                s=np.where(
                    component_frame.index == "Pooled cities",
                    90,
                    58,
                ),
                color=colors[component],
                edgecolor="#464C55",
                linewidth=0.7,
                zorder=3,
            )
        axis.axvline(0.0, color="#464C55", linewidth=1.0)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=12)
        axis.set_yticks(y_base, city_order)
        axis.set_xlabel("Effect per 0.1 component shade (deg C)")
        axis.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_ylabel("")
    axes[1].tick_params(axis="y", labelleft=False)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=spec.color,
            markerfacecolor=spec.color,
            markeredgecolor="#464C55",
            linewidth=2.0,
            label=spec.label,
        )
        for spec in COMPONENT_SPECS
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    figure.suptitle(
        "Cooling effects of building and vegetation shade",
        x=0.06,
        y=0.975,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.06,
        0.915,
        (
            "Negative values indicate lower LST at higher component shade; "
            "models control spatial position, terrain and urban morphology."
        ),
        color="#6F768A",
        fontsize=9.6,
        va="top",
    )
    figure.tight_layout(rect=(0.04, 0.12, 0.98, 0.84))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=600)
    plt.close(figure)
    return path


def save_component_model_sensitivity_figure(
    annual_effects: pd.DataFrame,
    path: Path,
) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _plot_style()
    colors = _component_colors()
    frame = annual_effects[
        (annual_effects["scope"] == "city")
        & (annual_effects["metric"] == "LST")
        & (annual_effects["period"] == "annual")
        & annual_effects["model"].isin(
            [
                "spatial_adjusted",
                "morphology_adjusted",
                "component_mutual_adjusted",
            ]
        )
    ].copy()
    model_order = [
        "spatial_adjusted",
        "morphology_adjusted",
        "component_mutual_adjusted",
    ]
    model_labels = {
        "spatial_adjusted": "Spatial",
        "morphology_adjusted": "Morphology",
        "component_mutual_adjusted": "Mutual",
    }
    cities = frame["city"].drop_duplicates().tolist()
    figure, axes = plt.subplots(
        len(cities),
        1,
        figsize=(8.2, 9.6),
        sharex=True,
    )
    if len(cities) == 1:
        axes = [axes]
    x_base = np.arange(len(model_order), dtype=float)
    offsets = {"building": -0.12, "vegetation": 0.12}
    for axis, city in zip(axes, cities, strict=False):
        city_frame = frame[frame["city"] == city]
        for component in ("building", "vegetation"):
            component_frame = (
                city_frame[city_frame["component"] == component]
                .set_index("model")
                .reindex(model_order)
            )
            x = x_base + offsets[component]
            axis.errorbar(
                x,
                component_frame["effect_c_per_0_1_component_shade"],
                yerr=[
                    component_frame["effect_c_per_0_1_component_shade"]
                    - component_frame["ci_low_c"],
                    component_frame["ci_high_c"]
                    - component_frame["effect_c_per_0_1_component_shade"],
                ],
                fmt="o",
                color=colors[component],
                ecolor=colors[component],
                capsize=2.5,
                markersize=5.8,
                markeredgecolor="#464C55",
                markeredgewidth=0.6,
                linewidth=1.5,
            )
        axis.axhline(0.0, color="#464C55", linewidth=1.0)
        axis.set_title(city, loc="left", fontsize=11, fontweight="bold")
        axis.set_ylabel("deg C")
        axis.set_xticks(x_base, [model_labels[name] for name in model_order])
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Adjustment set")
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=spec.color,
            label=spec.label,
            markerfacecolor=spec.color,
            markeredgecolor="#464C55",
        )
        for spec in COMPONENT_SPECS
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    figure.suptitle(
        "Sensitivity of annual component-shade effects",
        x=0.06,
        y=0.985,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0.04, 0.08, 0.98, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=600)
    plt.close(figure)
    return path


def run_component_cooling_analysis(config: ThermalConfig) -> dict[str, Any]:
    output = config.output_directory / "component_cooling"
    output.mkdir(parents=True, exist_ok=True)
    pixels_path = config.output_directory / "pixel_thermal_summary.csv"
    daily_path = config.output_directory / "city_daily_thermal_summary.csv"
    if not pixels_path.exists():
        raise FileNotFoundError(
            f"Missing pixel summary: {pixels_path}. Run thermal analysis first."
        )
    if not daily_path.exists():
        raise FileNotFoundError(
            f"Missing daily summary: {daily_path}. Run thermal analysis first."
        )
    pixels = pd.read_csv(pixels_path)
    daily_summary = pd.read_csv(daily_path, parse_dates=["date"])
    pixels = _ensure_component_inputs(pixels)

    distributions = component_distribution_summary(pixels)
    annual_effects = fit_annual_component_linear_effects(pixels)
    curves, dose_contrasts = fit_annual_component_dose_responses(
        pixels,
        spline_df=config.spline_df,
    )
    daily_slopes, daily_effects = estimate_daily_component_slopes(
        config,
        daily_summary,
    )

    distributions.to_csv(
        output / "component_shade_distribution_summary.csv",
        index=False,
    )
    annual_effects.to_csv(
        output / "annual_component_linear_effects.csv",
        index=False,
    )
    curves.to_csv(
        output / "annual_component_dose_response_curves.csv",
        index=False,
    )
    dose_contrasts.to_csv(
        output / "annual_component_dose_response_contrasts.csv",
        index=False,
    )
    daily_slopes.to_csv(
        output / "daily_component_slopes.csv",
        index=False,
    )
    daily_effects.to_csv(
        output / "daily_component_weather_adjusted_effects.csv",
        index=False,
    )

    figures = [
        save_component_cooling_summary_figure(
            annual_effects,
            daily_effects,
            output / "component_cooling_effect_summary.png",
        ),
        save_component_model_sensitivity_figure(
            annual_effects,
            output / "component_annual_model_sensitivity.png",
        ),
    ]
    return {
        "output_directory": output,
        "distributions": distributions,
        "annual_effects": annual_effects,
        "dose_curves": curves,
        "dose_contrasts": dose_contrasts,
        "daily_slopes": daily_slopes,
        "daily_effects": daily_effects,
        "figures": figures,
    }
