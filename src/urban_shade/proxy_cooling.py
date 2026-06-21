from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .meta import random_effects_hartung_knapp


PIXEL_AREA_M2 = 500.0**2


@dataclass(frozen=True)
class ProxySpec:
    key: str
    label: str
    unit: str
    source_column: str
    color: str


PROXY_SPECS = (
    ProxySpec(
        "shade",
        "Radiation-weighted shade",
        "blocked fraction",
        "shade_hot",
        "#2E4780",
    ),
    ProxySpec(
        "lai",
        "Leaf area index",
        "m2 leaf m-2 ground",
        "lai",
        "#386411",
    ),
    ProxySpec(
        "vegetation_height",
        "Vegetation height",
        "m",
        "vegetation_height_m",
        "#71B436",
    ),
    ProxySpec(
        "building_volume",
        "Building volume proxy",
        "m3 building m-2 ground",
        "building_volume_density",
        "#804126",
    ),
    ProxySpec(
        "building_surface",
        "Building envelope surface proxy",
        "m2 surface m-2 ground",
        "building_surface_density",
        "#CC6F47",
    ),
)


OUTCOMES = {
    "hot_day_lst": ("lst_hot_mean_c", "Hot-day LST"),
}


def building_geometry_proxies(
    built_fraction: np.ndarray,
    building_height_m: np.ndarray,
    *,
    pixel_area_m2: float = PIXEL_AREA_M2,
) -> dict[str, np.ndarray]:
    fraction = np.clip(np.asarray(built_fraction, dtype=float), 0.0, 1.0)
    height = np.maximum(np.asarray(building_height_m, dtype=float), 0.0)
    footprint_area = fraction * pixel_area_m2
    volume = footprint_area * height
    equivalent_perimeter = 4.0 * np.sqrt(footprint_area)
    envelope_surface = footprint_area + equivalent_perimeter * height
    return {
        "building_footprint_area_m2": footprint_area,
        "building_volume_m3": volume,
        "building_surface_area_m2": envelope_surface,
        "building_volume_density": volume / pixel_area_m2,
        "building_surface_density": envelope_surface / pixel_area_m2,
    }


def weighted_percentile_rank(
    values: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    value = np.asarray(values, dtype=float)
    weight = np.asarray(weights, dtype=float)
    result = np.full(value.shape, np.nan, dtype=float)
    valid = np.isfinite(value) & np.isfinite(weight) & (weight > 0.0)
    if not valid.any():
        return result
    valid_indices = np.flatnonzero(valid)
    order = np.argsort(value[valid], kind="mergesort")
    sorted_indices = valid_indices[order]
    sorted_value = value[sorted_indices]
    sorted_weight = weight[sorted_indices]
    total_weight = float(sorted_weight.sum())
    start = 0
    cumulative_before = 0.0
    while start < len(sorted_value):
        end = start + 1
        while end < len(sorted_value) and (
            sorted_value[end] == sorted_value[start]
        ):
            end += 1
        group_weight = float(sorted_weight[start:end].sum())
        percentile = (
            cumulative_before + 0.5 * group_weight
        ) / total_weight
        result[sorted_indices[start:end]] = percentile
        cumulative_before += group_weight
        start = end
    return result


def weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    quantiles: tuple[float, ...],
) -> np.ndarray:
    value = np.asarray(values, dtype=float)
    weight = np.asarray(weights, dtype=float)
    valid = np.isfinite(value) & np.isfinite(weight) & (weight > 0.0)
    value = value[valid]
    weight = weight[valid]
    if not len(value):
        return np.full(len(quantiles), np.nan)
    order = np.argsort(value, kind="mergesort")
    value = value[order]
    weight = weight[order]
    cumulative = np.cumsum(weight) - 0.5 * weight
    cumulative /= weight.sum()
    return np.interp(np.asarray(quantiles), cumulative, value)


def prepare_proxy_data(pixels: pd.DataFrame) -> pd.DataFrame:
    required = {
        "city",
        "slug",
        "block_id",
        "city_fraction",
        "longitude_z",
        "latitude_z",
        "terrain_height_m_z",
        "shade_hot",
        "lai",
        "vegetation_height_m",
        "built_fraction",
        "building_height_m",
        "lst_hot_mean_c",
        "t2m_hot_mean_c",
    }
    missing = sorted(required.difference(pixels.columns))
    if missing:
        raise ValueError(f"Pixel summary lacks required columns: {missing}")
    frame = pixels.copy()
    geometry = building_geometry_proxies(
        frame["built_fraction"].to_numpy(),
        frame["building_height_m"].to_numpy(),
    )
    for name, values in geometry.items():
        frame[name] = values
    for spec in PROXY_SPECS:
        dose_column = f"{spec.key}_dose"
        frame[dose_column] = np.nan
        for _, indices in frame.groupby("city", sort=False).groups.items():
            index = np.asarray(list(indices), dtype=int)
            values = frame.loc[
                index,
                spec.source_column,
            ].to_numpy(float)
            weights = frame.loc[
                index,
                "city_fraction",
            ].to_numpy(float)
            p10, p90 = weighted_quantile(
                values,
                weights,
                (0.10, 0.90),
            )
            scale = max(float(p90 - p10), 1e-12)
            frame.loc[index, dose_column] = (values - p10) / scale
    return frame


def proxy_data_audit(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for city, city_data in frame.groupby("city", sort=False):
        valid_outcome = city_data["lst_hot_mean_c"].notna()
        for spec in PROXY_SPECS:
            values = city_data.loc[
                valid_outcome,
                spec.source_column,
            ].replace([np.inf, -np.inf], np.nan).dropna()
            rows.append(
                {
                    "city": city,
                    "proxy": spec.key,
                    "proxy_label": spec.label,
                    "unit": spec.unit,
                    "n_pixels": int(len(values)),
                    "n_unique": int(values.nunique()),
                    "zero_fraction": float((values == 0.0).mean()),
                    "p10": float(values.quantile(0.10)),
                    "median": float(values.quantile(0.50)),
                    "p90": float(values.quantile(0.90)),
                    "lai_fallback_1_5_fraction": (
                        float(np.isclose(values, 1.5).mean())
                        if spec.key == "lai"
                        else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def proxy_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [spec.source_column for spec in PROXY_SPECS]
    labels = {spec.source_column: spec.key for spec in PROXY_SPECS}
    rows = []
    for city, city_data in frame.groupby("city", sort=False):
        correlation = city_data[columns].corr(method="spearman")
        for left_index, left in enumerate(columns):
            for right in columns[left_index + 1 :]:
                rows.append(
                    {
                        "city": city,
                        "proxy_1": labels[left],
                        "proxy_2": labels[right],
                        "spearman_r": float(correlation.loc[left, right]),
                    }
                )
    return pd.DataFrame(rows)


def _random_effects(
    effects: np.ndarray,
    standard_errors: np.ndarray,
) -> dict[str, float | int | str] | None:
    values = np.asarray(effects, dtype=float)
    errors = np.asarray(standard_errors, dtype=float)
    valid = np.isfinite(values) & np.isfinite(errors) & (errors > 1e-12)
    if valid.sum() >= 2:
        return random_effects_hartung_knapp(values, errors)
    if np.all(np.isfinite(values)) and np.allclose(values, 0.0) and np.allclose(
        errors,
        0.0,
    ):
        return {
            "method": "fixed_reference_constraint",
            "k": int(len(values)),
            "estimate": 0.0,
            "standard_error": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_two_sided": 1.0,
            "p_negative": 0.5,
            "tau_squared": 0.0,
            "i_squared_pct": 0.0,
            "q_statistic": 0.0,
            "hk_scale": 1.0,
            "prediction_low": 0.0,
            "prediction_high": 0.0,
        }
    return None


def _fit_city_proxy_curve(
    data: pd.DataFrame,
    *,
    outcome: str,
    focal_proxy: str,
    model: str,
    spline_df: int,
) -> tuple[pd.DataFrame, dict[str, float | int | str | bool]]:
    import statsmodels.api as sm
    from patsy import build_design_matrices, dmatrix
    from scipy.stats import norm

    focal = f"{focal_proxy}_dose"
    other_doses = [
        f"{spec.key}_dose"
        for spec in PROXY_SPECS
        if spec.key != focal_proxy
    ]
    base_covariates = [
        "longitude_z",
        "latitude_z",
        "terrain_height_m_z",
    ]
    covariates = list(base_covariates)
    if model == "conditional":
        covariates.extend(other_doses)
    elif model != "total":
        raise ValueError(f"Unknown proxy model: {model}")
    columns = [
        outcome,
        focal,
        "city_fraction",
        "block_id",
        *covariates,
    ]
    frame = data[columns].replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 100:
        raise ValueError(
            f"Insufficient complete pixels for {outcome}/{focal_proxy}: "
            f"{len(frame)}"
        )
    if frame[focal].nunique() < spline_df + 1:
        raise ValueError(
            f"Insufficient unique doses for {focal_proxy}: "
            f"{frame[focal].nunique()}"
        )
    if focal_proxy == "lai":
        exposure_term = focal
        dose_model = "linear_due_to_heaping"
    else:
        lower_bound = min(0.0, float(frame[focal].min()))
        upper_bound = max(1.0, float(frame[focal].max()))
        exposure_term = (
            f"bs({focal}, df={spline_df}, degree=3, "
            f"include_intercept=False, lower_bound={lower_bound!r}, "
            f"upper_bound={upper_bound!r})"
        )
        dose_model = "cubic_spline"
    right_hand_side = (
        exposure_term
        + " + longitude_z + latitude_z + terrain_height_m_z"
        " + I(longitude_z ** 2) + I(latitude_z ** 2)"
        " + longitude_z:latitude_z"
    )
    if model == "conditional":
        right_hand_side += " + " + " + ".join(other_doses)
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
    grid = np.linspace(0.0, 1.0, 61)
    prediction_frame = pd.DataFrame({focal: grid})
    for name in base_covariates:
        prediction_frame[name] = 0.0
    for name in other_doses:
        prediction_frame[name] = 0.5
    prediction_design = np.asarray(
        build_design_matrices(
            [design.design_info],
            prediction_frame,
        )[0]
    )
    reference_frame = prediction_frame.iloc[[0]].copy()
    reference_frame[focal] = 0.5
    reference_design = np.asarray(
        build_design_matrices(
            [design.design_info],
            reference_frame,
        )[0]
    )[0]
    difference_design = prediction_design - reference_design
    parameters = fitted.params.to_numpy()
    covariance = fitted.cov_params().to_numpy()
    prediction = difference_design @ parameters
    variance = np.einsum(
        "ij,jk,ik->i",
        difference_design,
        covariance,
        difference_design,
    )
    standard_error = np.sqrt(np.maximum(variance, 0.0))
    curve = pd.DataFrame(
        {
            "standardized_dose": grid,
            "temperature_difference_c": prediction,
            "standard_error": standard_error,
            "ci_low_c": prediction - 1.96 * standard_error,
            "ci_high_c": prediction + 1.96 * standard_error,
        }
    )

    contrast_frame = pd.DataFrame({focal: [0.10, 0.90]})
    for name in base_covariates:
        contrast_frame[name] = 0.0
    for name in other_doses:
        contrast_frame[name] = 0.5
    contrast_frame[focal] = [0.0, 1.0]
    contrast_design = np.asarray(
        build_design_matrices(
            [design.design_info],
            contrast_frame,
        )[0]
    )
    contrast_vector = contrast_design[1] - contrast_design[0]
    contrast = float(contrast_vector @ parameters)
    contrast_se = float(
        np.sqrt(max(contrast_vector @ covariance @ contrast_vector, 0.0))
    )
    z_score = contrast / max(contrast_se, 1e-12)
    summary = {
        "dose_model": dose_model,
        "n_pixels": int(len(frame)),
        "n_spatial_blocks": int(frame["block_id"].nunique()),
        "p90_minus_p10_c": contrast,
        "standard_error": contrast_se,
        "ci_low_c": contrast - 1.96 * contrast_se,
        "ci_high_c": contrast + 1.96 * contrast_se,
        "p_two_sided": float(
            2.0 * (1.0 - norm.cdf(abs(z_score)))
        ),
        "supports_cooling": bool(
            contrast < 0.0
            and contrast + 1.96 * contrast_se < 0.0
        ),
    }
    return curve, summary


def fit_proxy_cooling_models(
    frame: pd.DataFrame,
    *,
    spline_df: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    city_curves = []
    city_contrasts = []
    for city, city_data in frame.groupby("city", sort=False):
        for outcome_key, (outcome_column, _) in OUTCOMES.items():
            for spec in PROXY_SPECS:
                for model in ("total", "conditional"):
                    curve, summary = _fit_city_proxy_curve(
                        city_data,
                        outcome=outcome_column,
                        focal_proxy=spec.key,
                        model=model,
                        spline_df=spline_df,
                    )
                    curve.insert(0, "city", city)
                    curve["outcome"] = outcome_key
                    curve["proxy"] = spec.key
                    curve["model"] = model
                    curve["dose_model"] = summary["dose_model"]
                    city_curves.append(curve)
                    city_contrasts.append(
                        {
                            "scope": "city",
                            "city": city,
                            "outcome": outcome_key,
                            "proxy": spec.key,
                            "proxy_label": spec.label,
                            "model": model,
                            **summary,
                        }
                    )
    curves = pd.concat(city_curves, ignore_index=True)
    contrasts = pd.DataFrame(city_contrasts)

    pooled_curves = []
    for keys, group in curves.groupby(
        ["outcome", "proxy", "model", "standardized_dose"],
        sort=False,
    ):
        pooled = _random_effects(
            group["temperature_difference_c"].to_numpy(),
            group["standard_error"].to_numpy(),
        )
        if pooled is None:
            continue
        outcome, proxy, model, standardized_dose = keys
        pooled_curves.append(
            {
                "city": "Pooled cities",
                "outcome": outcome,
                "proxy": proxy,
                "model": model,
                "dose_model": (
                    group["dose_model"].dropna().iloc[0]
                    if "dose_model" in group
                    else ""
                ),
                "standardized_dose": standardized_dose,
                "temperature_difference_c": pooled["estimate"],
                "standard_error": pooled["standard_error"],
                "ci_low_c": pooled["ci_low"],
                "ci_high_c": pooled["ci_high"],
                "tau_squared": pooled["tau_squared"],
                "i_squared_pct": pooled["i_squared_pct"],
                "prediction_low_c": pooled["prediction_low"],
                "prediction_high_c": pooled["prediction_high"],
                "n_cities": pooled["k"],
                "meta_method": pooled["method"],
            }
        )
    pooled_curve_frame = pd.DataFrame(pooled_curves)
    curves = pd.concat([curves, pooled_curve_frame], ignore_index=True)

    pooled_contrasts = []
    for keys, group in contrasts.groupby(
        ["outcome", "proxy", "proxy_label", "model"],
        sort=False,
    ):
        pooled = _random_effects(
            group["p90_minus_p10_c"].to_numpy(),
            group["standard_error"].to_numpy(),
        )
        if pooled is None:
            continue
        outcome, proxy, proxy_label, model = keys
        pooled_contrasts.append(
            {
                "scope": "random_effects_meta",
                "city": "Pooled cities",
                "outcome": outcome,
                "proxy": proxy,
                "proxy_label": proxy_label,
                "model": model,
                "dose_model": group["dose_model"].iloc[0],
                "n_pixels": int(group["n_pixels"].sum()),
                "n_spatial_blocks": int(
                    group["n_spatial_blocks"].sum()
                ),
                "p90_minus_p10_c": pooled["estimate"],
                "standard_error": pooled["standard_error"],
                "ci_low_c": pooled["ci_low"],
                "ci_high_c": pooled["ci_high"],
                "p_two_sided": pooled["p_two_sided"],
                "supports_cooling": bool(pooled["ci_high"] < 0.0),
                "tau_squared": pooled["tau_squared"],
                "i_squared_pct": pooled["i_squared_pct"],
                "meta_method": pooled["method"],
                "n_cities": pooled["k"],
                "prediction_low_c": pooled["prediction_low"],
                "prediction_high_c": pooled["prediction_high"],
            }
        )
    contrasts = pd.concat(
        [contrasts, pd.DataFrame(pooled_contrasts)],
        ignore_index=True,
    )
    return curves, contrasts


def _plot_style() -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(
        style="white",
        context="talk",
        font="DejaVu Sans",
    )
    plt.rcParams.update(
        {
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "axes.titlecolor": "#1F2430",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.grid": False,
            "text.color": "#1F2430",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
        }
    )


def save_dose_response_figure(
    curves: pd.DataFrame,
    *,
    outcome: str,
    path: Path,
) -> Path:
    import matplotlib.pyplot as plt
    import seaborn as sns

    _plot_style()
    pooled = curves[
        (curves["city"] == "Pooled cities")
        & (curves["outcome"] == outcome)
    ]
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(18, 11.5),
        sharex=True,
        constrained_layout=True,
    )
    for axis, spec in zip(axes.flat, PROXY_SPECS, strict=False):
        proxy_data = pooled[pooled["proxy"] == spec.key]
        for model, line_style, label in (
            ("total", "-", "Spatial + terrain adjusted"),
            ("conditional", "--", "Mutually adjusted"),
        ):
            model_data = proxy_data[
                proxy_data["model"] == model
            ].sort_values("standardized_dose")
            sns.lineplot(
                data=model_data,
                x="standardized_dose",
                y="temperature_difference_c",
                color=spec.color,
                linestyle=line_style,
                linewidth=3.0,
                ax=axis,
                label=label,
            )
            if model == "total":
                axis.fill_between(
                    model_data["standardized_dose"],
                    model_data["ci_low_c"],
                    model_data["ci_high_c"],
                    color=spec.color,
                    alpha=0.16,
                    linewidth=0,
                )
        axis.axhline(0.0, color="#464C55", linewidth=1.0)
        axis.set_title(spec.label, loc="left", fontweight="bold")
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("Standardized dose (P10=0, P90=1)")
        axis.set_ylabel("Temperature difference vs median (deg C)")
        axis.legend(frameon=False, fontsize=10, loc="best")
        axis.grid(False)
    method_axis = axes.flat[-1]
    method_axis.axis("off")
    method_axis.text(
        0.02,
        0.95,
        "Interpretation",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    method_axis.text(
        0.02,
        0.83,
        (
            "Negative values indicate cooling relative to the median "
            "exposure. Curves pool four city-specific weighted splines "
            "using random-effects meta-analysis. LAI is fitted linearly "
            "because fallback-value heaping does not support a continuous "
            "spline. The shaded band is the 95% CI for the total association."
        ),
        fontsize=14,
        va="top",
        wrap=True,
    )
    outcome_label = OUTCOMES[outcome][1]
    figure.suptitle(
        f"Dose-response relationships for {outcome_label}",
        fontsize=25,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    figure.savefig(path, dpi=600, facecolor="#FCFCFD")
    plt.close(figure)
    return path


def save_effect_comparison_figure(
    contrasts: pd.DataFrame,
    path: Path,
) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _plot_style()
    pooled = contrasts[
        contrasts["scope"] == "random_effects_meta"
    ].copy()
    outcomes = list(OUTCOMES)
    figure, axes = plt.subplots(
        1,
        len(outcomes),
        figsize=(9.8 * len(outcomes), 7.8),
        sharey=True,
        constrained_layout=False,
    )
    axes = np.atleast_1d(axes)
    order = [spec.key for spec in PROXY_SPECS]
    labels = {spec.key: spec.label for spec in PROXY_SPECS}
    colors = {"total": "#2E4780", "conditional": "#CC6F47"}
    markers = {"total": "o", "conditional": "s"}
    for axis, outcome in zip(axes, outcomes, strict=True):
        outcome_data = pooled[pooled["outcome"] == outcome]
        for index, proxy in enumerate(order):
            for model, offset in (("total", -0.12), ("conditional", 0.12)):
                row = outcome_data[
                    (outcome_data["proxy"] == proxy)
                    & (outcome_data["model"] == model)
                ].iloc[0]
                y = index + offset
                axis.hlines(
                    y,
                    row["ci_low_c"],
                    row["ci_high_c"],
                    color=colors[model],
                    linewidth=2.4,
                )
                axis.scatter(
                    row["p90_minus_p10_c"],
                    y,
                    color=colors[model],
                    marker=markers[model],
                    s=110,
                    edgecolor="#343A46",
                    linewidth=0.7,
                    zorder=3,
                )
        axis.axvline(0.0, color="#464C55", linewidth=1.2)
        axis.set_yticks(range(len(order)), [labels[key] for key in order])
        axis.set_xlabel("P90-P10 temperature difference (deg C)")
        axis.set_title(
            OUTCOMES[outcome][1],
            loc="left",
            fontweight="bold",
        )
        axis.grid(False)
    axes[0].invert_yaxis()
    from matplotlib.ticker import MaxNLocator

    for axis in axes:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6))
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=markers[model],
            color="none",
            markerfacecolor=colors[model],
            markeredgecolor="#343A46",
            markersize=9,
            label=label,
        )
        for model, label in (
            ("total", "Spatial + terrain adjusted"),
            ("conditional", "Mutually adjusted"),
        )
    ]
    figure.legend(
        handles=legend_handles,
        frameon=False,
        fontsize=12,
        loc="upper center",
        bbox_to_anchor=(0.58 if len(outcomes) == 1 else 0.63, 0.90),
        ncol=2,
    )
    figure.suptitle(
        "Comparative cooling associations of urban proxy indicators",
        fontsize=24,
        fontweight="bold",
        x=0.02,
        y=0.98,
        ha="left",
    )
    figure.subplots_adjust(
        left=0.25,
        right=0.98,
        bottom=0.15,
        top=0.80,
        wspace=0.03,
    )
    figure.savefig(path, dpi=600, facecolor="#FCFCFD")
    plt.close(figure)
    return path


def save_city_heterogeneity_figure(
    contrasts: pd.DataFrame,
    path: Path,
) -> Path:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    _plot_style()
    city_data = contrasts[
        (contrasts["scope"] == "city")
        & (contrasts["outcome"] == "hot_day_lst")
        & (contrasts["model"] == "total")
    ].copy()
    order = [spec.key for spec in PROXY_SPECS]
    labels = {spec.key: spec.label for spec in PROXY_SPECS}
    matrix = city_data.pivot(
        index="proxy",
        columns="city",
        values="p90_minus_p10_c",
    ).reindex(order)
    annotation = matrix.copy().astype(object)
    for proxy in matrix.index:
        for city in matrix.columns:
            row = city_data[
                (city_data["proxy"] == proxy)
                & (city_data["city"] == city)
            ].iloc[0]
            marker = "*" if row["ci_high_c"] < 0.0 else ""
            annotation.loc[proxy, city] = (
                f"{row['p90_minus_p10_c']:.2f}{marker}"
            )
    maximum = float(np.nanmax(np.abs(matrix.to_numpy())))
    maximum = max(maximum, 0.1)
    colormap = LinearSegmentedColormap.from_list(
        "cooling_warming",
        ["#2E4780", "#FFFFFF", "#CC6F47"],
    )
    figure, axis = plt.subplots(figsize=(13.5, 6.8), constrained_layout=True)
    sns.heatmap(
        matrix,
        annot=annotation,
        fmt="",
        cmap=colormap,
        norm=TwoSlopeNorm(vmin=-maximum, vcenter=0.0, vmax=maximum),
        linewidths=1.0,
        linecolor="#E6E8F0",
        cbar_kws={"label": "P90-P10 hot-day LST difference (°C)"},
        ax=axis,
    )
    axis.set_yticklabels(
        [labels[key] for key in matrix.index],
        rotation=0,
    )
    axis.set_xlabel("City")
    axis.set_ylabel("")
    axis.set_title(
        "City heterogeneity in total proxy-LST associations",
        loc="left",
        fontsize=22,
        fontweight="bold",
    )
    axis.text(
        0.0,
        -0.16,
        (
            "Blue indicates cooling; orange indicates warming. "
            "* denotes a 95% CI entirely below zero."
        ),
        transform=axis.transAxes,
        fontsize=12,
        color="#6F768A",
    )
    figure.savefig(path, dpi=600, facecolor="#FCFCFD")
    plt.close(figure)
    return path


def save_proxy_definitions(path: Path) -> Path:
    definitions = pd.DataFrame(
        [
            {
                "proxy": "shade",
                "definition": (
                    "2019 hot-day incoming-radiation-weighted blocked "
                    "fraction from 3D ray tracing"
                ),
                "unit": "fraction",
                "limitation": (
                    "Modelled exposure; uncertainty depends on geometry, "
                    "LAI and solar forcing inputs"
                ),
            },
            {
                "proxy": "lai",
                "definition": "Leaf area index assigned to each 500 m pixel",
                "unit": "m2 leaf m-2 ground",
                "limitation": (
                    "Many pixels use the configured LAI=1.5 fallback, "
                    "creating heaping and reduced dose resolution"
                ),
            },
            {
                "proxy": "vegetation_height",
                "definition": "Mean vegetation/canopy height in the pixel",
                "unit": "m",
                "limitation": (
                    "Height alone does not encode crown cover, leaf density "
                    "or canopy porosity"
                ),
            },
            {
                "proxy": "building_volume",
                "definition": (
                    "Built fraction x 250,000 m2 pixel area x mean "
                    "building height; model uses volume per ground area"
                ),
                "unit": "m3 building m-2 ground",
                "limitation": (
                    "Aggregate prism approximation; not cadastral building "
                    "volume"
                ),
            },
            {
                "proxy": "building_surface",
                "definition": (
                    "Roof area plus facade area from an equivalent-square "
                    "footprint; model uses surface per ground area"
                ),
                "unit": "m2 surface m-2 ground",
                "limitation": (
                    "Under-represents facade area where footprints are "
                    "fragmented or geometrically complex"
                ),
            },
        ]
    )
    definitions.to_csv(path, index=False)
    return path


def run_proxy_cooling_analysis(
    pixel_summary_path: Path,
    output_directory: Path,
    *,
    spline_df: int = 4,
) -> dict[str, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    pixels = pd.read_csv(pixel_summary_path)
    prepared = prepare_proxy_data(pixels)
    audit = proxy_data_audit(prepared)
    correlations = proxy_correlations(prepared)
    curves, contrasts = fit_proxy_cooling_models(
        prepared,
        spline_df=spline_df,
    )
    prepared_columns = [
        "city",
        "slug",
        "pixel_id",
        "block_id",
        "city_fraction",
        "shade_hot",
        "lai",
        "vegetation_height_m",
        "built_fraction",
        "building_height_m",
        "building_volume_m3",
        "building_surface_area_m2",
        "building_volume_density",
        "building_surface_density",
        "lst_hot_mean_c",
        "t2m_hot_mean_c",
        *[f"{spec.key}_dose" for spec in PROXY_SPECS],
    ]
    prepared[prepared_columns].to_csv(
        output_directory / "proxy_pixel_analysis_data.csv",
        index=False,
    )
    audit.to_csv(
        output_directory / "proxy_data_audit.csv",
        index=False,
    )
    correlations.to_csv(
        output_directory / "proxy_correlations.csv",
        index=False,
    )
    curves.to_csv(
        output_directory / "proxy_dose_response_curves.csv",
        index=False,
    )
    contrasts.to_csv(
        output_directory / "proxy_cooling_contrasts.csv",
        index=False,
    )
    paths = {
        "definitions": save_proxy_definitions(
            output_directory / "proxy_definitions.csv"
        ),
        "lst_curves": save_dose_response_figure(
            curves,
            outcome="hot_day_lst",
            path=output_directory
            / "proxy_hot_day_lst_dose_response.png",
        ),
        "comparison": save_effect_comparison_figure(
            contrasts,
            output_directory / "proxy_cooling_effect_comparison.png",
        ),
        "heterogeneity": save_city_heterogeneity_figure(
            contrasts,
            output_directory / "proxy_city_heterogeneity.png",
        ),
    }
    return paths
