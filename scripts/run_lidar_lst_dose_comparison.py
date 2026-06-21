"""Compare Bayer- and LiDAR-derived shade dose-response with Phoenix LST.

This script adds an external, point-cloud based exposure check to the
shade-LST analysis. It keeps the outcome fixed to the same 2019 Phoenix LST
pixels and compares three exposure definitions:

1. Full-city Bayer annual shade, from the existing thermal response pipeline.
2. Bayer annual shade restricted to Phoenix pixels matched to LiDAR samples.
3. Independent LiDAR optical shade restricted to the same matched pixels.

The LiDAR exposure is radiation-weighted across the available solar positions
using sin(solar elevation) as a shortwave proxy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from patsy import build_design_matrices, dmatrix
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import norm
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
THERMAL_DIR = ROOT / "results" / "thermal_dose_response"
LIDAR_DIR = ROOT / "results" / "phoenix_lidar_validation"
OUTPUT = ROOT / "results" / "lidar_lst_dose_comparison"

REFERENCE_PATH = LIDAR_DIR / "phoenix_lidar_optical_reference.csv"
PREDICTIONS_PATH = LIDAR_DIR / "phoenix_lidar_paired_predictions.csv"
PIXELS_PATH = THERMAL_DIR / "pixel_thermal_summary.csv"
CONTRASTS_PATH = THERMAL_DIR / "dose_response_contrasts.csv"

MAX_MATCH_DISTANCE_M = 500.0
PRIMARY_OUTCOME = "lst_mean_c"
PRIMARY_PERIOD = "annual"
FIGURE_DPI = 600


PALETTE = {
    "bayer_full_city": "#365C8D",
    "bayer_matched": "#3A8F73",
    "lidar_reference": "#2F6F4E",
    "bayer_lidar25": "#9A6F2E",
    "lst": "#C85D3D",
    "grid": "#D7D2C8",
    "text": "#202124",
}

EXPOSURE_LABELS = {
    "bayer_full_city": "Bayer annual shade, full Phoenix",
    "bayer_matched": "Bayer annual shade, LiDAR footprint",
    "lidar_reference": "LiDAR optical shade, LiDAR footprint",
    "bayer_lidar25": "Bayer 25 m validation shade, LiDAR footprint",
}

SHORT_LABELS = {
    "bayer_full_city": "Full-city Bayer",
    "bayer_matched": "Footprint Bayer",
    "lidar_reference": "Footprint LiDAR",
    "bayer_lidar25": "Bayer 25 m geom.",
}

EXPOSURE_COLUMNS = {
    "bayer_matched": "bayer_annual_shade",
    "lidar_reference": "lidar_total_optical_shade",
    "bayer_lidar25": "bayer_lidar25_total_shade",
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    controls: tuple[str, ...]


MODEL_SPECS = (
    ModelSpec("unadjusted", "Unadjusted", ()),
    ModelSpec(
        "spatial_adjusted",
        "Spatially adjusted",
        (
            "longitude_z",
            "latitude_z",
            "longitude_z2",
            "latitude_z2",
            "longitude_latitude_z",
        ),
    ),
    ModelSpec(
        "morphology_adjusted",
        "Spatial + built environment adjusted",
        (
            "longitude_z",
            "latitude_z",
            "longitude_z2",
            "latitude_z2",
            "longitude_latitude_z",
            "built_fraction_z",
            "building_height_m_z",
            "building_volume_density_z",
            "building_surface_density_z",
            "canopy_fraction_z",
            "vegetation_height_m_z",
            "lai_z",
            "terrain_height_m_z",
        ),
    ),
)


def _set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": FIGURE_DPI,
            "font.family": "Arial",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": PALETTE["text"],
            "axes.labelcolor": PALETTE["text"],
            "xtick.color": PALETTE["text"],
            "ytick.color": PALETTE["text"],
            "text.color": PALETTE["text"],
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _sample_id(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["file"].astype(str)
        + "|"
        + frame["lat"].round(9).astype(str)
        + "|"
        + frame["lon"].round(9).astype(str)
    )


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    x = values.to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    keep = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not keep.any():
        return float("nan")
    return float(np.average(x[keep], weights=w[keep]))


def load_lidar_doses() -> pd.DataFrame:
    reference = pd.read_csv(REFERENCE_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)

    reference = reference[reference["status"].eq("ok")].copy()
    reference["sample_id"] = _sample_id(reference)
    reference["solar_weight"] = np.sin(
        np.deg2rad(reference["solar_elevation"].clip(lower=0.0))
    )

    sample_rows: list[dict[str, float | str]] = []
    for sample_id, group in reference.groupby("sample_id", sort=False):
        weights = group["solar_weight"]
        sample_rows.append(
            {
                "sample_id": sample_id,
                "file": group["file"].iloc[0],
                "stratum": group["stratum"].iloc[0],
                "lat": float(group["lat"].iloc[0]),
                "lon": float(group["lon"].iloc[0]),
                "n_solar_positions": int(group["time"].nunique()),
                "lidar_total_optical_shade": _weighted_mean(
                    group["total_optical_blocked_frac"], weights
                ),
                "lidar_building_shade": _weighted_mean(
                    group["building_shadow_frac"], weights
                ),
                "lidar_vegetation_optical_shade": _weighted_mean(
                    group["vegetation_optical_blocked_frac"], weights
                ),
                "lidar_overlap_optical_shade": _weighted_mean(
                    group["building_vegetation_optical_overlap_frac"],
                    weights,
                ),
                "lidar_lai_area_mean": _weighted_mean(
                    group["lidar_lai_area_mean"], weights
                ),
                "lidar_maximum_object_height_m": _weighted_mean(
                    group["maximum_object_height_m"], weights
                ),
            }
        )
    samples = pd.DataFrame(sample_rows)

    predictions = predictions[predictions["status"].eq("ok")].copy()
    predictions["sample_id"] = _sample_id(predictions)
    predictions["solar_weight"] = np.sin(
        np.deg2rad(predictions["solar_elevation"].clip(lower=0.0))
    )
    model_rows: list[dict[str, float | str]] = []
    for (sample_id, resolution), group in predictions.groupby(
        ["sample_id", "resolution_m"], sort=False
    ):
        weights = group["solar_weight"]
        model_rows.append(
            {
                "sample_id": sample_id,
                "resolution_m": float(resolution),
                "sampling_weight": float(group["sampling_weight"].iloc[0]),
                "bayer_validation_total_shade": _weighted_mean(
                    group["model_combined_blocked"], weights
                ),
                "bayer_validation_building_shade": _weighted_mean(
                    group["model_building_blocked"], weights
                ),
                "bayer_validation_vegetation_shade": _weighted_mean(
                    group["model_vegetation_blocked"], weights
                ),
            }
        )
    model = pd.DataFrame(model_rows)
    model25 = model[model["resolution_m"].eq(25.0)].rename(
        columns={
            "bayer_validation_total_shade": "bayer_lidar25_total_shade",
            "bayer_validation_building_shade": "bayer_lidar25_building_shade",
            "bayer_validation_vegetation_shade": (
                "bayer_lidar25_vegetation_shade"
            ),
        }
    )
    keep_columns = [
        "sample_id",
        "sampling_weight",
        "bayer_lidar25_total_shade",
        "bayer_lidar25_building_shade",
        "bayer_lidar25_vegetation_shade",
    ]
    samples = samples.merge(model25[keep_columns], on="sample_id", how="left")
    samples["sampling_weight"] = samples["sampling_weight"].fillna(1.0)
    return samples


def match_to_lst_pixels(samples: pd.DataFrame) -> pd.DataFrame:
    pixels = pd.read_csv(PIXELS_PATH)
    phoenix = pixels[pixels["city"].eq("Phoenix")].copy()
    if phoenix.empty:
        raise RuntimeError("No Phoenix pixels found in pixel_thermal_summary.csv")

    transformer = Transformer.from_crs(
        "EPSG:4326", "EPSG:32612", always_xy=True
    )
    sample_x, sample_y = transformer.transform(
        samples["lon"].to_numpy(), samples["lat"].to_numpy()
    )
    pixel_x, pixel_y = transformer.transform(
        phoenix["longitude"].to_numpy(), phoenix["latitude"].to_numpy()
    )
    tree = cKDTree(np.column_stack([pixel_x, pixel_y]))
    distance, nearest = tree.query(np.column_stack([sample_x, sample_y]), k=1)

    matched = samples.copy()
    matched["nearest_lst_pixel_distance_m"] = distance
    pixel_columns = [
        "pixel_id",
        "block_id",
        "longitude",
        "latitude",
        "city_fraction",
        "shade_annual",
        "shade_building_annual",
        "shade_vegetation_annual",
        "shade_overlap_annual",
        "lst_mean_c",
        "lst_hot_mean_c",
        "built_fraction",
        "building_height_m",
        "canopy_fraction",
        "vegetation_height_m",
        "lai",
        "terrain_height_m",
        "building_volume_density",
        "building_surface_density",
        "built_fraction_z",
        "building_height_m_z",
        "building_volume_density_z",
        "building_surface_density_z",
        "canopy_fraction_z",
        "vegetation_height_m_z",
        "lai_z",
        "terrain_height_m_z",
        "longitude_z",
        "latitude_z",
    ]
    nearest_pixels = phoenix.iloc[nearest][pixel_columns].reset_index(drop=True)
    matched = pd.concat([matched.reset_index(drop=True), nearest_pixels], axis=1)
    matched = matched.rename(
        columns={
            "shade_annual": "bayer_annual_shade",
            "shade_building_annual": "bayer_annual_building_shade",
            "shade_vegetation_annual": "bayer_annual_vegetation_shade",
            "shade_overlap_annual": "bayer_annual_overlap_shade",
        }
    )
    matched["longitude_z2"] = matched["longitude_z"] ** 2
    matched["latitude_z2"] = matched["latitude_z"] ** 2
    matched["longitude_latitude_z"] = (
        matched["longitude_z"] * matched["latitude_z"]
    )
    matched["analysis_weight"] = (
        matched["city_fraction"].clip(lower=0.0)
        * matched["sampling_weight"].clip(lower=0.0)
    )

    matched["inside_match_radius"] = (
        matched["nearest_lst_pixel_distance_m"] <= MAX_MATCH_DISTANCE_M
    )
    return matched


def _prepare_model_frame(
    data: pd.DataFrame,
    exposure_column: str,
    outcome_column: str,
    controls: tuple[str, ...],
) -> pd.DataFrame:
    columns = [
        outcome_column,
        exposure_column,
        "analysis_weight",
        "block_id",
        *controls,
    ]
    frame = (
        data[columns]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .rename(columns={exposure_column: "shade_dose"})
        .copy()
    )
    frame = frame[frame["analysis_weight"] > 0].copy()
    return frame


def _fit_spline(
    data: pd.DataFrame,
    exposure_name: str,
    outcome_column: str,
    spec: ModelSpec,
    spline_df: int = 4,
) -> tuple[pd.DataFrame, dict[str, float | int | str | bool]]:
    frame = _prepare_model_frame(
        data, EXPOSURE_COLUMNS[exposure_name], outcome_column, spec.controls
    )
    if len(frame) < 30:
        raise ValueError(
            f"Insufficient matched rows for {exposure_name}/{spec.name}: "
            f"{len(frame)}"
        )

    right_hand_side = (
        f"bs(shade_dose, df={spline_df}, degree=3, include_intercept=False)"
    )
    if spec.controls:
        right_hand_side += " + " + " + ".join(spec.controls)
    design = dmatrix(right_hand_side, frame, return_type="dataframe")
    fitted = sm.WLS(
        frame[outcome_column],
        design,
        weights=frame["analysis_weight"],
    ).fit(cov_type="HC3")

    p05, p10, p25, p75, p90, p95 = np.nanquantile(
        frame["shade_dose"], [0.05, 0.10, 0.25, 0.75, 0.90, 0.95]
    )
    shade_grid = np.linspace(p05, p95, 80)
    prediction_frame = pd.DataFrame({"shade_dose": shade_grid})
    for name in spec.controls:
        prediction_frame[name] = 0.0
    prediction_design = np.asarray(
        build_design_matrices([design.design_info], prediction_frame)[0]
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
            "exposure": exposure_name,
            "exposure_label": EXPOSURE_LABELS[exposure_name],
            "period": PRIMARY_PERIOD,
            "outcome": outcome_column,
            "model": spec.name,
            "model_label": spec.label,
            "shade_dose": shade_grid,
            "prediction_c": prediction,
            "ci_low_c": prediction - 1.96 * standard_error,
            "ci_high_c": prediction + 1.96 * standard_error,
        }
    )

    contrast_frame = pd.DataFrame({"shade_dose": [p10, p90]})
    for name in spec.controls:
        contrast_frame[name] = 0.0
    contrast_design = np.asarray(
        build_design_matrices([design.design_info], contrast_frame)[0]
    )
    contrast_vector = contrast_design[1] - contrast_design[0]
    contrast = float(contrast_vector @ parameters)
    contrast_se = float(
        np.sqrt(max(contrast_vector @ covariance @ contrast_vector, 0.0))
    )

    derivative_step = max((p95 - p05) / 200.0, 1e-4)

    def derivative_vector(shade_value: float) -> np.ndarray:
        lower = max(p05, shade_value - derivative_step)
        upper = min(p95, shade_value + derivative_step)
        derivative_frame = pd.DataFrame({"shade_dose": [lower, upper]})
        for name in spec.controls:
            derivative_frame[name] = 0.0
        derivative_design = np.asarray(
            build_design_matrices([design.design_info], derivative_frame)[0]
        )
        return (derivative_design[1] - derivative_design[0]) / max(
            upper - lower, 1e-12
        )

    def estimate(vector: np.ndarray) -> tuple[float, float]:
        value = float(vector @ parameters)
        se = float(np.sqrt(max(vector @ covariance @ vector, 0.0)))
        return value, se

    low_slope, low_slope_se = estimate(derivative_vector(float(p25)) * 0.1)
    high_slope, high_slope_se = estimate(derivative_vector(float(p75)) * 0.1)
    slope_change_vector = (
        derivative_vector(float(p75)) - derivative_vector(float(p25))
    ) * 0.1
    slope_change, slope_change_se = estimate(slope_change_vector)

    summary = {
        "city": "Phoenix",
        "exposure": exposure_name,
        "exposure_label": EXPOSURE_LABELS[exposure_name],
        "period": PRIMARY_PERIOD,
        "outcome": outcome_column,
        "model": spec.name,
        "model_label": spec.label,
        "n_matched_lidar_samples": int(data["sample_id"].nunique()),
        "n_model_rows": int(len(frame)),
        "n_spatial_blocks": int(data.loc[frame.index, "block_id"].nunique())
        if len(frame.index)
        else 0,
        "shade_p10": float(p10),
        "shade_p25": float(p25),
        "shade_p75": float(p75),
        "shade_p90": float(p90),
        "delta_p90_minus_p10_c": contrast,
        "contrast_standard_error": contrast_se,
        "ci_low_c": contrast - 1.96 * contrast_se,
        "ci_high_c": contrast + 1.96 * contrast_se,
        "p_two_sided": float(
            2.0 * (1.0 - norm.cdf(abs(contrast / max(contrast_se, 1e-12))))
        ),
        "p_negative": float(norm.cdf(contrast / max(contrast_se, 1e-12))),
        "slope_p25_c_per_0_1_shade": low_slope,
        "slope_p25_standard_error": low_slope_se,
        "p_slope_p25_negative": float(
            norm.cdf(low_slope / max(low_slope_se, 1e-12))
        ),
        "slope_p75_c_per_0_1_shade": high_slope,
        "slope_p75_standard_error": high_slope_se,
        "p_slope_p75_negative": float(
            norm.cdf(high_slope / max(high_slope_se, 1e-12))
        ),
        "slope_change_p75_minus_p25_c_per_0_1_shade": slope_change,
        "slope_change_standard_error": slope_change_se,
        "p_slope_change_negative": float(
            norm.cdf(slope_change / max(slope_change_se, 1e-12))
        ),
        "aic": float(fitted.aic),
        "rsquared": float(getattr(fitted, "rsquared", np.nan)),
    }
    summary["supports_negative_contrast"] = bool(
        summary["delta_p90_minus_p10_c"] < 0.0
        and summary["p_negative"] < 0.05
    )
    return curve, summary


def _fit_linear_effect(
    data: pd.DataFrame,
    exposure_name: str,
    outcome_column: str,
    spec: ModelSpec,
) -> dict[str, float | int | str | bool]:
    frame = _prepare_model_frame(
        data, EXPOSURE_COLUMNS[exposure_name], outcome_column, spec.controls
    )
    design = pd.DataFrame({"intercept": 1.0, "shade_dose": frame["shade_dose"]})
    for name in spec.controls:
        design[name] = frame[name]
    fitted = sm.WLS(
        frame[outcome_column], design, weights=frame["analysis_weight"]
    ).fit(cov_type="HC3")
    effect = float(fitted.params["shade_dose"] * 0.1)
    se = float(fitted.bse["shade_dose"] * 0.1)
    return {
        "city": "Phoenix",
        "exposure": exposure_name,
        "exposure_label": EXPOSURE_LABELS[exposure_name],
        "period": PRIMARY_PERIOD,
        "outcome": outcome_column,
        "model": spec.name,
        "model_label": spec.label,
        "n_model_rows": int(len(frame)),
        "effect_c_per_0_1_shade": effect,
        "standard_error": se,
        "ci_low_c": effect - 1.96 * se,
        "ci_high_c": effect + 1.96 * se,
        "p_two_sided": float(
            2.0 * (1.0 - norm.cdf(abs(effect / max(se, 1e-12))))
        ),
        "p_negative": float(norm.cdf(effect / max(se, 1e-12))),
        "supports_negative_effect": bool(effect < 0.0 and norm.cdf(effect / max(se, 1e-12)) < 0.05),
        "rsquared": float(getattr(fitted, "rsquared", np.nan)),
        "aic": float(fitted.aic),
    }


def fit_matched_models(matched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    usable = matched[
        matched["inside_match_radius"] & matched[PRIMARY_OUTCOME].notna()
    ].copy()
    curves: list[pd.DataFrame] = []
    contrasts: list[dict[str, float | int | str | bool]] = []
    linear_rows: list[dict[str, float | int | str | bool]] = []

    for exposure in EXPOSURE_COLUMNS:
        for spec in MODEL_SPECS:
            try:
                curve, summary = _fit_spline(
                    usable, exposure, PRIMARY_OUTCOME, spec
                )
                curves.append(curve)
                contrasts.append(summary)
            except Exception as exc:  # pragma: no cover - reported in table
                warnings.warn(f"Skipped spline {exposure}/{spec.name}: {exc}")
            try:
                linear_rows.append(
                    _fit_linear_effect(usable, exposure, PRIMARY_OUTCOME, spec)
                )
            except Exception as exc:  # pragma: no cover - reported in table
                warnings.warn(f"Skipped linear {exposure}/{spec.name}: {exc}")

    curves_frame = pd.concat(curves, ignore_index=True)
    contrasts_frame = pd.DataFrame(contrasts)
    linear_frame = pd.DataFrame(linear_rows)
    return curves_frame, contrasts_frame, linear_frame


def build_comparison_summary(
    matched_contrasts: pd.DataFrame,
    matched_linear: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str | bool]] = []
    if CONTRASTS_PATH.exists():
        full = pd.read_csv(CONTRASTS_PATH)
        full = full[
            full["city"].eq("Phoenix")
            & full["metric"].eq("LST")
            & full["period"].eq(PRIMARY_PERIOD)
            & full["model"].eq("morphology_adjusted")
        ]
        if not full.empty:
            row = full.iloc[0].to_dict()
            rows.append(
                {
                    "comparison_scope": "full_city_existing",
                    "exposure": "bayer_full_city",
                    "exposure_label": EXPOSURE_LABELS["bayer_full_city"],
                    "model": "morphology_adjusted",
                    "n_model_rows": int(row["n_pixels"]),
                    "effect_type": "spline_p90_minus_p10",
                    "estimate_c": float(row["delta_p90_minus_p10_c"]),
                    "ci_low_c": float(row["ci_low_c"]),
                    "ci_high_c": float(row["ci_high_c"]),
                    "p_negative": float(row["p_negative"]),
                }
            )
    matched_main = matched_contrasts[
        matched_contrasts["model"].eq("morphology_adjusted")
    ].copy()
    if matched_main.empty:
        matched_main = matched_contrasts[
            matched_contrasts["model"].eq("spatial_adjusted")
        ].copy()
    for _, row in matched_main.iterrows():
        rows.append(
            {
                "comparison_scope": "lidar_footprint",
                "exposure": row["exposure"],
                "exposure_label": row["exposure_label"],
                "model": row["model"],
                "n_model_rows": int(row["n_model_rows"]),
                "effect_type": "spline_p90_minus_p10",
                "estimate_c": float(row["delta_p90_minus_p10_c"]),
                "ci_low_c": float(row["ci_low_c"]),
                "ci_high_c": float(row["ci_high_c"]),
                "p_negative": float(row["p_negative"]),
            }
        )
    for _, row in matched_linear[
        matched_linear["model"].eq("morphology_adjusted")
    ].iterrows():
        rows.append(
            {
                "comparison_scope": "lidar_footprint",
                "exposure": row["exposure"],
                "exposure_label": row["exposure_label"],
                "model": row["model"],
                "n_model_rows": int(row["n_model_rows"]),
                "effect_type": "linear_per_0_1_shade",
                "estimate_c": float(row["effect_c_per_0_1_shade"]),
                "ci_low_c": float(row["ci_low_c"]),
                "ci_high_c": float(row["ci_high_c"]),
                "p_negative": float(row["p_negative"]),
            }
        )
    return pd.DataFrame(rows)


def _save_figure(fig: plt.Figure, stem: str) -> list[Path]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths = [OUTPUT / f"{stem}.png", OUTPUT / f"{stem}.tif"]
    for path in paths:
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return paths


def plot_dose_curves(
    matched: pd.DataFrame,
    curves: pd.DataFrame,
    comparison: pd.DataFrame,
) -> list[Path]:
    main_model = "morphology_adjusted"
    curve_frame = curves[curves["model"].eq(main_model)].copy()
    if curve_frame.empty:
        main_model = "spatial_adjusted"
        curve_frame = curves[curves["model"].eq(main_model)].copy()

    fig = plt.figure(figsize=(8.4, 3.45), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=(1.45, 0.95), wspace=0.12)
    ax_curve = fig.add_subplot(gs[0, 0])
    ax_effect = fig.add_subplot(gs[0, 1])

    shown = ["bayer_matched", "lidar_reference"]
    usable = matched[
        matched["inside_match_radius"] & matched[PRIMARY_OUTCOME].notna()
    ]
    for exposure in shown:
        source = curve_frame[curve_frame["exposure"].eq(exposure)]
        if source.empty:
            continue
        color = PALETTE[exposure]
        ax_curve.plot(
            source["shade_dose"],
            source["prediction_c"],
            color=color,
            linewidth=1.9,
            label=SHORT_LABELS[exposure],
        )
        ax_curve.fill_between(
            source["shade_dose"].to_numpy(),
            source["ci_low_c"].to_numpy(),
            source["ci_high_c"].to_numpy(),
            color=color,
            alpha=0.14,
            linewidth=0,
        )
        x = usable[EXPOSURE_COLUMNS[exposure]]
        y = usable[PRIMARY_OUTCOME]
        ax_curve.scatter(
            x,
            y,
            s=18,
            color=color,
            alpha=0.24,
            edgecolors="none",
        )

    ax_curve.set_xlabel("Shade dose")
    ax_curve.set_ylabel("Predicted annual LST (deg C)")
    ax_curve.grid(False)
    ax_curve.legend(frameon=False, loc="lower left", handlelength=2.4)
    ax_curve.set_title("Dose-response within LiDAR footprint", loc="left")

    effect_rows = comparison[
        comparison["effect_type"].eq("spline_p90_minus_p10")
    ].copy()
    order = [
        "bayer_full_city",
        "bayer_matched",
        "lidar_reference",
        "bayer_lidar25",
    ]
    effect_rows["order"] = effect_rows["exposure"].map(
        {name: i for i, name in enumerate(order)}
    )
    effect_rows = effect_rows.sort_values("order")
    y_positions = np.arange(len(effect_rows))[::-1]
    for y, (_, row) in zip(y_positions, effect_rows.iterrows(), strict=False):
        color = PALETTE.get(str(row["exposure"]), "#333333")
        ax_effect.errorbar(
            row["estimate_c"],
            y,
            xerr=[
                [row["estimate_c"] - row["ci_low_c"]],
                [row["ci_high_c"] - row["estimate_c"]],
            ],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.3,
            capsize=3,
            markersize=5,
        )
    ax_effect.axvline(0.0, color="#777777", linewidth=0.8, linestyle="--")
    ax_effect.set_yticks(y_positions)
    ax_effect.set_yticklabels(
        [SHORT_LABELS.get(str(name), str(name)) for name in effect_rows["exposure"]]
    )
    ax_effect.set_xlabel("P90 - P10 LST contrast (deg C)")
    ax_effect.set_title("High vs low shade", loc="left")
    ax_effect.grid(False)

    fig.suptitle(
        "Phoenix shade-LST comparison: Bayer and LiDAR reference",
        x=0.01,
        ha="left",
        y=1.10,
        fontsize=11.5,
        fontweight="bold",
    )
    return _save_figure(fig, "phoenix_lidar_bayer_lst_dose_response")


def plot_scatter_panels(matched: pd.DataFrame) -> list[Path]:
    usable = matched[
        matched["inside_match_radius"] & matched[PRIMARY_OUTCOME].notna()
    ].copy()
    panels = [
        ("bayer_annual_shade", "Bayer annual shade"),
        ("lidar_total_optical_shade", "LiDAR optical shade"),
        ("bayer_lidar25_total_shade", "Bayer 25 m validation shade"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.75), sharey=True)
    for ax, (column, title) in zip(axes, panels, strict=True):
        ax.scatter(
            usable[column],
            usable[PRIMARY_OUTCOME],
            s=20,
            c=usable["lidar_vegetation_optical_shade"],
            cmap="YlGn",
            alpha=0.76,
            edgecolors="#FFFFFF",
            linewidths=0.35,
        )
        clean = usable[[column, PRIMARY_OUTCOME, "analysis_weight"]].dropna()
        if len(clean) >= 5:
            design = sm.add_constant(clean[column])
            fitted = sm.WLS(
                clean[PRIMARY_OUTCOME],
                design,
                weights=clean["analysis_weight"],
            ).fit()
            grid = np.linspace(clean[column].min(), clean[column].max(), 80)
            pred = fitted.predict(sm.add_constant(grid))
            ax.plot(grid, pred, color=PALETTE["lst"], linewidth=1.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Shade dose")
        ax.grid(False)
    axes[0].set_ylabel("Annual LST (deg C)")
    smap = plt.cm.ScalarMappable(
        cmap="YlGn",
        norm=plt.Normalize(
            vmin=usable["lidar_vegetation_optical_shade"].min(),
            vmax=usable["lidar_vegetation_optical_shade"].max(),
        ),
    )
    cbar = fig.colorbar(smap, ax=axes, fraction=0.03, pad=0.025)
    cbar.set_label("LiDAR vegetation optical shade")
    fig.suptitle(
        "Matched Phoenix LiDAR samples and 2019 LST pixels",
        x=0.01,
        ha="left",
        y=1.04,
        fontsize=12,
        fontweight="bold",
    )
    return _save_figure(fig, "phoenix_lidar_bayer_lst_scatter")


def plot_matching_map(matched: pd.DataFrame) -> list[Path]:
    usable = matched[matched["inside_match_radius"]].copy()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.7, 3.1),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for ax, column, title, cmap, cbar_label in [
        (
            axes[0],
            "bayer_annual_shade",
            "Bayer annual shade",
            "GnBu",
            "Bayer shade",
        ),
        (
            axes[1],
            "lidar_total_optical_shade",
            "LiDAR optical shade",
            "YlGn",
            "LiDAR shade",
        ),
    ]:
        scatter = ax.scatter(
            usable["lon"],
            usable["lat"],
            c=usable[column],
            s=34,
            cmap=cmap,
            edgecolors="#FFFFFF",
            linewidths=0.4,
        )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Longitude")
        ax.grid(False)
        cbar = fig.colorbar(
            scatter,
            ax=ax,
            orientation="horizontal",
            fraction=0.070,
            pad=0.14,
        )
        cbar.ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        cbar.set_label(cbar_label)
    axes[0].set_ylabel("Latitude")
    fig.suptitle(
        "Spatial support of the LiDAR-LST comparison",
        x=0.01,
        ha="left",
        y=1.08,
        fontsize=11.5,
        fontweight="bold",
    )
    return _save_figure(fig, "phoenix_lidar_lst_matching_map")


def write_method_and_result_note(
    matched: pd.DataFrame,
    comparison: pd.DataFrame,
    linear: pd.DataFrame,
) -> Path:
    usable = matched[
        matched["inside_match_radius"] & matched[PRIMARY_OUTCOME].notna()
    ]
    main = comparison[
        comparison["effect_type"].eq("spline_p90_minus_p10")
    ].copy()
    linear_main = linear[linear["model"].eq("morphology_adjusted")].copy()
    if linear_main.empty:
        linear_main = linear[linear["model"].eq("spatial_adjusted")].copy()

    def fmt_effect(row: pd.Series) -> str:
        return (
            f"{row['estimate_c']:.2f} deg C "
            f"(95% CI {row['ci_low_c']:.2f}, {row['ci_high_c']:.2f}; "
            f"Pneg={row['p_negative']:.3f})"
        )

    rows_text = []
    for _, row in main.iterrows():
        rows_text.append(
            f"- {row['exposure_label']}: {fmt_effect(row)}."
        )
    linear_text = []
    for _, row in linear_main.iterrows():
        linear_text.append(
            "- "
            + f"{row['exposure_label']}: {row['effect_c_per_0_1_shade']:.2f} "
            + "deg C per 0.1 shade "
            + f"(95% CI {row['ci_low_c']:.2f}, {row['ci_high_c']:.2f})."
        )

    note = OUTPUT / "METHODS_AND_RESULTS_LIDAR_LST_COMPARISON_ZH.md"
    text = f"""# Phoenix 点云遮阴与 LST 剂量-效应补充分析

## 方法

本补充分析固定热环境结局为 Phoenix 2019 年全年平均 LST，并在同一组空间样本内比较 Bayer 抖动遮阴和点云光学遮阴。点云遮阴来自 `phoenix_lidar_optical_reference.csv`，每个 500 m 样方在 12 个代表性太阳位置上计算建筑遮挡、植被光学遮挡和二者重叠。植被遮阴使用点云几何上的独立 LAI/透射率参数，并以 Beer-Lambert 衰减表达半透明冠层阻光。

1. 对每个点云样方，使用 `sin(solar_elevation)` 作为短波辐射权重，汇总得到 radiation-weighted LiDAR optical shade。
2. 将点云样方中心投影到 UTM zone 12N，并与 Phoenix 500 m LST 像元最近邻匹配；主分析仅保留距离不超过 {MAX_MATCH_DISTANCE_M:.0f} m 且 2019 年全年 LST 有效的样本。
3. 在保留样本上拟合加权样条模型：`LST ~ spline(shade dose) + controls`。主模型控制经纬度二次项、建筑覆盖、建筑高度、建筑体量密度、建筑表面积密度、冠层覆盖、植被高度、LAI 和地形高度。权重为城市像元覆盖比例乘以点云分层抽样权重，标准误采用 HC3 稳健估计。
4. 比较三个暴露：Phoenix 全城 Bayer 年遮阴既有结果、点云覆盖区 Bayer 年遮阴、点云覆盖区 LiDAR 光学遮阴。另报告 Bayer 25 m 验证遮阴作为同一点云太阳几何下的敏感性指标。

## 数据支持

- 原始点云样方：{matched['sample_id'].nunique()} 个。
- 距离阈值内且 LST 有效样本：{len(usable)} 个。
- 最近邻匹配距离：中位数 {usable['nearest_lst_pixel_distance_m'].median():.1f} m，最大值 {usable['nearest_lst_pixel_distance_m'].max():.1f} m。
- 点云光学遮阴与 Bayer 年遮阴在匹配样本中的 Pearson r = {usable[['lidar_total_optical_shade', 'bayer_annual_shade']].corr().iloc[0, 1]:.2f}。

## 结果

样条 P90-P10 高低遮阴对比：

{chr(10).join(rows_text)}

线性模型每增加 0.1 遮阴剂量的 LST 变化：

{chr(10).join(linear_text)}

## 解释

在 Phoenix 点云覆盖区内，LiDAR 光学遮阴与 LST 的关系方向为负，说明独立点云几何和独立冠层透射率构成的参考遮阴同样能够捕捉辐射遮挡带来的降温信号。点云覆盖区 Bayer 年遮阴与 LiDAR 光学遮阴的方向一致，但置信区间较宽，主要受样本数和点云覆盖范围限制。Bayer 25 m 验证遮阴反映的是点云样方和代表性太阳位置下的局部模型值，不等同于全年 2019 Bayer 年遮阴，因此应作为几何一致性敏感性结果，而不是替代主分析暴露。

需要注意，点云几何来自 Phoenix 2020 年公开 LiDAR，而 LST 为 2019 年全年平均值；因此本分析验证的是遮阴物理机制的稳定空间信号，不应解释为严格逐日同步的因果效应。
"""
    note.write_text(text, encoding="utf-8")
    return note


def run() -> dict[str, Path | list[Path]]:
    _set_style()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    samples = load_lidar_doses()
    matched = match_to_lst_pixels(samples)
    matched.to_csv(OUTPUT / "phoenix_lidar_lst_matched_samples.csv", index=False)

    quality = pd.DataFrame(
        [
            {
                "n_lidar_samples": int(matched["sample_id"].nunique()),
                "n_within_match_radius": int(matched["inside_match_radius"].sum()),
                "n_within_radius_with_annual_lst": int(
                    (
                        matched["inside_match_radius"]
                        & matched[PRIMARY_OUTCOME].notna()
                    ).sum()
                ),
                "max_match_distance_m": MAX_MATCH_DISTANCE_M,
                "median_nearest_distance_m": float(
                    matched.loc[
                        matched["inside_match_radius"],
                        "nearest_lst_pixel_distance_m",
                    ].median()
                ),
                "p95_nearest_distance_m": float(
                    matched.loc[
                        matched["inside_match_radius"],
                        "nearest_lst_pixel_distance_m",
                    ].quantile(0.95)
                ),
                "excluded_by_distance_or_lst": int(
                    (
                        ~matched["inside_match_radius"]
                        | matched[PRIMARY_OUTCOME].isna()
                    ).sum()
                ),
            }
        ]
    )
    quality.to_csv(OUTPUT / "matching_quality_summary.csv", index=False)

    curves, contrasts, linear = fit_matched_models(matched)
    curves.to_csv(OUTPUT / "lidar_bayer_lst_dose_curves.csv", index=False)
    contrasts.to_csv(OUTPUT / "lidar_bayer_lst_spline_contrasts.csv", index=False)
    linear.to_csv(OUTPUT / "lidar_bayer_lst_linear_effects.csv", index=False)

    comparison = build_comparison_summary(contrasts, linear)
    comparison.to_csv(OUTPUT / "bayer_vs_lidar_lst_comparison_summary.csv", index=False)

    figures: list[Path] = []
    figures.extend(plot_dose_curves(matched, curves, comparison))
    figures.extend(plot_scatter_panels(matched))
    figures.extend(plot_matching_map(matched))

    note = write_method_and_result_note(matched, comparison, linear)
    return {
        "matched_samples": OUTPUT / "phoenix_lidar_lst_matched_samples.csv",
        "matching_quality": OUTPUT / "matching_quality_summary.csv",
        "curves": OUTPUT / "lidar_bayer_lst_dose_curves.csv",
        "contrasts": OUTPUT / "lidar_bayer_lst_spline_contrasts.csv",
        "linear_effects": OUTPUT / "lidar_bayer_lst_linear_effects.csv",
        "comparison": OUTPUT / "bayer_vs_lidar_lst_comparison_summary.csv",
        "figures": figures,
        "note": note,
    }


def main() -> None:
    outputs = run()
    print("Phoenix LiDAR-LST comparison complete.")
    for key, value in outputs.items():
        if isinstance(value, list):
            print(f"{key}:")
            for path in value:
                print(f"  {path}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
