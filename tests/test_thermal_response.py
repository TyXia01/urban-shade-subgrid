from pathlib import Path

import numpy as np
import pandas as pd

from urban_shade.thermal_response import (
    _date_from_name,
    _fit_spline_response,
    _normalise_daily_control_frame,
    _radiation_weighted_shade,
    _random_effects_meta,
    _weighted_mean_axis,
    _weighted_regression,
)


def test_date_parser_accepts_raster_names():
    raster = Path(
        "Cities_Daily_LST_T2m_500m_WGS1984_2019_01_02_Merged.tif"
    )
    assert _date_from_name(raster) == pd.Timestamp("2019-01-02")


def test_weighted_mean_axis_ignores_missing_values():
    values = np.array([[1.0, 3.0], [np.nan, 5.0]])
    weights = np.array([1.0, 3.0])
    result = _weighted_mean_axis(values, weights)
    assert np.allclose(result, [2.5, 5.0])


def test_radiation_weighted_shade_uses_city_day_energy_mask():
    shade = np.array(
        [
            [0.2, 0.8],
            [0.8, 0.2],
            [0.5, 0.5],
        ]
    )
    incoming = np.array(
        [
            [100.0, 300.0],
            [300.0, 100.0],
            [5.0, 5.0],
        ]
    )
    result = _radiation_weighted_shade(
        shade,
        incoming,
        np.array([True, True, False]),
    )
    assert np.allclose(result, [0.65, 0.65])


def test_radiation_weighted_shade_respects_day_subset():
    result = _radiation_weighted_shade(
        np.array([[0.1], [0.9]]),
        np.array([[100.0], [100.0]]),
        np.array([False, True]),
    )
    assert np.allclose(result, [0.9])


def test_weighted_regression_recovers_linear_slope():
    shade = np.linspace(0.0, 1.0, 20)
    design = np.column_stack([np.ones_like(shade), shade])
    outcome = 2.0 - 3.0 * shade
    coefficients, standard_errors, n = _weighted_regression(
        outcome,
        design,
        np.ones_like(shade),
    )
    assert n == 20
    assert np.allclose(coefficients, [2.0, -3.0])
    assert np.all(standard_errors < 1e-10)


def test_random_effects_meta_preserves_negative_direction():
    result = _random_effects_meta(
        np.array([-0.10, -0.05, -0.20, 0.01]),
        np.array([0.03, 0.04, 0.06, 0.05]),
    )
    assert result["effect_c_per_0_1_shade"] < 0.0
    assert result["ci_low_c"] < result["ci_high_c"]
    assert 0.0 <= result["i_squared_pct"] <= 100.0
    assert result["meta_method"] == "REML_modified_Hartung_Knapp"
    assert result["prediction_low_c"] < result["prediction_high_c"]


def test_daily_control_dates_use_year_month_day_columns():
    frame = pd.DataFrame(
        {
            "CityID3280": [1869, 1869],
            "Date": ["2019-01-012", "bad-date"],
            "Year": [2019, 2019],
            "Month": [1, 1],
            "Day": [1.0, 2.0],
            "mean": [3.5, 4.5],
        }
    )
    result = _normalise_daily_control_frame(
        frame,
        city_column="CityID3280",
        value_column="mean",
        output_column="wind_speed_m_s",
        year=2019,
    )
    assert result["date"].tolist() == [
        pd.Timestamp("2019-01-01"),
        pd.Timestamp("2019-01-02"),
    ]
    assert result["wind_speed_m_s"].tolist() == [3.5, 4.5]


def test_spline_shape_test_detects_increasingly_negative_response():
    rng = np.random.default_rng(42)
    shade = np.linspace(0.05, 0.95, 800)
    frame = pd.DataFrame(
        {
            "temperature": 35.0 - 2.0 * shade - 2.0 * shade**2
            + rng.normal(0.0, 0.05, len(shade)),
            "shade_mean": shade,
            "city_fraction": np.ones(len(shade)),
            "block_id": np.repeat(np.arange(80), 10),
            "longitude_z": rng.normal(size=len(shade)),
            "latitude_z": rng.normal(size=len(shade)),
        }
    )
    _, result = _fit_spline_response(
        frame,
        "temperature",
        spline_df=4,
        model_name="spatial_adjusted",
    )
    assert result["delta_p90_minus_p10_c"] < 0.0
    assert result["slope_p25_c_per_0_1_shade"] < 0.0
    assert result["slope_p75_c_per_0_1_shade"] < 0.0
    assert (
        result[
            "slope_change_p75_minus_p25_c_per_0_1_shade"
        ]
        < 0.0
    )
