import numpy as np

from urban_shade.full_city_multiscale import (
    _dose_statistics,
    _weighted_quantile,
)


def test_weighted_quantile_respects_area_weights():
    result = _weighted_quantile(
        np.array([0.1, 0.5, 0.9]),
        np.array([1.0, 8.0, 1.0]),
        (0.1, 0.5, 0.9),
    )
    assert result[1] == 0.5
    assert result[0] <= result[1] <= result[2]


def test_dose_statistics_use_city_fraction():
    result = _dose_statistics(
        np.array([[0.2, 0.8]]),
        np.array([[3.0, 1.0]]),
    )
    assert np.isclose(result["mean_shade_dose"], 0.35)
    assert result["p10_shade_dose"] <= result["median_shade_dose"]
    assert result["median_shade_dose"] <= result["p90_shade_dose"]
