import numpy as np

from urban_shade.component_distributions import (
    _weighted_boundary_kde,
    _weighted_distribution,
    _weighted_quantiles,
)


def test_weighted_component_quantiles_respect_city_area():
    values = np.array([0.1, 0.5, 0.9])
    weights = np.array([1.0, 8.0, 1.0])
    p10, median, p90 = _weighted_quantiles(
        values,
        weights,
        (0.1, 0.5, 0.9),
    )
    assert p10 <= median <= p90
    assert np.isclose(median, 0.5)


def test_weighted_component_distribution_reports_zero_area():
    result = _weighted_distribution(
        np.array([0.0, 0.5, 1.0]),
        np.array([2.0, 1.0, 1.0]),
    )
    assert np.isclose(result["mean"], 0.375)
    assert np.isclose(result["near_zero_area_fraction"], 0.5)
    assert result["p10"] <= result["median"] <= result["p90"]


def test_weighted_boundary_kde_is_bounded_and_normalized():
    grid = np.linspace(0.0, 1.0, 401)
    density = _weighted_boundary_kde(
        np.array([0.0, 0.1, 0.4, 0.9, 1.0]),
        np.array([3.0, 1.0, 2.0, 1.0, 2.0]),
        grid,
    )
    assert density.shape == grid.shape
    assert np.all(np.isfinite(density))
    assert np.all(density >= 0.0)
    assert np.isclose(np.trapezoid(density, grid), 1.0, atol=1e-3)
