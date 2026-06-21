import numpy as np
import pytest

from urban_shade.cartography import (
    aggregate_period_blocking,
    reproject_blocking_to_wgs84,
)


def test_period_blocking_averages_elevations_by_azimuth():
    fields = np.stack(
        [
            np.full((2, 3), value, dtype=np.float32)
            for value in (1, 2, 3, 4, 5, 6)
        ]
    )
    azimuths = np.array([90, 180, 270, 90, 180, 270], dtype=float)
    periods = aggregate_period_blocking(fields, azimuths)
    assert np.allclose(periods["morning"], 2.5)
    assert np.allclose(periods["midday"], 3.5)
    assert np.allclose(periods["evening"], 4.5)


def test_reprojection_returns_geographic_bounds_and_preserves_range():
    pytest.importorskip("rasterio")
    values = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
    fraction = np.ones((10, 10), dtype=np.float32)
    projected_bounds = (100000.0, 480000.0, 101000.0, 481000.0)
    output, output_fraction, bounds = reproject_blocking_to_wgs84(
        values,
        fraction,
        projected_bounds,
        "EPSG:28992",
    )
    left, bottom, right, top = bounds
    assert output.shape == output_fraction.shape
    assert -180.0 <= left < right <= 180.0
    assert -90.0 <= bottom < top <= 90.0
    assert output.min() >= 0.0
    assert output.max() <= 1.0
    assert output_fraction.max() <= 1.0
