from urban_shade.real_multiscale import _weighted_statistics


def test_weighted_statistics_respect_city_fraction():
    import numpy as np

    values = np.array([[0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    weights = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    result = _weighted_statistics(values, weights)
    assert np.isclose(result["mean_blocking"], 0.75)
    assert np.isclose(result["minimum"], 0.5)
    assert np.isclose(result["maximum"], 1.0)
