import numpy as np
import pandas as pd

from urban_shade.proxy_cooling import (
    _fit_city_proxy_curve,
    building_geometry_proxies,
    weighted_percentile_rank,
)


def test_building_geometry_proxy_matches_prism_definition():
    result = building_geometry_proxies(
        np.array([0.25]),
        np.array([10.0]),
        pixel_area_m2=10_000.0,
    )
    assert np.isclose(result["building_volume_m3"][0], 25_000.0)
    assert np.isclose(result["building_volume_density"][0], 2.5)
    assert result["building_surface_area_m2"][0] > 2_500.0


def test_weighted_percentile_rank_assigns_equal_rank_to_ties():
    result = weighted_percentile_rank(
        np.array([0.0, 1.0, 1.0, 2.0]),
        np.ones(4),
    )
    assert result[1] == result[2]
    assert np.all(np.diff(result[[0, 1, 3]]) > 0.0)


def test_proxy_spline_detects_synthetic_cooling():
    rng = np.random.default_rng(17)
    exposure = np.linspace(0.01, 0.99, 600)
    frame = pd.DataFrame(
        {
            "temperature": 35.0 - 3.0 * exposure
            + rng.normal(0.0, 0.08, len(exposure)),
            "shade_dose": exposure,
            "lai_dose": rng.uniform(size=len(exposure)),
            "vegetation_height_dose": rng.uniform(
                size=len(exposure)
            ),
            "building_volume_dose": rng.uniform(
                size=len(exposure)
            ),
            "building_surface_dose": rng.uniform(
                size=len(exposure)
            ),
            "longitude_z": rng.normal(size=len(exposure)),
            "latitude_z": rng.normal(size=len(exposure)),
            "terrain_height_m_z": rng.normal(size=len(exposure)),
            "city_fraction": np.ones(len(exposure)),
            "block_id": np.repeat(np.arange(60), 10),
        }
    )
    _, summary = _fit_city_proxy_curve(
        frame,
        outcome="temperature",
        focal_proxy="shade",
        model="conditional",
        spline_df=4,
    )
    assert summary["p90_minus_p10_c"] < 0.0
    assert summary["supports_cooling"]
