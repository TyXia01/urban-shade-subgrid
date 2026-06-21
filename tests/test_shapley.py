import numpy as np

from urban_shade.attribution import shapley_blocking_contributions
from urban_shade.types import RayResult


def test_shapley_contributions_close_combined_blocking():
    rng = np.random.default_rng(42)
    building_t = rng.choice([0.0, 1.0], size=(8, 7)).astype(np.float32)
    vegetation_t = rng.uniform(0.1, 1.0, size=(8, 7)).astype(np.float32)
    terrain_t = rng.choice([0.0, 1.0], size=(8, 7)).astype(np.float32)
    combined_t = building_t * vegetation_t * terrain_t
    result = RayResult(
        building_transmittance=building_t,
        vegetation_transmittance=vegetation_t,
        terrain_transmittance=terrain_t,
        combined_transmittance=combined_t,
        azimuth_deg=90.0,
        elevation_deg=35.0,
    )
    shares = shapley_blocking_contributions(result)
    assert np.allclose(sum(shares), 1.0 - combined_t, atol=1e-6)
    assert all(np.all(share >= -1e-7) for share in shares)
