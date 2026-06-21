from __future__ import annotations

import numpy as np

from .types import CoarseScene, OpticalParameters, RayResult


def continuous_fraction_baseline(
    scene: CoarseScene,
    physics: OpticalParameters,
    *,
    azimuth_deg: float,
    elevation_deg: float,
    cells_per_coarse_side: int,
) -> RayResult:
    """
    Homogeneous fractional slab baseline.

    This baseline conserves coarse fractions but contains no horizontal
    geometry and therefore no azimuthal response. Elevation changes optical
    path length through the slab.
    """
    sin_elevation = max(np.sin(np.deg2rad(elevation_deg)), 1e-6)
    built = np.clip(scene.built_fraction, 0.0, 1.0 - 1e-6)
    building_t_coarse = np.power(1.0 - built, 1.0 / sin_elevation)
    vegetation_t_coarse = np.exp(
        -physics.extinction_coefficient
        * physics.clumping_index
        * scene.lai
        / sin_elevation
    )
    terrain_t_coarse = np.ones_like(building_t_coarse)

    repeat = int(cells_per_coarse_side)
    expand = lambda value: np.repeat(
        np.repeat(value, repeat, axis=0), repeat, axis=1
    ).astype(np.float32)
    building_t = expand(building_t_coarse)
    vegetation_t = expand(vegetation_t_coarse)
    terrain_t = expand(terrain_t_coarse)
    return RayResult(
        building_transmittance=building_t,
        vegetation_transmittance=vegetation_t,
        terrain_transmittance=terrain_t,
        combined_transmittance=building_t * vegetation_t * terrain_t,
        azimuth_deg=float(azimuth_deg),
        elevation_deg=float(elevation_deg),
    )

