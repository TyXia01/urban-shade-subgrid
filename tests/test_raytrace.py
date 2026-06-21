import math

import numpy as np

from urban_shade.attribution import decompose_blocking
from urban_shade.raytrace import trace_one_direction
from urban_shade.types import VoxelScene


def empty_scene(nx=12, ny=5, nz=12):
    shape = (ny, nx, nz)
    return VoxelScene(
        terrain=np.zeros(shape, dtype=bool),
        building=np.zeros(shape, dtype=bool),
        vegetation_tau=np.zeros(shape, dtype=np.float32),
        dx_m=10.0,
        dy_m=10.0,
        dz_m=5.0,
        ground_top_index=np.zeros((ny, nx), dtype=np.int32),
        receiver_top_index=np.zeros((ny, nx), dtype=np.int32),
    )


def test_empty_scene_is_fully_transmitting():
    scene = empty_scene()
    result = trace_one_direction(scene, 35.0, 40.0)
    assert np.all(result.combined_transmittance == 1.0)


def test_low_sun_building_casts_shadow_to_west():
    scene = empty_scene(nx=20, ny=3, nz=15)
    scene.building[1, 12, :10] = True
    scene.receiver_top_index[1, 12] = 10
    result = trace_one_direction(scene, 90.0, 30.0)
    assert result.building_transmittance[1, 11] == 0.0
    assert result.building_transmittance[1, 12] == 1.0
    assert result.building_transmittance[1, 15] == 1.0


def test_vegetation_is_accumulated_after_building_hit():
    scene = empty_scene(nx=14, ny=3, nz=12)
    scene.building[1, 7, :8] = True
    scene.receiver_top_index[1, 7] = 8
    # For a receptor west of x=7 and sun in the east, x=9 lies behind building.
    scene.vegetation_tau[1, 9, :8] = 0.4
    result = trace_one_direction(scene, 90.0, 15.0)
    assert result.building_transmittance[1, 3] == 0.0
    assert result.vegetation_transmittance[1, 3] < 1.0
    attribution = decompose_blocking(result)
    assert attribution.building_vegetation_joint[1, 3] > 0.0
    assert np.max(np.abs(attribution.closure_error)) < 1e-6


def test_terrain_and_building_are_separate():
    scene = empty_scene(nx=12, ny=3, nz=12)
    scene.terrain[1, 8, :6] = True
    scene.ground_top_index[1, 8] = 6
    scene.receiver_top_index[1, 8] = 6
    result = trace_one_direction(scene, 90.0, 20.0)
    assert result.terrain_transmittance[1, 5] == 0.0
    assert result.building_transmittance[1, 5] == 1.0


def test_vertical_vegetation_matches_beer_lambert():
    scene = empty_scene(nx=3, ny=3, nz=8)
    scene.vegetation_tau[:, :, :4] = 0.25
    result = trace_one_direction(scene, 0.0, 90.0)
    assert math.isclose(
        float(result.vegetation_transmittance[1, 1]),
        math.exp(-1.0),
        rel_tol=1e-6,
    )

