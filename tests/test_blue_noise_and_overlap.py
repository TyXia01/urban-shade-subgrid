import numpy as np

from urban_shade.occupancy import allocate_fraction
from urban_shade.types import CoarseScene, GridSpec, OpticalParameters
from urban_shade.voxel import voxelize_scene


def test_blue_noise_is_exact_and_repeatable():
    fractions = np.array([[0.37]], dtype=np.float32)
    first = allocate_fraction(
        fractions,
        20,
        method="blue_noise",
        phase=(2, 3),
    )
    second = allocate_fraction(
        fractions,
        20,
        method="blue_noise",
        phase=(2, 3),
    )
    assert np.array_equal(first, second)
    assert int(first.sum()) == int(round(0.37 * 400))


def test_overlap_allowed_retains_canopy_above_low_building():
    scene = CoarseScene(
        built_fraction=np.ones((1, 1), dtype=np.float32),
        building_height_m=np.full((1, 1), 5.0, dtype=np.float32),
        canopy_fraction=np.ones((1, 1), dtype=np.float32),
        vegetation_height_m=np.full((1, 1), 15.0, dtype=np.float32),
        lai=np.full((1, 1), 3.0, dtype=np.float32),
        terrain_height_m=np.zeros((1, 1), dtype=np.float32),
    )
    grid = GridSpec(100.0, 100.0, 5.0, 100.0)
    physics = OpticalParameters()
    excluded = voxelize_scene(
        scene,
        grid,
        physics,
        canopy_avoid_buildings=True,
    )
    allowed = voxelize_scene(
        scene,
        grid,
        physics,
        canopy_avoid_buildings=False,
    )
    assert np.allclose(excluded.vegetation_tau, 0.0)
    assert float(allowed.vegetation_tau.sum()) > 0.0


def test_reference_calibrated_overlap_reserves_requested_area():
    scene = CoarseScene(
        built_fraction=np.array([[0.5]], dtype=np.float32),
        building_height_m=np.array([[5.0]], dtype=np.float32),
        canopy_fraction=np.array([[0.5]], dtype=np.float32),
        vegetation_height_m=np.array([[15.0]], dtype=np.float32),
        lai=np.array([[2.0]], dtype=np.float32),
        terrain_height_m=np.array([[0.0]], dtype=np.float32),
    )
    grid = GridSpec(100.0, 25.0, 5.0, 100.0)
    voxel = voxelize_scene(
        scene,
        grid,
        OpticalParameters(),
        canopy_building_overlap_fraction=np.array(
            [[0.25]],
            dtype=np.float32,
        ),
    )
    building_columns = voxel.building.any(axis=2)
    canopy_columns = voxel.vegetation_tau.any(axis=2)
    assert np.count_nonzero(building_columns & canopy_columns) == 4
