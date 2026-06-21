import numpy as np

from urban_shade.aggregation import area_weighted_resample, block_mean
from urban_shade.types import CoarseScene, GridSpec, OpticalParameters
from urban_shade.voxel import voxelize_scene


def test_grid_rejects_non_divisible_resolution():
    try:
        GridSpec(
            coarse_resolution_m=500.0,
            subcell_resolution_m=30.0,
            vertical_resolution_m=5.0,
            evaluation_resolution_m=100.0,
        )
    except ValueError as error:
        assert "integer" in str(error)
    else:
        raise AssertionError("Non-divisible grid should fail.")


def test_voxelizer_keeps_terrain_building_and_vegetation_separate():
    scene = CoarseScene(
        built_fraction=np.array([[0.5]], dtype=np.float32),
        building_height_m=np.array([[20.0]], dtype=np.float32),
        canopy_fraction=np.array([[0.5]], dtype=np.float32),
        vegetation_height_m=np.array([[15.0]], dtype=np.float32),
        lai=np.array([[1.5]], dtype=np.float32),
        terrain_height_m=np.array([[10.0]], dtype=np.float32),
    )
    grid = GridSpec(100.0, 10.0, 5.0, 20.0)
    voxel = voxelize_scene(scene, grid, OpticalParameters())
    assert not np.any(voxel.terrain & voxel.building)
    assert not np.any(voxel.vegetation_tau[voxel.terrain | voxel.building] > 0)
    assert voxel.building.any()
    assert np.any(voxel.vegetation_tau > 0)


def test_block_mean_is_conservative():
    values = np.arange(64, dtype=np.float64).reshape(8, 8)
    aggregated = block_mean(values, 4)
    assert aggregated.shape == (2, 2)
    assert np.isclose(values.mean(), aggregated.mean())


def test_area_weighted_resample_handles_nominal_30m_grid():
    source_resolution = 500.0 / 17.0
    values = np.arange(34 * 34, dtype=np.float32).reshape(34, 34)
    aggregated = area_weighted_resample(
        values,
        source_resolution_m=source_resolution,
        target_resolution_m=100.0,
    )
    assert aggregated.shape == (10, 10)
    assert np.isclose(values.mean(), aggregated.mean(), atol=1e-5)


def test_area_weighted_resample_matches_exact_block_mean():
    values = np.arange(100, dtype=np.float32).reshape(10, 10)
    expected = block_mean(values, 2)
    actual = area_weighted_resample(
        values,
        source_resolution_m=10.0,
        target_resolution_m=20.0,
    )
    assert np.allclose(actual, expected)


def test_area_mean_lai_is_converted_before_canopy_threshold():
    scene = CoarseScene(
        built_fraction=np.array([[0.0]], dtype=np.float32),
        building_height_m=np.array([[0.0]], dtype=np.float32),
        canopy_fraction=np.array([[0.02]], dtype=np.float32),
        vegetation_height_m=np.array([[12.0]], dtype=np.float32),
        # Area mean is low, but canopy-local LAI is 2.0.
        lai=np.array([[0.04]], dtype=np.float32),
        terrain_height_m=np.array([[0.0]], dtype=np.float32),
    )
    grid = GridSpec(100.0, 10.0, 5.0, 20.0)
    voxel = voxelize_scene(scene, grid, OpticalParameters(min_lai=0.1))
    assert np.any(voxel.vegetation_tau > 0.0)
