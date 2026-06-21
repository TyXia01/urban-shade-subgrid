from __future__ import annotations

import numpy as np
import pandas as pd

from urban_shade.lidar_validation import (
    rectangle_weighted_mean,
    voxelize_lidar_reference,
    weighted_validation_metrics,
)


def test_rectangle_weighted_mean_handles_half_cell_offsets():
    values = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    result = rectangle_weighted_mean(
        values,
        grid_west=0.0,
        grid_south=0.0,
        resolution_m=100.0,
        bounds=(50.0, 50.0, 150.0, 150.0),
    )
    assert np.isclose(result, 1.5)


def test_weighted_metrics_are_zero_for_exact_predictions():
    frame = pd.DataFrame(
        {
            "file": ["a", "b"],
            "reference": [0.2, 0.8],
            "estimate": [0.2, 0.8],
            "sampling_weight": [1.0, 3.0],
        }
    )
    metrics = weighted_validation_metrics(
        frame,
        reference="reference",
        estimate="estimate",
    )
    assert np.isclose(metrics["bias"], 0.0)
    assert np.isclose(metrics["mae"], 0.0)
    assert np.isclose(metrics["rmse"], 0.0)
    assert np.isclose(metrics["pearson_r"], 1.0)
    assert np.isclose(metrics["lin_ccc"], 1.0)


def test_lidar_voxelization_preserves_vertical_optical_depth():
    grid = {
        "terrain": np.zeros((2, 2), dtype=np.float32),
        "building_height": np.zeros((2, 2), dtype=np.float32),
        "vegetation_height": np.array(
            [[10.0, 0.0], [0.0, 0.0]],
            dtype=np.float32,
        ),
        "lidar_lai_local": np.array(
            [[4.0, 0.0], [0.0, 0.0]],
            dtype=np.float32,
        ),
        "grid_resolution_m": 2.0,
    }
    voxel = voxelize_lidar_reference(
        grid,
        vertical_resolution_m=2.0,
    )
    optical_depth = float(voxel.vegetation_tau[0, 0].sum())
    assert np.isclose(optical_depth, 0.5 * 0.9 * 4.0)
    assert not voxel.vegetation_tau[0, 1].any()


def test_lidar_voxelization_uses_rooftop_as_receiver():
    grid = {
        "terrain": np.zeros((1, 1), dtype=np.float32),
        "building_height": np.array([[8.0]], dtype=np.float32),
        "vegetation_height": np.zeros((1, 1), dtype=np.float32),
        "lidar_lai_local": np.zeros((1, 1), dtype=np.float32),
        "grid_resolution_m": 2.0,
    }
    voxel = voxelize_lidar_reference(
        grid,
        vertical_resolution_m=2.0,
    )
    assert voxel.receiver_top_index[0, 0] == 4
    assert voxel.building[0, 0, :4].all()
