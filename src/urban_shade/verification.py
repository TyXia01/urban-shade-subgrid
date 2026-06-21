from __future__ import annotations

import math

import numpy as np

from .attribution import decompose_blocking
from .raytrace import trace_one_direction
from .types import VoxelScene


def _empty_scene(nx: int = 12, ny: int = 8, nz: int = 12) -> VoxelScene:
    shape = (ny, nx, nz)
    zeros = np.zeros(shape, dtype=bool)
    return VoxelScene(
        terrain=zeros.copy(),
        building=zeros.copy(),
        vegetation_tau=np.zeros(shape, dtype=np.float32),
        dx_m=10.0,
        dy_m=10.0,
        dz_m=5.0,
        ground_top_index=np.zeros((ny, nx), dtype=np.int32),
        receiver_top_index=np.zeros((ny, nx), dtype=np.int32),
        name="verification",
    )


def run_analytical_verification() -> dict[str, float | bool]:
    empty = _empty_scene()
    empty_result = trace_one_direction(empty, 90.0, 30.0)
    empty_error = float(np.max(np.abs(empty_result.combined_transmittance - 1.0)))

    vegetation = _empty_scene(nx=5, ny=5, nz=10)
    vegetation.vegetation_tau[:, :, 0:4] = 0.25
    vegetation_result = trace_one_direction(vegetation, 0.0, 90.0)
    measured_vegetation = float(
        vegetation_result.vegetation_transmittance[2, 2]
    )
    expected_vegetation = math.exp(-1.0)
    vegetation_error = abs(measured_vegetation - expected_vegetation)

    joint = _empty_scene(nx=8, ny=3, nz=10)
    joint.building[1, 5, 0:5] = True
    joint.vegetation_tau[1, 4, 0:5] = 0.2
    joint_result = trace_one_direction(joint, 90.0, 20.0)
    attribution = decompose_blocking(joint_result)
    closure_error = float(np.max(np.abs(attribution.closure_error)))
    joint_detected = bool(
        np.max(attribution.building_vegetation_joint) > 0.0
    )

    return {
        "empty_scene_max_error": empty_error,
        "vegetation_absolute_error": vegetation_error,
        "attribution_closure_max_error": closure_error,
        "building_vegetation_joint_detected": joint_detected,
        "passed": bool(
            empty_error < 1e-7
            and vegetation_error < 1e-6
            and closure_error < 1e-6
            and joint_detected
        ),
    }

