from __future__ import annotations

import math

import numpy as np

from .aggregation import block_mean
from .attribution import decompose_blocking
from .occupancy import allocate_fraction, coarse_fraction_from_subgrid
from .raytrace import trace_one_direction
from .types import GridSpec, VoxelScene
from .verification import run_analytical_verification


def _empty_scene(nx: int = 14, ny: int = 3, nz: int = 12) -> VoxelScene:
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
        name="notebook_check",
    )


def run_notebook_checks() -> dict[str, bool]:
    """Run dependency-free checks suitable for any Jupyter Python kernel."""
    checks: dict[str, bool] = {}

    verification = run_analytical_verification()
    checks["analytical_physics"] = bool(verification["passed"])

    fractions = np.array(
        [[0.03, 0.25], [0.51, 0.78]], dtype=np.float32
    )
    size = 20
    occupancy = allocate_fraction(fractions, size, method="bayer")
    reconstructed = coarse_fraction_from_subgrid(occupancy, size)
    checks["bayer_fraction_bound"] = bool(
        np.max(np.abs(reconstructed - fractions))
        <= 0.5 / (size * size) + 1e-7
    )

    repeated = allocate_fraction(
        fractions, size, method="bayer", phase=(0, 0)
    )
    shifted = allocate_fraction(
        fractions, size, method="bayer", phase=(1, 2)
    )
    checks["bayer_repeatable"] = bool(np.array_equal(occupancy, repeated))
    checks["bayer_phase_changes_pattern"] = bool(
        not np.array_equal(occupancy, shifted)
        and np.allclose(
            coarse_fraction_from_subgrid(occupancy, size),
            coarse_fraction_from_subgrid(shifted, size),
        )
    )

    joint_scene = _empty_scene()
    joint_scene.building[1, 7, :8] = True
    joint_scene.receiver_top_index[1, 7] = 8
    joint_scene.vegetation_tau[1, 9, :8] = 0.4
    joint_result = trace_one_direction(joint_scene, 90.0, 15.0)
    attribution = decompose_blocking(joint_result)
    checks["vegetation_after_building_hit"] = bool(
        joint_result.building_transmittance[1, 3] == 0.0
        and joint_result.vegetation_transmittance[1, 3] < 1.0
        and attribution.building_vegetation_joint[1, 3] > 0.0
    )
    checks["attribution_closure"] = bool(
        np.max(np.abs(attribution.closure_error)) < 1e-6
    )

    terrain_scene = _empty_scene(nx=12)
    terrain_scene.terrain[1, 8, :6] = True
    terrain_scene.ground_top_index[1, 8] = 6
    terrain_scene.receiver_top_index[1, 8] = 6
    terrain_result = trace_one_direction(terrain_scene, 90.0, 20.0)
    checks["terrain_building_separation"] = bool(
        terrain_result.terrain_transmittance[1, 5] == 0.0
        and terrain_result.building_transmittance[1, 5] == 1.0
    )

    values = np.arange(64, dtype=np.float64).reshape(8, 8)
    checks["aggregation_conservation"] = bool(
        math.isclose(
            float(values.mean()),
            float(block_mean(values, 4).mean()),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    )

    try:
        GridSpec(500.0, 30.0, 5.0, 100.0)
    except ValueError:
        checks["nondivisible_grid_rejected"] = True
    else:
        checks["nondivisible_grid_rejected"] = False

    checks["all_passed"] = all(checks.values())
    return checks

