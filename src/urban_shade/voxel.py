from __future__ import annotations

import numpy as np

from .occupancy import allocate_fraction, allocate_fraction_avoiding
from .types import CoarseScene, GridSpec, OpticalParameters, VoxelScene


def _expand(values: np.ndarray, factor: int) -> np.ndarray:
    return np.repeat(np.repeat(values, factor, axis=0), factor, axis=1)


def voxelize_scene(
    scene: CoarseScene,
    grid: GridSpec,
    physics: OpticalParameters,
    *,
    building_method: str = "bayer",
    vegetation_method: str = "bayer",
    building_phase: tuple[int, int] = (0, 0),
    vegetation_phase: tuple[int, int] = (3, 5),
    canopy_avoid_buildings: bool = True,
    canopy_building_overlap_fraction: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> VoxelScene:
    """Build separate terrain, opaque-building, and vegetation optical fields."""
    size = grid.subcells_per_coarse
    if rng is None:
        rng = np.random.default_rng(0)

    building_plan = allocate_fraction(
        scene.built_fraction,
        size,
        method=building_method,
        phase=building_phase,
        rng=rng,
    )
    if canopy_building_overlap_fraction is not None:
        overlap_fraction = np.asarray(
            canopy_building_overlap_fraction,
            dtype=np.float32,
        )
        if overlap_fraction.shape != scene.canopy_fraction.shape:
            raise ValueError(
                "canopy_building_overlap_fraction must match the coarse "
                "scene shape."
            )
        maximum_overlap = np.minimum(
            scene.built_fraction,
            scene.canopy_fraction,
        )
        if np.any(overlap_fraction < 0.0) or np.any(
            overlap_fraction > maximum_overlap + 1e-6
        ):
            raise ValueError(
                "Canopy-building overlap must lie between zero and the "
                "smaller of built and canopy fraction."
            )
        overlap_plan = allocate_fraction_avoiding(
            overlap_fraction,
            size,
            ~(building_plan > 0.5),
            method=vegetation_method,
            phase=building_phase,
            rng=rng,
        )
        outside_plan = allocate_fraction_avoiding(
            np.maximum(
                scene.canopy_fraction - overlap_fraction,
                0.0,
            ),
            size,
            building_plan > 0.5,
            method=vegetation_method,
            phase=vegetation_phase,
            rng=rng,
        )
        canopy_plan = np.maximum(overlap_plan, outside_plan)
    elif canopy_avoid_buildings:
        canopy_plan = allocate_fraction_avoiding(
            scene.canopy_fraction,
            size,
            building_plan > 0.5,
            method=vegetation_method,
            phase=vegetation_phase,
            rng=rng,
        )
    else:
        canopy_plan = allocate_fraction(
            scene.canopy_fraction,
            size,
            method=vegetation_method,
            phase=vegetation_phase,
            rng=rng,
        )

    if building_method.lower().replace("-", "_") == "continuous":
        raise ValueError(
            "Continuous building opacity is an analytical baseline and cannot "
            "be voxelized as an opaque receiver surface."
        )

    building_height = _expand(scene.building_height_m, size)
    vegetation_height = _expand(scene.vegetation_height_m, size)
    lai = _expand(scene.lai, size)
    canopy_fraction = _expand(scene.canopy_fraction, size)
    terrain_height = _expand(scene.terrain_height_m, size)
    terrain_height = terrain_height - float(np.min(terrain_height))
    if physics.lai_is_area_mean:
        canopy_local_lai = np.divide(
            lai,
            canopy_fraction,
            out=np.zeros_like(lai, dtype=np.float32),
            where=canopy_fraction > 0.0,
        )
    else:
        canopy_local_lai = lai

    dz = grid.vertical_resolution_m
    ground_top = np.rint(terrain_height / dz).astype(np.int32)
    building_levels = np.where(
        building_plan > 0.5,
        np.ceil(building_height / dz).astype(np.int32),
        0,
    )
    vegetation_levels = np.where(
        (canopy_plan > 0.5)
        & (vegetation_height >= physics.min_vegetation_height_m)
        & (canopy_local_lai >= physics.min_lai),
        np.ceil(vegetation_height / dz).astype(np.int32),
        0,
    )

    receiver_top = ground_top + building_levels
    vegetation_top = ground_top + vegetation_levels
    nz = int(max(receiver_top.max(initial=0), vegetation_top.max(initial=0)) + 2)
    ny, nx = building_plan.shape

    terrain = np.zeros((ny, nx, nz), dtype=bool)
    building = np.zeros((ny, nx, nz), dtype=bool)
    vegetation_tau = np.zeros((ny, nx, nz), dtype=np.float32)

    for y in range(ny):
        for x in range(nx):
            ground = int(ground_top[y, x])
            if ground > 0:
                terrain[y, x, :ground] = True

            levels = int(building_levels[y, x])
            if levels > 0:
                building[y, x, ground : ground + levels] = True

            veg_levels = int(vegetation_levels[y, x])
            if veg_levels <= 0:
                continue
            crown_levels = max(
                1, int(np.ceil(veg_levels * physics.crown_fraction))
            )
            crown_top = ground + veg_levels
            crown_bottom = max(ground, crown_top - crown_levels)
            local_lai = float(canopy_local_lai[y, x])
            crown_depth_m = max((crown_top - crown_bottom) * dz, dz)
            lad = local_lai / crown_depth_m
            tau = (
                physics.extinction_coefficient
                * physics.clumping_index
                * lad
                * dz
            )
            vegetation_tau[y, x, crown_bottom:crown_top] = np.float32(tau)

    # Opaque construction and terrain displace foliage in the same volume.
    vegetation_tau[terrain | building] = 0.0

    return VoxelScene(
        terrain=terrain,
        building=building,
        vegetation_tau=vegetation_tau,
        dx_m=grid.subcell_resolution_m,
        dy_m=grid.subcell_resolution_m,
        dz_m=grid.vertical_resolution_m,
        ground_top_index=ground_top,
        receiver_top_index=receiver_top,
        name=scene.name,
    )
