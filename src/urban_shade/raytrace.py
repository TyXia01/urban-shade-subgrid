from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from .config import SolarDirection
from .types import RayResult, VoxelScene


def trace_one_direction(
    scene: VoxelScene,
    azimuth_deg: float,
    elevation_deg: float,
    *,
    max_steps: int | None = None,
) -> RayResult:
    """
    Trace one ray from each receiving surface toward the sun.

    Terrain hits, building hits, and vegetation optical depth are accumulated
    independently. Tracing continues after an opaque hit so component overlap
    remains observable.
    """
    if not 0.0 <= azimuth_deg < 360.0:
        raise ValueError("azimuth_deg must be in [0, 360).")
    if not 0.0 < elevation_deg <= 90.0:
        raise ValueError("elevation_deg must be in (0, 90].")

    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    sin_el = math.sin(elevation)
    cos_el = math.cos(elevation)
    direction_x = cos_el * math.sin(azimuth)
    direction_y = cos_el * math.cos(azimuth)
    direction_z = sin_el

    step_x = 1 if direction_x >= 0.0 else -1
    step_y = 1 if direction_y >= 0.0 else -1
    inv_x = 1.0 / direction_x if abs(direction_x) > 1e-12 else math.inf
    inv_y = 1.0 / direction_y if abs(direction_y) > 1e-12 else math.inf
    inv_z = 1.0 / direction_z
    delta_x = abs(scene.dx_m * inv_x)
    delta_y = abs(scene.dy_m * inv_y)
    delta_z = abs(scene.dz_m * inv_z)
    if max_steps is None:
        max_steps = 2 * (scene.nx + scene.ny + scene.nz) + 16

    building_t = np.ones((scene.ny, scene.nx), dtype=np.float32)
    terrain_t = np.ones((scene.ny, scene.nx), dtype=np.float32)
    vegetation_t = np.ones((scene.ny, scene.nx), dtype=np.float32)

    for y0_index in range(scene.ny):
        for x0_index in range(scene.nx):
            z_index = int(scene.receiver_top_index[y0_index, x0_index])
            if z_index >= scene.nz:
                continue

            x_index = x0_index
            y_index = y0_index
            x0 = (x0_index + 0.5) * scene.dx_m
            y0 = (y0_index + 0.5) * scene.dy_m
            z0 = z_index * scene.dz_m

            if step_x > 0:
                max_x = ((x_index + 1) * scene.dx_m - x0) * inv_x
            else:
                max_x = (x_index * scene.dx_m - x0) * inv_x
            if step_y > 0:
                max_y = ((y_index + 1) * scene.dy_m - y0) * inv_y
            else:
                max_y = (y_index * scene.dy_m - y0) * inv_y
            max_z = ((z_index + 1) * scene.dz_m - z0) * inv_z

            previous_t = 0.0
            building_hit = False
            terrain_hit = False
            vegetation_optical_depth = 0.0

            for _ in range(max_steps):
                if max_x <= max_y and max_x <= max_z:
                    next_t = max_x
                    axis = 0
                elif max_y <= max_z:
                    next_t = max_y
                    axis = 1
                else:
                    next_t = max_z
                    axis = 2

                segment_length = max(0.0, next_t - previous_t)
                if (
                    0 <= x_index < scene.nx
                    and 0 <= y_index < scene.ny
                    and 0 <= z_index < scene.nz
                ):
                    building_hit |= bool(
                        scene.building[y_index, x_index, z_index]
                    )
                    terrain_hit |= bool(scene.terrain[y_index, x_index, z_index])
                    tau = float(
                        scene.vegetation_tau[y_index, x_index, z_index]
                    )
                    if tau > 0.0:
                        vegetation_optical_depth += (
                            tau * segment_length / scene.dz_m
                        )

                previous_t = next_t
                if axis == 0:
                    x_index += step_x
                    max_x += delta_x
                elif axis == 1:
                    y_index += step_y
                    max_y += delta_y
                else:
                    z_index += 1
                    max_z += delta_z

                if (
                    z_index >= scene.nz
                    or x_index < 0
                    or x_index >= scene.nx
                    or y_index < 0
                    or y_index >= scene.ny
                ):
                    break

            building_t[y0_index, x0_index] = 0.0 if building_hit else 1.0
            terrain_t[y0_index, x0_index] = 0.0 if terrain_hit else 1.0
            vegetation_t[y0_index, x0_index] = np.float32(
                math.exp(-vegetation_optical_depth)
            )

    combined = building_t * terrain_t * vegetation_t
    return RayResult(
        building_transmittance=building_t,
        vegetation_transmittance=vegetation_t,
        terrain_transmittance=terrain_t,
        combined_transmittance=combined,
        azimuth_deg=float(azimuth_deg),
        elevation_deg=float(elevation_deg),
    )


def trace_directions(
    scene: VoxelScene,
    directions: Iterable[SolarDirection],
) -> list[RayResult]:
    return [
        trace_one_direction(
            scene,
            azimuth_deg=direction.azimuth_deg,
            elevation_deg=direction.elevation_deg,
        )
        for direction in directions
    ]

