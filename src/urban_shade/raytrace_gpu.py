from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .config import SolarDirection
from .types import RayResult, VoxelScene


_DDA_KERNEL = r"""
extern "C" __global__
void trace_components(
    const unsigned char* terrain,
    const unsigned char* building,
    const float* vegetation_tau,
    const int* receiver_top,
    float* building_t,
    float* vegetation_t,
    float* terrain_t,
    float* combined_t,
    float* building_share,
    float* vegetation_share,
    float* terrain_share,
    int ny,
    int nx,
    int nz,
    float dx,
    float dy,
    float dz,
    float azimuth,
    float elevation,
    int max_steps
) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    int total = ny * nx;
    if (index >= total) return;

    int y0 = index / nx;
    int x0 = index - y0 * nx;
    int z = receiver_top[index];
    if (z >= nz) {
        building_t[index] = 1.0f;
        vegetation_t[index] = 1.0f;
        terrain_t[index] = 1.0f;
        combined_t[index] = 1.0f;
        building_share[index] = 0.0f;
        vegetation_share[index] = 0.0f;
        terrain_share[index] = 0.0f;
        return;
    }

    float sin_el = sinf(elevation);
    float cos_el = cosf(elevation);
    float direction_x = cos_el * sinf(azimuth);
    float direction_y = cos_el * cosf(azimuth);
    float direction_z = sin_el;
    if (direction_z <= 1.0e-6f) {
        building_t[index] = 0.0f;
        vegetation_t[index] = 0.0f;
        terrain_t[index] = 0.0f;
        combined_t[index] = 0.0f;
        building_share[index] = 0.3333333333f;
        vegetation_share[index] = 0.3333333333f;
        terrain_share[index] = 0.3333333333f;
        return;
    }

    int step_x = direction_x >= 0.0f ? 1 : -1;
    int step_y = direction_y >= 0.0f ? 1 : -1;
    float inv_x = fabsf(direction_x) > 1.0e-12f
        ? 1.0f / direction_x : 1.0e30f;
    float inv_y = fabsf(direction_y) > 1.0e-12f
        ? 1.0f / direction_y : 1.0e30f;
    float inv_z = 1.0f / direction_z;
    float delta_x = fabsf(dx * inv_x);
    float delta_y = fabsf(dy * inv_y);
    float delta_z = fabsf(dz * inv_z);

    int x = x0;
    int y = y0;
    float origin_x = (x0 + 0.5f) * dx;
    float origin_y = (y0 + 0.5f) * dy;
    float origin_z = z * dz;
    float max_x = step_x > 0
        ? ((x + 1) * dx - origin_x) * inv_x
        : (x * dx - origin_x) * inv_x;
    float max_y = step_y > 0
        ? ((y + 1) * dy - origin_y) * inv_y
        : (y * dy - origin_y) * inv_y;
    float max_z = ((z + 1) * dz - origin_z) * inv_z;

    float previous_t = 0.0f;
    float optical_depth = 0.0f;
    bool building_hit = false;
    bool terrain_hit = false;

    for (int step = 0; step < max_steps; ++step) {
        float next_t;
        int axis;
        if (max_x <= max_y && max_x <= max_z) {
            next_t = max_x;
            axis = 0;
        } else if (max_y <= max_z) {
            next_t = max_y;
            axis = 1;
        } else {
            next_t = max_z;
            axis = 2;
        }

        float segment_length = fmaxf(0.0f, next_t - previous_t);
        if (x >= 0 && x < nx && y >= 0 && y < ny
                && z >= 0 && z < nz) {
            int voxel_index = (y * nx + x) * nz + z;
            building_hit = building_hit || building[voxel_index] != 0;
            terrain_hit = terrain_hit || terrain[voxel_index] != 0;
            float tau = vegetation_tau[voxel_index];
            if (tau > 0.0f) {
                optical_depth += tau * segment_length / dz;
            }
        }

        previous_t = next_t;
        if (axis == 0) {
            x += step_x;
            max_x += delta_x;
        } else if (axis == 1) {
            y += step_y;
            max_y += delta_y;
        } else {
            z += 1;
            max_z += delta_z;
        }
        if (z >= nz || x < 0 || x >= nx || y < 0 || y >= ny) break;
    }

    float bt = building_hit ? 0.0f : 1.0f;
    float tt = terrain_hit ? 0.0f : 1.0f;
    float vt = expf(-optical_depth);
    building_t[index] = bt;
    vegetation_t[index] = vt;
    terrain_t[index] = tt;
    combined_t[index] = bt * vt * tt;
    float b = 1.0f - bt;
    float v = 1.0f - vt;
    float r = 1.0f - tt;
    float bv = b * v;
    float br = b * r;
    float vr = v * r;
    float bvr = b * v * r;
    building_share[index] = b - 0.5f * bv - 0.5f * br + bvr / 3.0f;
    vegetation_share[index] = v - 0.5f * bv - 0.5f * vr + bvr / 3.0f;
    terrain_share[index] = r - 0.5f * br - 0.5f * vr + bvr / 3.0f;
}
"""


def _block_mean_gpu(values, factor: int, cp):
    ny, nx = values.shape
    if ny % factor or nx % factor:
        raise ValueError(
            f"Array shape {(ny, nx)} is not divisible by factor {factor}."
        )
    return values.reshape(
        ny // factor,
        factor,
        nx // factor,
        factor,
    ).mean(axis=(1, 3))


def trace_and_aggregate_directions_gpu(
    scene: VoxelScene,
    directions: Iterable[SolarDirection],
    *,
    aggregation_factor: int,
    max_steps: int | None = None,
    threads_per_block: int = 256,
    return_shapley: bool = False,
    return_interactions: bool = False,
):
    """
    Trace a full voxel scene on CUDA and return only aggregated CPU fields.

    Each solar direction is completed, aggregated, and copied to host before
    the next direction. This bounds memory for whole-city calculations.
    """
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "GPU ray tracing requires CuPy and a CUDA-capable GPU."
        ) from exc
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("No CUDA device is available.")
    if max_steps is None:
        max_steps = 2 * (scene.nx + scene.ny + scene.nz) + 16

    terrain = cp.asarray(scene.terrain, dtype=cp.uint8).ravel(order="C")
    building = cp.asarray(scene.building, dtype=cp.uint8).ravel(order="C")
    vegetation_tau = cp.asarray(
        scene.vegetation_tau,
        dtype=cp.float32,
    ).ravel(order="C")
    receiver_top = cp.asarray(
        scene.receiver_top_index,
        dtype=cp.int32,
    ).ravel(order="C")
    kernel = cp.RawKernel(_DDA_KERNEL, "trace_components")
    total = scene.ny * scene.nx
    blocks = (total + threads_per_block - 1) // threads_per_block
    results: list[RayResult] = []
    shapley_results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    interaction_results: list[dict[str, np.ndarray]] = []

    for direction in directions:
        outputs = [
            cp.empty((scene.ny, scene.nx), dtype=cp.float32)
            for _ in range(7)
        ]
        kernel(
            (blocks,),
            (threads_per_block,),
            (
                terrain,
                building,
                vegetation_tau,
                receiver_top,
                *outputs,
                np.int32(scene.ny),
                np.int32(scene.nx),
                np.int32(scene.nz),
                np.float32(scene.dx_m),
                np.float32(scene.dy_m),
                np.float32(scene.dz_m),
                np.float32(np.deg2rad(direction.azimuth_deg)),
                np.float32(np.deg2rad(direction.elevation_deg)),
                np.int32(max_steps),
            ),
        )
        cp.cuda.Stream.null.synchronize()
        if return_interactions:
            building_blocked = 1.0 - outputs[0]
            vegetation_blocked = 1.0 - outputs[1]
            building_vegetation_joint = cp.asnumpy(
                _block_mean_gpu(
                    building_blocked * vegetation_blocked,
                    aggregation_factor,
                    cp,
                )
            ).astype(np.float32, copy=False)
            interaction_results.append(
                {
                    "building_vegetation_joint": (
                        building_vegetation_joint
                    )
                }
            )
        aggregated = [
            cp.asnumpy(
                _block_mean_gpu(output, aggregation_factor, cp)
            ).astype(np.float32, copy=False)
            for output in outputs
        ]
        results.append(
            RayResult(
                building_transmittance=aggregated[0],
                vegetation_transmittance=aggregated[1],
                terrain_transmittance=aggregated[2],
                combined_transmittance=aggregated[3],
                azimuth_deg=direction.azimuth_deg,
                elevation_deg=direction.elevation_deg,
            )
        )
        shapley_results.append(
            (aggregated[4], aggregated[5], aggregated[6])
        )
        del outputs, aggregated

    del terrain, building, vegetation_tau, receiver_top
    cp.get_default_memory_pool().free_all_blocks()
    if return_shapley and return_interactions:
        return results, shapley_results, interaction_results
    if return_shapley:
        return results, shapley_results
    if return_interactions:
        return results, interaction_results
    return results
