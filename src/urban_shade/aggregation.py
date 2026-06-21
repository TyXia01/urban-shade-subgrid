from __future__ import annotations

import numpy as np

from .types import RayResult


def block_mean(values: np.ndarray, factor: int) -> np.ndarray:
    array = np.asarray(values)
    factor = int(factor)
    if array.ndim != 2:
        raise ValueError("block_mean expects a two-dimensional array.")
    if factor <= 0:
        raise ValueError("factor must be positive.")
    if array.shape[0] % factor or array.shape[1] % factor:
        raise ValueError(
            f"Array shape {array.shape} is not divisible by factor {factor}."
        )
    ny = array.shape[0] // factor
    nx = array.shape[1] // factor
    return array.reshape(ny, factor, nx, factor).mean(axis=(1, 3))


def aggregate_ray_result(result: RayResult, factor: int) -> RayResult:
    building = block_mean(result.building_transmittance, factor)
    vegetation = block_mean(result.vegetation_transmittance, factor)
    terrain = block_mean(result.terrain_transmittance, factor)
    # Aggregate the physical combined field directly; do not multiply means.
    combined = block_mean(result.combined_transmittance, factor)
    return RayResult(
        building_transmittance=building,
        vegetation_transmittance=vegetation,
        terrain_transmittance=terrain,
        combined_transmittance=combined,
        azimuth_deg=result.azimuth_deg,
        elevation_deg=result.elevation_deg,
    )


def _overlap_weights(
    source_count: int,
    source_resolution_m: float,
    target_resolution_m: float,
) -> np.ndarray:
    """Return one-dimensional source-to-target overlap lengths."""
    source_count = int(source_count)
    source_resolution_m = float(source_resolution_m)
    target_resolution_m = float(target_resolution_m)
    if source_count <= 0:
        raise ValueError("source_count must be positive.")
    if source_resolution_m <= 0.0 or target_resolution_m <= 0.0:
        raise ValueError("Grid resolutions must be positive.")
    extent_m = source_count * source_resolution_m
    target_count = int(round(extent_m / target_resolution_m))
    if not np.isclose(
        target_count * target_resolution_m,
        extent_m,
        rtol=0.0,
        atol=1e-7,
    ):
        raise ValueError(
            "The source extent must be divisible by target_resolution_m."
        )
    weights = np.zeros((target_count, source_count), dtype=np.float64)
    for target_index in range(target_count):
        target_start = target_index * target_resolution_m
        target_end = target_start + target_resolution_m
        first_source = max(
            0,
            int(np.floor(target_start / source_resolution_m)),
        )
        last_source = min(
            source_count - 1,
            int(np.ceil(target_end / source_resolution_m)) - 1,
        )
        for source_index in range(first_source, last_source + 1):
            source_start = source_index * source_resolution_m
            source_end = source_start + source_resolution_m
            weights[target_index, source_index] = max(
                0.0,
                min(target_end, source_end)
                - max(target_start, source_start),
            )
    if not np.allclose(
        weights.sum(axis=1),
        target_resolution_m,
        rtol=0.0,
        atol=1e-7,
    ):
        raise RuntimeError("Area-overlap weights do not close.")
    return weights


def area_weighted_resample(
    values: np.ndarray,
    *,
    source_resolution_m: float,
    target_resolution_m: float,
) -> np.ndarray:
    """Conservatively resample a regular square grid by overlap area."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("area_weighted_resample expects a 2D array.")
    y_weights = _overlap_weights(
        array.shape[0],
        source_resolution_m,
        target_resolution_m,
    )
    x_weights = _overlap_weights(
        array.shape[1],
        source_resolution_m,
        target_resolution_m,
    )
    resampled = (
        y_weights @ array @ x_weights.T
        / (target_resolution_m * target_resolution_m)
    )
    return resampled.astype(np.float32)


def resample_ray_result(
    result: RayResult,
    *,
    source_resolution_m: float,
    target_resolution_m: float,
) -> RayResult:
    """Area-weight all ray-tracing fields to a common target grid."""
    def resample(values: np.ndarray) -> np.ndarray:
        return area_weighted_resample(
            values,
            source_resolution_m=source_resolution_m,
            target_resolution_m=target_resolution_m,
        )

    return RayResult(
        building_transmittance=resample(result.building_transmittance),
        vegetation_transmittance=resample(result.vegetation_transmittance),
        terrain_transmittance=resample(result.terrain_transmittance),
        combined_transmittance=resample(result.combined_transmittance),
        azimuth_deg=result.azimuth_deg,
        elevation_deg=result.elevation_deg,
    )
