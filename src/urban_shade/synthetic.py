from __future__ import annotations

import numpy as np

from .types import CoarseScene


def _add_rectangle(
    height: np.ndarray,
    y0: int,
    x0: int,
    h: int,
    w: int,
    value: float,
) -> None:
    ny, nx = height.shape
    y1 = min(ny, max(0, y0 + h))
    x1 = min(nx, max(0, x0 + w))
    y0 = min(ny, max(0, y0))
    x0 = min(nx, max(0, x0))
    if y1 > y0 and x1 > x0:
        height[y0:y1, x0:x1] = np.maximum(
            height[y0:y1, x0:x1], value
        )


def _add_crown(
    vegetation_height: np.ndarray,
    lai: np.ndarray,
    center_y: int,
    center_x: int,
    radius: int,
    height_m: float,
    local_lai: float,
) -> None:
    yy, xx = np.ogrid[: vegetation_height.shape[0], : vegetation_height.shape[1]]
    mask = (yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius**2
    vegetation_height[mask] = np.maximum(vegetation_height[mask], height_m)
    lai[mask] = np.maximum(lai[mask], local_lai)


def generate_fine_scene(
    morphology: str,
    *,
    domain_size_m: float,
    resolution_m: float,
    rng: np.random.Generator,
    allow_canopy_building_overlap: bool = False,
) -> CoarseScene:
    """Generate explicit fine-scale rectangles and canopy crowns."""
    n = int(round(domain_size_m / resolution_m))
    if not np.isclose(n * resolution_m, domain_size_m):
        raise ValueError("domain_size_m must be divisible by resolution_m.")
    building_height = np.zeros((n, n), dtype=np.float32)
    vegetation_height = np.zeros((n, n), dtype=np.float32)
    local_lai = np.zeros((n, n), dtype=np.float32)
    terrain = np.zeros((n, n), dtype=np.float32)

    normalized = morphology.lower()
    if normalized == "highrise":
        building_count = max(14, n // 4)
        width_range = (2, max(3, n // 16))
        height_range = (45.0, 140.0)
        tree_count = max(8, n // 8)
    elif normalized == "compact":
        building_count = max(24, n // 2)
        width_range = (3, max(5, n // 12))
        height_range = (12.0, 45.0)
        tree_count = max(10, n // 6)
    elif normalized == "green":
        building_count = max(12, n // 5)
        width_range = (2, max(4, n // 15))
        height_range = (8.0, 30.0)
        tree_count = max(45, n)
    elif normalized == "arid":
        building_count = max(18, n // 3)
        width_range = (2, max(4, n // 14))
        height_range = (6.0, 24.0)
        tree_count = max(4, n // 20)
    else:
        raise ValueError(f"Unknown morphology: {morphology!r}.")

    for _ in range(building_count):
        h = int(rng.integers(width_range[0], width_range[1] + 1))
        w = int(rng.integers(width_range[0], width_range[1] + 1))
        y0 = int(rng.integers(0, max(1, n - h)))
        x0 = int(rng.integers(0, max(1, n - w)))
        height_m = float(rng.uniform(*height_range))
        _add_rectangle(building_height, y0, x0, h, w, height_m)

    radius_high = max(1, n // 35)
    for _ in range(tree_count):
        center_y = int(rng.integers(0, n))
        center_x = int(rng.integers(0, n))
        radius = int(rng.integers(1, radius_high + 1))
        height_m = float(rng.uniform(6.0, 24.0))
        lai_value = float(rng.uniform(1.5, 5.0))
        _add_crown(
            vegetation_height,
            local_lai,
            center_y,
            center_x,
            radius,
            height_m,
            lai_value,
        )

    # A gentle slope exercises terrain handling without dominating the scene.
    if normalized in {"green", "highrise"}:
        terrain += np.linspace(0.0, 10.0, n, dtype=np.float32)[:, None]

    built = (building_height > 0.0).astype(np.float32)
    canopy = (vegetation_height > 0.0).astype(np.float32)
    if not allow_canopy_building_overlap:
        canopy[built > 0.0] = 0.0
        vegetation_height[built > 0.0] = 0.0
        local_lai[built > 0.0] = 0.0
    return CoarseScene(
        built_fraction=built,
        building_height_m=building_height,
        canopy_fraction=canopy,
        vegetation_height_m=vegetation_height,
        lai=local_lai,
        terrain_height_m=terrain,
        name=normalized,
    )


def _conditional_mean(values: np.ndarray, mask: np.ndarray, factor: int) -> np.ndarray:
    ny = values.shape[0] // factor
    nx = values.shape[1] // factor
    values_blocks = values.reshape(ny, factor, nx, factor)
    mask_blocks = mask.reshape(ny, factor, nx, factor)
    numerator = (values_blocks * mask_blocks).sum(axis=(1, 3))
    denominator = mask_blocks.sum(axis=(1, 3))
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float32),
        where=denominator > 0,
    ).astype(np.float32)


def coarsen_fine_scene(
    fine: CoarseScene,
    *,
    fine_resolution_m: float,
    coarse_resolution_m: float,
) -> CoarseScene:
    factor_float = coarse_resolution_m / fine_resolution_m
    factor = int(round(factor_float))
    if not np.isclose(factor_float, factor):
        raise ValueError("coarse_resolution_m/fine_resolution_m must be integer.")
    if fine.shape[0] % factor or fine.shape[1] % factor:
        raise ValueError("Fine scene shape is not divisible by the coarsening factor.")
    ny = fine.shape[0] // factor
    nx = fine.shape[1] // factor

    def mean(values: np.ndarray) -> np.ndarray:
        return values.reshape(ny, factor, nx, factor).mean(axis=(1, 3))

    built_mask = (fine.built_fraction > 0.5).astype(np.float32)
    canopy_mask = (fine.canopy_fraction > 0.5).astype(np.float32)
    return CoarseScene(
        built_fraction=mean(built_mask).astype(np.float32),
        building_height_m=_conditional_mean(
            fine.building_height_m, built_mask, factor
        ),
        canopy_fraction=mean(canopy_mask).astype(np.float32),
        vegetation_height_m=_conditional_mean(
            fine.vegetation_height_m, canopy_mask, factor
        ),
        # Fine-scene LAI is canopy-local. Coarse LAI is area-mean by design.
        lai=mean(fine.lai).astype(np.float32),
        terrain_height_m=mean(fine.terrain_height_m).astype(np.float32),
        name=f"{fine.name}_coarse",
    )
