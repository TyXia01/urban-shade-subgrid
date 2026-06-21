from __future__ import annotations

from functools import lru_cache

import numpy as np


_BAYER_8 = np.array(
    [
        [0, 32, 8, 40, 2, 34, 10, 42],
        [48, 16, 56, 24, 50, 18, 58, 26],
        [12, 44, 4, 36, 14, 46, 6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22],
        [3, 35, 11, 43, 1, 33, 9, 41],
        [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47, 7, 39, 13, 45, 5, 37],
        [63, 31, 55, 23, 61, 29, 53, 21],
    ],
    dtype=np.float64,
)


def bayer_thresholds(
    ny: int,
    nx: int,
    phase: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Return centered 8x8 Bayer thresholds tiled over an array."""
    phase_y, phase_x = int(phase[0]), int(phase[1])
    rows = (np.arange(ny) + phase_y) % 8
    cols = (np.arange(nx) + phase_x) % 8
    return (_BAYER_8[np.ix_(rows, cols)] + 0.5) / 64.0


def _balanced_bayer_block(
    fraction: float,
    size: int,
    phase: tuple[int, int],
) -> np.ndarray:
    """Allocate round(f*N) occupied cells using deterministic Bayer rank."""
    fraction = float(np.clip(fraction, 0.0, 1.0))
    count = int(np.rint(fraction * size * size))
    if count == 0:
        return np.zeros((size, size), dtype=np.float32)
    if count == size * size:
        return np.ones((size, size), dtype=np.float32)

    thresholds = bayer_thresholds(size, size, phase)
    # A tiny row-major term resolves repeated Bayer ranks when blocks exceed 8x8.
    tie_breaker = np.arange(size * size, dtype=np.float64).reshape(size, size)
    scores = thresholds + tie_breaker * np.finfo(np.float64).eps
    selected = np.argpartition(scores.ravel(), count - 1)[:count]
    block = np.zeros(size * size, dtype=np.float32)
    block[selected] = 1.0
    return block.reshape(size, size)


@lru_cache(maxsize=128)
def _blue_noise_order(
    size: int,
    phase_y: int = 0,
    phase_x: int = 0,
) -> tuple[int, ...]:
    """Return a deterministic toroidal farthest-point blue-noise ordering."""
    if size <= 0:
        raise ValueError("size must be positive.")
    yy, xx = np.indices((size, size))
    coordinates = np.column_stack([yy.ravel(), xx.ravel()])
    first = (phase_y % size) * size + (phase_x % size)
    selected = np.zeros(size * size, dtype=bool)
    selected[first] = True
    order = [first]
    dy = np.abs(coordinates[:, 0] - coordinates[first, 0])
    dx = np.abs(coordinates[:, 1] - coordinates[first, 1])
    dy = np.minimum(dy, size - dy)
    dx = np.minimum(dx, size - dx)
    minimum_distance_squared = dy * dy + dx * dx
    minimum_distance_squared[first] = -1

    for _ in range(1, size * size):
        maximum = minimum_distance_squared.max()
        candidates = np.flatnonzero(
            (~selected)
            & np.isclose(minimum_distance_squared, maximum)
        )
        next_index = int(candidates[0])
        order.append(next_index)
        selected[next_index] = True
        dy = np.abs(coordinates[:, 0] - coordinates[next_index, 0])
        dx = np.abs(coordinates[:, 1] - coordinates[next_index, 1])
        dy = np.minimum(dy, size - dy)
        dx = np.minimum(dx, size - dx)
        distance_squared = dy * dy + dx * dx
        minimum_distance_squared = np.minimum(
            minimum_distance_squared,
            distance_squared,
        )
        minimum_distance_squared[selected] = -1
    return tuple(order)


def _balanced_blue_noise_block(
    fraction: float,
    size: int,
    phase: tuple[int, int],
) -> np.ndarray:
    """Allocate an exact-count, non-periodic dispersed occupancy pattern."""
    fraction = float(np.clip(fraction, 0.0, 1.0))
    count = int(np.rint(fraction * size * size))
    block = np.zeros(size * size, dtype=np.float32)
    if count:
        order = _blue_noise_order(size, int(phase[0]), int(phase[1]))
        block[np.asarray(order[:count], dtype=int)] = 1.0
    return block.reshape(size, size)


def allocate_fraction(
    fractions: np.ndarray,
    subcells_per_coarse: int,
    *,
    method: str = "bayer",
    phase: tuple[int, int] = (0, 0),
    rng: np.random.Generator | None = None,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Convert coarse fractions to a subgrid occupancy or fractional field.

    Methods
    -------
    bayer
        Balanced ordered allocation. Each coarse cell contains round(f*N)
        occupied subcells, giving a maximum area error of 0.5/N.
    bayer_threshold
        Classical threshold comparison f > Bayer threshold.
    blue_noise
        Exact-count deterministic toroidal farthest-point ordering. Prefixes
        are spatially dispersed without the fixed 8x8 Bayer periodicity.
    threshold
        Every subcell is occupied when f >= threshold.
    bernoulli
        Independent Bernoulli draws with probability f.
    continuous
        Every subcell retains the parent-cell fraction.
    """
    values = np.asarray(fractions, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("fractions must be two-dimensional.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("fractions must be in [0, 1].")
    size = int(subcells_per_coarse)
    if size <= 0:
        raise ValueError("subcells_per_coarse must be positive.")

    ny, nx = values.shape
    out = np.empty((ny * size, nx * size), dtype=np.float32)
    normalized_method = method.lower().replace("-", "_")

    if normalized_method == "continuous":
        return np.repeat(np.repeat(values, size, axis=0), size, axis=1)

    if normalized_method == "bernoulli" and rng is None:
        rng = np.random.default_rng()

    for row in range(ny):
        y_slice = slice(row * size, (row + 1) * size)
        for col in range(nx):
            x_slice = slice(col * size, (col + 1) * size)
            fraction = float(values[row, col])
            if normalized_method == "bayer":
                block = _balanced_bayer_block(fraction, size, phase)
            elif normalized_method in {"blue_noise", "void_and_cluster"}:
                local_phase = (
                    int(phase[0]) + 3 * row + 5 * col,
                    int(phase[1]) + 7 * row + 11 * col,
                )
                block = _balanced_blue_noise_block(
                    fraction,
                    size,
                    local_phase,
                )
            elif normalized_method == "bayer_threshold":
                block = (
                    fraction > bayer_thresholds(size, size, phase)
                ).astype(np.float32)
            elif normalized_method == "threshold":
                block = np.full(
                    (size, size),
                    1.0 if fraction >= threshold else 0.0,
                    dtype=np.float32,
                )
            elif normalized_method == "bernoulli":
                assert rng is not None
                block = (rng.random((size, size)) < fraction).astype(np.float32)
            else:
                raise ValueError(f"Unknown occupancy method: {method!r}.")
            out[y_slice, x_slice] = block
    return out


def allocate_fraction_avoiding(
    fractions: np.ndarray,
    subcells_per_coarse: int,
    forbidden: np.ndarray,
    *,
    method: str = "bayer",
    phase: tuple[int, int] = (0, 0),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Allocate a total-area fraction only among cells not marked forbidden.

    The requested fraction is defined relative to the entire coarse cell. If
    insufficient free area exists, occupancy is capped at the available area.
    """
    values = np.asarray(fractions, dtype=np.float32)
    size = int(subcells_per_coarse)
    blocked = np.asarray(forbidden, dtype=bool)
    expected_shape = (values.shape[0] * size, values.shape[1] * size)
    if blocked.shape != expected_shape:
        raise ValueError(
            f"forbidden has shape {blocked.shape}; expected {expected_shape}."
        )
    if rng is None:
        rng = np.random.default_rng()
    out = np.zeros(expected_shape, dtype=np.float32)
    normalized_method = method.lower().replace("-", "_")

    for row in range(values.shape[0]):
        y_slice = slice(row * size, (row + 1) * size)
        for col in range(values.shape[1]):
            x_slice = slice(col * size, (col + 1) * size)
            available = ~blocked[y_slice, x_slice]
            available_count = int(available.sum())
            target_count = min(
                int(np.rint(float(values[row, col]) * size * size)),
                available_count,
            )
            if target_count <= 0:
                continue

            if normalized_method in {"bayer", "bayer_threshold"}:
                scores = bayer_thresholds(size, size, phase)
                tie_breaker = np.arange(
                    size * size, dtype=np.float64
                ).reshape(size, size)
                scores = scores + tie_breaker * np.finfo(np.float64).eps
                scores = np.where(available, scores, np.inf)
                selected = np.argpartition(
                    scores.ravel(), target_count - 1
                )[:target_count]
                block = np.zeros(size * size, dtype=np.float32)
                block[selected] = 1.0
                out[y_slice, x_slice] = block.reshape(size, size)
            elif normalized_method in {
                "blue_noise",
                "void_and_cluster",
            }:
                local_phase = (
                    int(phase[0]) + 3 * row + 5 * col,
                    int(phase[1]) + 7 * row + 11 * col,
                )
                order = _blue_noise_order(
                    size,
                    local_phase[0],
                    local_phase[1],
                )
                available_flat = available.ravel()
                selected = [
                    index
                    for index in order
                    if available_flat[index]
                ][:target_count]
                block = np.zeros(size * size, dtype=np.float32)
                block[np.asarray(selected, dtype=int)] = 1.0
                out[y_slice, x_slice] = block.reshape(size, size)
            elif normalized_method == "bernoulli":
                probability = min(1.0, target_count / max(available_count, 1))
                out[y_slice, x_slice] = (
                    (rng.random((size, size)) < probability) & available
                ).astype(np.float32)
            elif normalized_method == "threshold":
                if float(values[row, col]) >= 0.5:
                    out[y_slice, x_slice] = available.astype(np.float32)
            elif normalized_method == "continuous":
                free_fraction = available_count / (size * size)
                local_value = min(
                    1.0, float(values[row, col]) / max(free_fraction, 1e-12)
                )
                out[y_slice, x_slice] = available.astype(np.float32) * local_value
            else:
                raise ValueError(f"Unknown occupancy method: {method!r}.")
    return out


def coarse_fraction_from_subgrid(
    occupancy: np.ndarray,
    subcells_per_coarse: int,
) -> np.ndarray:
    values = np.asarray(occupancy, dtype=np.float64)
    size = int(subcells_per_coarse)
    if values.ndim != 2:
        raise ValueError("occupancy must be two-dimensional.")
    if values.shape[0] % size or values.shape[1] % size:
        raise ValueError("Subgrid shape is not divisible by subcells_per_coarse.")
    ny = values.shape[0] // size
    nx = values.shape[1] // size
    return values.reshape(ny, size, nx, size).mean(axis=(1, 3))
