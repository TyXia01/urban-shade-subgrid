from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _as_float2d(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array


@dataclass(frozen=True)
class GridSpec:
    coarse_resolution_m: float = 500.0
    subcell_resolution_m: float = 25.0
    vertical_resolution_m: float = 5.0
    evaluation_resolution_m: float = 100.0

    def __post_init__(self) -> None:
        values = (
            self.coarse_resolution_m,
            self.subcell_resolution_m,
            self.vertical_resolution_m,
            self.evaluation_resolution_m,
        )
        if any(value <= 0.0 for value in values):
            raise ValueError("Grid resolutions must be positive.")
        self._integer_ratio(
            self.coarse_resolution_m,
            self.subcell_resolution_m,
            "coarse_resolution_m/subcell_resolution_m",
        )
        self._integer_ratio(
            self.evaluation_resolution_m,
            self.subcell_resolution_m,
            "evaluation_resolution_m/subcell_resolution_m",
        )

    @staticmethod
    def _integer_ratio(numerator: float, denominator: float, label: str) -> int:
        ratio = numerator / denominator
        rounded = int(round(ratio))
        if not np.isclose(ratio, rounded, rtol=0.0, atol=1e-9):
            raise ValueError(f"{label} must be an integer; got {ratio:.6f}.")
        return rounded

    @property
    def subcells_per_coarse(self) -> int:
        return self._integer_ratio(
            self.coarse_resolution_m,
            self.subcell_resolution_m,
            "coarse/subcell",
        )

    @property
    def subcells_per_evaluation(self) -> int:
        return self._integer_ratio(
            self.evaluation_resolution_m,
            self.subcell_resolution_m,
            "evaluation/subcell",
        )


@dataclass(frozen=True)
class OpticalParameters:
    extinction_coefficient: float = 0.5
    clumping_index: float = 0.9
    crown_fraction: float = 0.7
    min_vegetation_height_m: float = 1.0
    min_lai: float = 0.1
    lai_is_area_mean: bool = True

    def __post_init__(self) -> None:
        if self.extinction_coefficient <= 0.0:
            raise ValueError("extinction_coefficient must be positive.")
        if not 0.0 < self.clumping_index <= 1.0:
            raise ValueError("clumping_index must be in (0, 1].")
        if not 0.0 < self.crown_fraction <= 1.0:
            raise ValueError("crown_fraction must be in (0, 1].")


@dataclass(frozen=True)
class CoarseScene:
    built_fraction: np.ndarray
    building_height_m: np.ndarray
    canopy_fraction: np.ndarray
    vegetation_height_m: np.ndarray
    lai: np.ndarray
    terrain_height_m: np.ndarray
    name: str = "scene"

    def __post_init__(self) -> None:
        fields = {
            "built_fraction": self.built_fraction,
            "building_height_m": self.building_height_m,
            "canopy_fraction": self.canopy_fraction,
            "vegetation_height_m": self.vegetation_height_m,
            "lai": self.lai,
            "terrain_height_m": self.terrain_height_m,
        }
        converted = {name: _as_float2d(name, value) for name, value in fields.items()}
        shapes = {array.shape for array in converted.values()}
        if len(shapes) != 1:
            raise ValueError(f"All scene arrays must share one shape; got {shapes}.")
        for name, array in converted.items():
            object.__setattr__(self, name, array)
        if np.any((self.built_fraction < 0.0) | (self.built_fraction > 1.0)):
            raise ValueError("built_fraction must be in [0, 1].")
        if np.any((self.canopy_fraction < 0.0) | (self.canopy_fraction > 1.0)):
            raise ValueError("canopy_fraction must be in [0, 1].")
        for name in ("building_height_m", "vegetation_height_m", "lai"):
            if np.any(getattr(self, name) < 0.0):
                raise ValueError(f"{name} must be non-negative.")

    @property
    def shape(self) -> tuple[int, int]:
        return self.built_fraction.shape


@dataclass(frozen=True)
class VoxelScene:
    terrain: np.ndarray
    building: np.ndarray
    vegetation_tau: np.ndarray
    dx_m: float
    dy_m: float
    dz_m: float
    ground_top_index: np.ndarray
    receiver_top_index: np.ndarray
    name: str = "voxel_scene"

    def __post_init__(self) -> None:
        shape = self.terrain.shape
        if len(shape) != 3:
            raise ValueError("Voxel arrays must be three-dimensional.")
        if self.building.shape != shape or self.vegetation_tau.shape != shape:
            raise ValueError("All voxel arrays must have identical shapes.")
        if self.ground_top_index.shape != shape[:2]:
            raise ValueError("ground_top_index shape does not match voxel plan.")
        if self.receiver_top_index.shape != shape[:2]:
            raise ValueError("receiver_top_index shape does not match voxel plan.")

    @property
    def ny(self) -> int:
        return self.terrain.shape[0]

    @property
    def nx(self) -> int:
        return self.terrain.shape[1]

    @property
    def nz(self) -> int:
        return self.terrain.shape[2]


@dataclass(frozen=True)
class RayResult:
    building_transmittance: np.ndarray
    vegetation_transmittance: np.ndarray
    terrain_transmittance: np.ndarray
    combined_transmittance: np.ndarray
    azimuth_deg: float
    elevation_deg: float

    @property
    def combined_blocked(self) -> np.ndarray:
        return 1.0 - self.combined_transmittance

