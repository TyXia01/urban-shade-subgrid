from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import RayResult


@dataclass(frozen=True)
class BlockingAttribution:
    building: np.ndarray
    vegetation: np.ndarray
    terrain: np.ndarray
    building_vegetation_joint: np.ndarray
    building_terrain_joint: np.ndarray
    vegetation_terrain_joint: np.ndarray
    triple_joint: np.ndarray
    combined: np.ndarray
    closure_error: np.ndarray


def decompose_blocking(result: RayResult) -> BlockingAttribution:
    """
    Exact inclusion-exclusion decomposition of three attenuation components.

    Single terms are inclusive marginal blocking fractions. Pair and triple
    terms are intersections required to close the union exactly.
    """
    building = 1.0 - result.building_transmittance
    vegetation = 1.0 - result.vegetation_transmittance
    terrain = 1.0 - result.terrain_transmittance
    building_vegetation = building * vegetation
    building_terrain = building * terrain
    vegetation_terrain = vegetation * terrain
    triple = building * vegetation * terrain
    reconstructed = (
        building
        + vegetation
        + terrain
        - building_vegetation
        - building_terrain
        - vegetation_terrain
        + triple
    )
    combined = 1.0 - result.combined_transmittance
    return BlockingAttribution(
        building=building,
        vegetation=vegetation,
        terrain=terrain,
        building_vegetation_joint=building_vegetation,
        building_terrain_joint=building_terrain,
        vegetation_terrain_joint=vegetation_terrain,
        triple_joint=triple,
        combined=combined,
        closure_error=reconstructed - combined,
    )


def shapley_blocking_contributions(
    result: RayResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate combined blocking uniquely among building, vegetation, terrain."""
    building = 1.0 - result.building_transmittance
    vegetation = 1.0 - result.vegetation_transmittance
    terrain = 1.0 - result.terrain_transmittance
    building_vegetation = building * vegetation
    building_terrain = building * terrain
    vegetation_terrain = vegetation * terrain
    triple = building * vegetation * terrain
    building_share = (
        building
        - 0.5 * building_vegetation
        - 0.5 * building_terrain
        + triple / 3.0
    )
    vegetation_share = (
        vegetation
        - 0.5 * building_vegetation
        - 0.5 * vegetation_terrain
        + triple / 3.0
    )
    terrain_share = (
        terrain
        - 0.5 * building_terrain
        - 0.5 * vegetation_terrain
        + triple / 3.0
    )
    return building_share, vegetation_share, terrain_share
