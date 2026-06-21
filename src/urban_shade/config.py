from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .types import GridSpec, OpticalParameters


@dataclass(frozen=True)
class SolarDirection:
    azimuth_deg: float
    elevation_deg: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.azimuth_deg < 360.0:
            raise ValueError("azimuth_deg must be in [0, 360).")
        if not 0.0 < self.elevation_deg <= 90.0:
            raise ValueError("elevation_deg must be in (0, 90].")


@dataclass(frozen=True)
class OccupancyConfig:
    building_method: str = "bayer"
    building_phase: tuple[int, int] = (0, 0)
    vegetation_method: str = "bayer"
    vegetation_phase: tuple[int, int] = (3, 5)


@dataclass(frozen=True)
class StudyConfig:
    name: str
    random_seed: int
    grid: GridSpec
    physics: OpticalParameters
    occupancy: OccupancyConfig
    solar_directions: tuple[SolarDirection, ...]
    raw: dict[str, Any]
    source_path: Path

    @property
    def output_directory(self) -> Path:
        value = self.raw.get("output", {}).get("directory", "results")
        path = Path(value)
        if path.is_absolute():
            return path
        return self.source_path.parent.parent / path


def _tuple2(value: Any, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("Bayer phase must contain two integers.")
    return int(value[0]), int(value[1])


def load_config(path: str | Path) -> StudyConfig:
    source = Path(path).resolve()
    with source.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}

    project = raw.get("project", {})
    grid_cfg = raw.get("grid", {})
    physics_cfg = raw.get("physics", {})
    occupancy_cfg = raw.get("occupancy", {})

    grid = GridSpec(
        coarse_resolution_m=float(grid_cfg.get("coarse_resolution_m", 500.0)),
        subcell_resolution_m=float(grid_cfg.get("subcell_resolution_m", 25.0)),
        vertical_resolution_m=float(grid_cfg.get("vertical_resolution_m", 5.0)),
        evaluation_resolution_m=float(
            grid_cfg.get("evaluation_resolution_m", 100.0)
        ),
    )
    physics = OpticalParameters(
        extinction_coefficient=float(
            physics_cfg.get("extinction_coefficient", 0.5)
        ),
        clumping_index=float(physics_cfg.get("clumping_index", 0.9)),
        crown_fraction=float(physics_cfg.get("crown_fraction", 0.7)),
        min_vegetation_height_m=float(
            physics_cfg.get("min_vegetation_height_m", 1.0)
        ),
        min_lai=float(physics_cfg.get("min_lai", 0.1)),
        lai_is_area_mean=bool(physics_cfg.get("lai_is_area_mean", True)),
    )
    occupancy = OccupancyConfig(
        building_method=str(occupancy_cfg.get("building_method", "bayer")),
        building_phase=_tuple2(
            occupancy_cfg.get("building_phase"), (0, 0)
        ),
        vegetation_method=str(occupancy_cfg.get("vegetation_method", "bayer")),
        vegetation_phase=_tuple2(
            occupancy_cfg.get("vegetation_phase"), (3, 5)
        ),
    )

    directions = tuple(
        SolarDirection(
            azimuth_deg=float(item["azimuth_deg"]),
            elevation_deg=float(item["elevation_deg"]),
        )
        for item in raw.get("solar", {}).get("directions", [])
    )
    if not directions:
        raise ValueError("At least one solar direction is required.")

    return StudyConfig(
        name=str(project.get("name", source.stem)),
        random_seed=int(project.get("random_seed", 20260607)),
        grid=grid,
        physics=physics,
        occupancy=occupancy,
        solar_directions=directions,
        raw=raw,
        source_path=source,
    )

