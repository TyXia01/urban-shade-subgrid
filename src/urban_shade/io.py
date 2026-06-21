from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import CoarseScene


SCENE_FIELDS = (
    "built_fraction",
    "building_height_m",
    "canopy_fraction",
    "vegetation_height_m",
    "lai",
    "terrain_height_m",
)


def load_scene_npz(path: str | Path, *, name: str | None = None) -> CoarseScene:
    source = Path(path)
    with np.load(source) as data:
        missing = [field for field in SCENE_FIELDS if field not in data]
        if missing:
            raise ValueError(f"{source} is missing fields: {missing}.")
        arrays = {field: data[field] for field in SCENE_FIELDS}
    return CoarseScene(**arrays, name=name or source.stem)


def save_scene_npz(scene: CoarseScene, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        **{field: getattr(scene, field) for field in SCENE_FIELDS},
    )
    return destination


def load_geotiff_scene(
    paths: dict[str, str | Path],
    *,
    name: str = "geotiff_scene",
) -> CoarseScene:
    """
    Load already co-registered single-band GeoTIFF layers.

    Raster alignment and reprojection must be completed upstream. Rasterio is
    optional so the core numerical project remains lightweight.
    """
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "GeoTIFF loading requires the optional 'geo' dependencies. "
            "Install with: pip install -e .[geo]"
        ) from exc

    arrays: dict[str, np.ndarray] = {}
    reference_profile = None
    for field in SCENE_FIELDS:
        if field not in paths:
            raise ValueError(f"Missing GeoTIFF path for {field}.")
        with rasterio.open(paths[field]) as dataset:
            array = dataset.read(1, masked=True).filled(0.0).astype(np.float32)
            signature = (
                dataset.width,
                dataset.height,
                dataset.crs,
                dataset.transform,
            )
            if reference_profile is None:
                reference_profile = signature
            elif signature != reference_profile:
                raise ValueError(
                    f"GeoTIFF layer {field} is not aligned with the first layer."
                )
            # Internal y increases northward; raster rows normally increase south.
            arrays[field] = np.flipud(array)
    return CoarseScene(**arrays, name=name)

