from pathlib import Path

import numpy as np

from urban_shade.location import (
    SceneBundle,
    load_location_config,
    select_location_tile,
)
from urban_shade.types import CoarseScene


def test_amsterdam_config_identifies_requested_city():
    config_path = (
        Path(__file__).resolve().parents[1] / "configs" / "amsterdam.yaml"
    )
    config = load_location_config(config_path)
    assert config.name == "Amsterdam"
    assert config.city_id_field == "CityID3280"
    assert config.city_id == 1869
    assert config.projected_crs == "EPSG:28992"


def test_representative_city_configs_have_expected_ids_and_crs():
    root = Path(__file__).resolve().parents[1] / "configs"
    expected = {
        "amsterdam.yaml": (1869, "EPSG:28992"),
        "phoenix.yaml": (2557, "EPSG:32612"),
        "paris.yaml": (1276, "EPSG:32631"),
        "new_delhi.yaml": (1445, "EPSG:32643"),
        "madrid.yaml": (2233, "EPSG:32630"),
        "tokyo.yaml": (1724, "EPSG:32654"),
        "rio_de_janeiro.yaml": (981, "EPSG:32723"),
    }
    for filename, identity in expected.items():
        config = load_location_config(root / filename)
        assert (config.city_id, config.projected_crs) == identity


def test_tile_selection_preserves_requested_size_and_metadata():
    shape = (6, 6)
    zeros = np.zeros(shape, dtype=np.float32)
    built = zeros.copy()
    height = zeros.copy()
    built[2:4, 3:5] = 0.8
    height[2:4, 3:5] = 20.0
    scene = CoarseScene(
        built_fraction=built,
        building_height_m=height,
        canopy_fraction=zeros,
        vegetation_height_m=zeros,
        lai=zeros,
        terrain_height_m=zeros,
        name="synthetic_city",
    )
    bundle = SceneBundle(
        scene=scene,
        valid_mask=np.ones(shape, dtype=bool),
        transform=None,
        crs="EPSG:28992",
        bounds_projected=(100000.0, 480000.0, 103000.0, 483000.0),
        bounds_lonlat=(4.0, 52.0, 5.0, 53.0),
        city_id=1869,
        city_name="Amsterdam",
        metadata={},
    )
    tile = select_location_tile(
        bundle,
        tile_size_m=1000.0,
        resolution_m=500.0,
        strategy="dense",
    )
    assert tile.scene.shape == (2, 2)
    assert tile.metadata["tile_size_m"] == 1000.0
    assert tile.metadata["tile_strategy"] == "dense"
    left, bottom, right, top = tile.bounds_projected
    assert right - left == 1000.0
    assert top - bottom == 1000.0
