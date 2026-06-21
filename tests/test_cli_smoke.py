from pathlib import Path

import yaml

from urban_shade.cli import main


def test_verify_command():
    assert main(["verify"]) == 0


def test_synthetic_benchmark_smoke(tmp_path: Path):
    config = {
        "project": {"name": "smoke", "random_seed": 7},
        "grid": {
            "coarse_resolution_m": 100.0,
            "subcell_resolution_m": 20.0,
            "vertical_resolution_m": 5.0,
            "evaluation_resolution_m": 100.0,
        },
        "physics": {
            "extinction_coefficient": 0.5,
            "clumping_index": 0.9,
            "crown_fraction": 0.7,
            "lai_is_area_mean": True,
        },
        "occupancy": {
            "building_method": "bayer",
            "vegetation_method": "bayer",
        },
        "solar": {
            "directions": [
                {"azimuth_deg": 90.0, "elevation_deg": 30.0},
            ]
        },
        "synthetic": {
            "domain_size_m": 200.0,
            "reference_resolution_m": 10.0,
            "reference_vertical_resolution_m": 5.0,
            "morphologies": ["compact"],
            "bernoulli_repeats": 2,
        },
        "output": {"directory": str(tmp_path), "save_maps": False},
    }
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["synthetic", "--config", str(config_path)]) == 0
    assert (tmp_path / "summary_metrics.csv").exists()
    assert (tmp_path / "direction_metrics.csv").exists()

