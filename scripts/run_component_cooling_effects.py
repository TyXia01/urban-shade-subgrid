from __future__ import annotations

import os
import sys
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
prefix = Path(sys.prefix)
os.environ.setdefault("CONDA_PREFIX", str(prefix))
for key, relative in {
    "GDAL_DATA": ("Library", "share", "gdal"),
    "PROJ_LIB": ("Library", "share", "proj"),
}.items():
    candidate = prefix.joinpath(*relative)
    if candidate.exists():
        os.environ[key] = str(candidate)

from urban_shade.component_cooling import (  # noqa: E402
    run_component_cooling_analysis,
)
from urban_shade.thermal_response import load_thermal_config  # noqa: E402


def _export_tif_counterparts(output_directory: Path) -> list[Path]:
    paths = []
    for png in sorted(output_directory.glob("*.png")):
        tif = png.with_suffix(".tif")
        with Image.open(png) as image:
            image.save(tif, dpi=(600, 600))
        paths.append(tif)
    return paths


def main() -> None:
    config = load_thermal_config(
        ROOT / "configs" / "thermal_dose_response.yaml"
    )
    results = run_component_cooling_analysis(config)
    tif_paths = _export_tif_counterparts(results["output_directory"])
    print("Component cooling output:", results["output_directory"])
    print("\nAnnual morphology-adjusted effects:")
    print(
        results["annual_effects"]
        .query(
            "metric == 'LST' and period == 'annual' "
            "and model == 'morphology_adjusted'"
        )
        [
            [
                "scope",
                "city",
                "component",
                "effect_c_per_0_1_component_shade",
                "ci_low_c",
                "ci_high_c",
                "p_negative",
                "supports_cooling",
            ]
        ]
        .to_string(index=False)
    )
    print("\nDaily weather-adjusted effects:")
    print(
        results["daily_effects"]
        .query(
            "metric == 'LST' and adjustment == 'weather_adjusted' "
            "and model == 'morphology_adjusted'"
        )
        [
            [
                "scope",
                "city",
                "component",
                "effect_c_per_0_1_component_shade",
                "ci_low_c",
                "ci_high_c",
                "p_negative",
                "supports_cooling",
            ]
        ]
        .to_string(index=False)
    )
    print("\nFigures:")
    for path in [*results["figures"], *tif_paths]:
        print(path)


if __name__ == "__main__":
    main()
