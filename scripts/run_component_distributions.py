from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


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

from urban_shade.component_distributions import (  # noqa: E402
    run_component_distribution_analysis,
)
from urban_shade.location import load_location_config  # noqa: E402


def main() -> None:
    cities = [
        load_location_config(ROOT / "configs" / name)
        for name in (
            "phoenix.yaml",
            "paris.yaml",
            "new_delhi.yaml",
            "madrid.yaml",
        )
    ]
    result = run_component_distribution_analysis(
        cities,
        output_directory=(
            ROOT
            / "results"
            / "main_four_cities"
            / "component_distributions"
        ),
    )
    figure_python = Path(
        os.environ.get("URBAN_SHADE_FIGURE_PYTHON", sys.executable)
    )
    if not figure_python.exists():
        figure_python = Path(sys.executable)
    subprocess.run(
        [
            str(figure_python),
            str(ROOT / "scripts" / "render_nature_component_figures.py"),
        ],
        cwd=ROOT,
        check=True,
    )
    print(result["cities"].to_string(index=False))
    print(result["distributions"].to_string(index=False))


if __name__ == "__main__":
    main()
