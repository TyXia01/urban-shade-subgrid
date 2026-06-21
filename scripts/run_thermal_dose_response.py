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

from urban_shade.thermal_response import (  # noqa: E402
    audit_thermal_sources,
    load_thermal_config,
    prepare_thermal_inputs,
    run_thermal_dose_response,
)


def main() -> None:
    config = load_thermal_config(
        ROOT / "configs" / "thermal_dose_response.yaml"
    )
    if "--extract-only" in sys.argv:
        audit = audit_thermal_sources(config)
        support, paths = prepare_thermal_inputs(config)
        print(audit.to_string(index=False))
        print(support.to_string(index=False))
        print(f"Saved LST city arrays: {len(paths)}")
        return
    analysis_python = config.analysis_python.resolve()
    current_python = Path(sys.executable).resolve()
    if (
        current_python != analysis_python
        and os.environ.get("URBAN_SHADE_ANALYSIS_CHILD") != "1"
    ):
        environment = os.environ.copy()
        environment["URBAN_SHADE_ANALYSIS_CHILD"] = "1"
        completed = subprocess.run(
            [str(analysis_python), str(Path(__file__).resolve())],
            cwd=ROOT,
            env=environment,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "The dedicated analysis Python process failed with "
                f"exit code {completed.returncode}."
            )
        return
    results = run_thermal_dose_response(config, extract=False)
    print(results["audit"].to_string(index=False))
    print(results["weather_audit"].to_string(index=False))
    print(results["support"].to_string(index=False))
    print(
        results["contrasts"]
        .query(
            "period == 'annual' and model == 'spatial_adjusted' "
            "and metric == 'LST'"
        )
        .to_string(index=False)
    )
    print(results["bayer_tests"].to_string(index=False))
    print(results["temperature_tests"].to_string(index=False))
    print(results["effects"].to_string(index=False))
    print(
        results["weather_effects"]
        .query(
            "metric == 'LST' and spatial_model == 'spatial_adjusted' "
            "and adjustment == 'weather_adjusted'"
        )
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
