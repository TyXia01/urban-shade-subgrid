from __future__ import annotations

import os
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

from urban_shade.config import load_config  # noqa: E402
from urban_shade.sensitivity import (  # noqa: E402
    run_bayer_multiscale_comparison,
    run_bayer_settings_sensitivity,
    run_total_dose_accuracy_benchmark,
)


def main() -> None:
    config = load_config(ROOT / "configs" / "bayer_sensitivity.yaml")
    summary, ranges = run_bayer_settings_sensitivity(config, use_gpu=True)
    print(ranges.to_string(index=False))
    print(f"Settings evaluated: {len(summary)}")
    _, multiscale = run_bayer_multiscale_comparison(
        config,
        use_gpu=True,
    )
    print("\nBayer multi-scale comparison:")
    print(multiscale.to_string(index=False))
    total_dose = run_total_dose_accuracy_benchmark(
        config,
        use_gpu=True,
    )
    print("\nConfirmatory 5/25/50/100 m total-dose accuracy:")
    print(total_dose["accuracy"].to_string(index=False))
    print("\nBayer equivalence tests:")
    print(
        total_dose["equivalence"].query(
            "method == 'bayer'"
        ).to_string(index=False)
    )
    print("\nIntersection-union H1 decision:")
    print(total_dose["h1_decision"].to_string(index=False))


if __name__ == "__main__":
    main()
