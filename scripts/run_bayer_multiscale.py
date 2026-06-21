from __future__ import annotations

import argparse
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
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the controlled Bayer comparison at the configured "
            "1, 5, 10 and 30 m nominal scales."
        )
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    config = load_config(ROOT / "configs" / "bayer_sensitivity.yaml")
    _, summary = run_bayer_multiscale_comparison(
        config,
        use_gpu=not args.cpu,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
