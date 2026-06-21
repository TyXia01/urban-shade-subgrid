from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CONDA_PREFIX", str(Path(sys.prefix)))

from urban_shade.config import load_config  # noqa: E402
from urban_shade.sensitivity import (  # noqa: E402
    run_total_dose_accuracy_benchmark,
)


def main() -> None:
    config = load_config(ROOT / "configs" / "bayer_sensitivity.yaml")
    result = run_total_dose_accuracy_benchmark(
        config,
        use_gpu=True,
        render_figure=False,
    )
    figure_python = Path(
        os.environ.get("URBAN_SHADE_FIGURE_PYTHON", sys.executable)
    )
    if not figure_python.exists():
        figure_python = Path(sys.executable)
    subprocess.run(
        [
            str(figure_python),
            str(ROOT / "scripts" / "render_nature_h1_figure.py"),
        ],
        cwd=ROOT,
        check=True,
    )
    print("\nAccuracy summary")
    print(result["accuracy"].to_string(index=False))
    print("\nPaired Bayer-versus-baseline comparisons")
    print(result["comparisons"].to_string(index=False))
    print("\nConfirmatory H1 intersection-union decision")
    print(result["h1_decision"].to_string(index=False))


if __name__ == "__main__":
    main()
