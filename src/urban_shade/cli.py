from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .ablations import run_bayer_phase_ablation, run_component_ablation
from .experiment import run_npz_validation, run_synthetic_benchmark
from .verification import run_analytical_verification


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="urban-shade",
        description="Urban shading subgrid parameterization experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser(
        "verify", help="Run fast analytical verification scenes."
    )
    verify.add_argument(
        "--json",
        type=Path,
        help="Optional path for a machine-readable verification report.",
    )

    synthetic = subparsers.add_parser(
        "synthetic", help="Run the controlled-degradation synthetic benchmark."
    )
    synthetic.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML experiment configuration.",
    )
    components = subparsers.add_parser(
        "components",
        help="Run vegetation and joint-attenuation ablations.",
    )
    components.add_argument("--config", type=Path, required=True)

    phases = subparsers.add_parser(
        "phases", help="Run Bayer matrix translation sensitivity."
    )
    phases.add_argument("--config", type=Path, required=True)
    phases.add_argument(
        "--max-phases",
        type=int,
        default=64,
        help="Number of the 64 Bayer translations to run.",
    )

    validate_npz = subparsers.add_parser(
        "validate-npz", help="Validate coarse products against a fine NPZ scene."
    )
    validate_npz.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "verify":
        report = run_analytical_verification()
        print(json.dumps(report, indent=2))
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
        return 0 if report["passed"] else 1

    if args.command == "synthetic":
        config = load_config(args.config)
        summary = run_synthetic_benchmark(config)
        print(summary.to_string(index=False))
        print(f"\nResults: {config.output_directory}")
        return 0

    if args.command == "components":
        config = load_config(args.config)
        summary = run_component_ablation(config)
        print(summary.to_string(index=False))
        print(f"\nResults: {config.output_directory / 'component_ablation'}")
        return 0

    if args.command == "phases":
        config = load_config(args.config)
        summary = run_bayer_phase_ablation(
            config, max_phases=args.max_phases
        )
        print(summary.to_string(index=False))
        print(
            f"\nResults: "
            f"{config.output_directory / 'bayer_phase_ablation'}"
        )
        return 0

    if args.command == "validate-npz":
        config = load_config(args.config)
        summary = run_npz_validation(config)
        print(summary.to_string(index=False))
        print(f"\nResults: {config.output_directory}")
        return 0

    raise RuntimeError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
