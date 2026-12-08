"""Run independent, reusable stages of the paired matting experiment."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .evaluation import evaluate
from .experiment import predict, preflight, prepare, propagate, resolve_run_directory
from .video import export_experiment_videos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--stage",
        choices=("all", "prepare", "propagate", "predict", "evaluate", "videos"),
        default="all",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate data without inference/writes."
    )
    args = parser.parse_args()
    config = resolve_run_directory(load_config(args.config))
    if args.dry_run:
        print(json.dumps(preflight(config), indent=2))
        return
    print(f"Run directory: {config.output_dir}", flush=True)
    if args.stage == "prepare" or (args.stage == "all" and not config.output_dir.exists()):
        prepare(config)
    if args.stage in {"all", "propagate"}:
        propagate(config)
    if args.stage in {"all", "predict"}:
        predict(config)
    if args.stage in {"all", "evaluate"}:
        report = evaluate(config)
        print("\nAll metrics: lower is better. Units/scales are recorded in the report.")
        for model, result in report["aggregates"].items():
            print(f"\n{model} (equal sequence weights):")
            for arm, scores in result["sequence_mean"].items():
                print(
                    f"  {arm:20s} "
                    + "  ".join(f"{key}={value:.6g}" for key, value in scores.items())
                )
    if args.stage == "videos" or (args.stage == "all" and config.video.enabled):
        export_experiment_videos(config)
    print(f"Results: {config.output_dir}")


if __name__ == "__main__":
    main()
