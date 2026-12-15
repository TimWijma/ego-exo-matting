import argparse
import json
from pathlib import Path

from .config import load_config
from .experiment import prepare, prepare_batch, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Interpolate sparse object masks using SAM 2.")
    parser.add_argument("--config", required=True, type=Path, help="Experiment JSON file.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the dataset/anchors without importing SAM 2.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the configured output directory and all its contents before running.",
    )
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    if arguments.dry_run:
        info = prepare_batch(config) if config.is_batch else prepare(config)[2]
        print(json.dumps(info, indent=2))
    else:
        output = run_experiment(config, overwrite=arguments.overwrite, resume=arguments.resume)
        print(f"Results written to {output}")


if __name__ == "__main__":
    main()
