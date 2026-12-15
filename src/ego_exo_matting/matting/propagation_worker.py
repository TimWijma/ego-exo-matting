"""Run one prepared propagation request in a process isolated from matting."""

import argparse
from pathlib import Path

from ..config import load_config
from ..experiment import run_experiment

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_experiment(load_config(args.request), resume=args.resume)
