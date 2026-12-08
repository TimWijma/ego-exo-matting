"""One independent model process; exchange RGB/masks and lossless float mattes only."""

import argparse
import importlib
import json
import random
import sys
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np

from ego_exo_matting.artifacts import sha256, write_json
from ego_exo_matting.datasets import Frame, Video

from .base import MattingModel, validate_alpha


def run_worker(request_path: Path, model: MattingModel | None = None) -> Path:
    request = json.loads(request_path.read_text())
    output = Path(request["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    record = {
        "status": "running",
        "request_sha256": sha256(request_path),
        "model": request["model"],
        "seed": request["seed"],
        "predictions": [],
    }
    write_json(output / "job.json", record)
    try:
        for path, digest in request.get("input_sha256", {}).items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Model input changed before inference: {path}")
        for name, digest in request.get("model_assets_sha256", {}).items():
            if sha256(Path(request["model"]["options"][name])) != digest:
                raise ValueError(f"Model asset changed before inference: {name}")
        random.seed(request["seed"])
        np.random.seed(request["seed"])
        if model is None:
            import torch

            torch.manual_seed(request["seed"])
            backend = request["model"]["backend"]
            entrypoint = (
                "ego_exo_matting.matting.sam2matting:create_model"
                if backend == "sam2matting"
                else backend
            )
            module, factory = entrypoint.split(":", 1)
            model = getattr(importlib.import_module(module), factory)(request["model"]["options"])
            record["packages"] = {
                d.metadata["Name"]: d.version
                for d in metadata.distributions()
                if d.metadata["Name"]
            }
            record["cuda_version"] = torch.version.cuda
            record["torch_backends"] = {
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            }
            options = request["model"]["options"]
            if "checkpoint" in options:
                record["checkpoint_sha256"] = sha256(Path(options["checkpoint"]))
        for item in request["sequences"]:
            video = Video(
                item["name"],
                tuple(
                    Frame(frame["id"], Path(frame["image"]), frame["timestamp"])
                    for frame in item["frames"]
                ),
            )
            for arm, paths in item["masks"].items():
                # Identical RNG starts for the two mask sources and every sequence.
                random.seed(request["seed"])
                np.random.seed(request["seed"])
                if "torch" in sys.modules:
                    import torch

                    torch.manual_seed(request["seed"])
                masks = {int(index): Path(path) for index, path in paths.items()}
                target = output / item["key"] / arm
                target.mkdir(parents=True)
                seen = set()
                for prediction in model.predict(video, masks):
                    index = prediction.frame_index
                    if type(index) is not int or index not in masks or index in seen:
                        raise ValueError(f"Unexpected/duplicate model frame: {index}")
                    alpha = validate_alpha(prediction.alpha, video.shape)
                    np.savez_compressed(target / f"{index:06d}.npz", alpha=alpha)
                    seen.add(index)
                if seen != set(masks):
                    raise ValueError(
                        f"Model did not return every requested frame: {set(masks) - seen}"
                    )
                record["predictions"].append(
                    {
                        "sequence": item["name"],
                        "key": item["key"],
                        "arm": arm,
                        "frame_indices": sorted(seen),
                    }
                )
                write_json(output / "job.json", record)
        record["status"] = "completed"
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["elapsed_seconds"] = perf_counter() - started
        record["source_sha256"] = {
            str(path.relative_to(Path(__file__).parent)): sha256(path)
            for path in sorted(Path(__file__).parent.rglob("*.py"))
        }
        write_json(output / "job.json", record)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    run_worker(parser.parse_args().request)


if __name__ == "__main__":
    main()
