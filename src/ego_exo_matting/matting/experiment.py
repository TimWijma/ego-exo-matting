"""Prepare sparse prompts, reuse propagation, and run interchangeable matte models."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from ..artifacts import load_saved_mask_frames, sha256, write_json
from .config import MattingExperimentConfig, load_propagation_settings
from .imperfections import variants
from .outputs import prediction_root


def sequence_plan(sequence, anchor_fps: float) -> dict:
    times = np.asarray([frame.timestamp for frame in sequence.video.frames])
    if len(times) < 3 or not np.allclose(np.diff(times), times[1] - times[0]):
        raise ValueError("This anchor scheduler requires at least three uniformly timed frames.")
    stride = 1 / (anchor_fps * (times[1] - times[0]))
    if not np.isclose(stride, round(stride)) or stride < 2:
        raise ValueError("Source FPS / anchor FPS must be an integer >= 2; no rounding/resampling.")
    anchors = list(range(0, len(times), round(stride)))
    if len(anchors) < 2:
        raise ValueError(f"Sequence {sequence.video.name} needs at least two scheduled anchors.")
    return {
        "name": sequence.video.name,
        "key": quote(sequence.video.name, safe="").replace(".", "%2E"),
        "shape": list(sequence.video.shape),
        "anchors": anchors,
        "covered_indices": list(range(anchors[0], anchors[-1] + 1)),
        "evaluation_indices": [i for i in range(anchors[0], anchors[-1] + 1) if i not in anchors],
        "uncovered_indices": list(range(anchors[-1] + 1, len(times))),
    }


def preflight(config: MattingExperimentConfig) -> list[dict]:
    """Validate all selected data without creating artifacts or importing models."""
    plans = []
    for name in config.sequences:
        sequence = config.dataset.load_sequence(name)
        plan = sequence_plan(sequence, config.anchor_fps)
        for index, frame in enumerate(sequence.video.frames):
            sequence.load_alpha(index)
            with Image.open(frame.image_path) as image:
                if (image.height, image.width) != sequence.video.shape:
                    raise ValueError(f"RGB resolution changed: {frame.image_path}")
        plans.append(plan)
    return plans


def prepare(config: MattingExperimentConfig, *, managed=False) -> Path:
    plans = preflight(config)
    root = config.output_dir
    root.mkdir(parents=True, exist_ok=managed)
    manifest = {
        "status": "preparing",
        "config": config.raw,
        "config_path": str(config.source),
        "effective_output_dir": str(root),
        "metrics": asdict(config.metrics),
        "sequences": [],
        "protocol": config.raw["protocol"],
        "propagation_settings": load_propagation_settings(config.propagation_config),
    }
    write_json(root / "experiment.json", manifest)
    try:
        base = load_propagation_settings(config.propagation_config)
        for plan in plans:
            sequence = config.dataset.load_sequence(plan["name"])
            directory = root / "sequences" / plan["key"]
            mask_dir = directory / "dense_binary"
            mask_dir.mkdir(parents=True, exist_ok=managed)
            if config.mask_study:
                for arm in config.mask_study.arms:
                    (directory / "variants" / arm).mkdir(parents=True, exist_ok=managed)
            frames, sparse_frames = [], []
            for index, frame in enumerate(sequence.video.frames):
                mask_path = mask_dir / f"{index:06d}.png"
                binary = sequence.load_alpha(index) > config.binary_threshold
                Image.fromarray(binary.astype(np.uint8) * 255).save(mask_path)
                item = {
                    "id": frame.id,
                    "image": str(frame.image_path.resolve()),
                    "timestamp": frame.timestamp,
                }
                # The propagation manifest contains anchors ONLY. Intermediate
                # alpha references and dense binary masks never enter propagation.
                sparse_frames.append(
                    {**item, **({"annotation": str(mask_path)} if index in plan["anchors"] else {})}
                )
                frames.append(
                    {
                        **item,
                        "alpha": str(sequence.alpha_paths[index].resolve()),
                        "image_sha256": sha256(frame.image_path),
                        "alpha_sha256": sha256(sequence.alpha_paths[index]),
                        "binary_mask": str(mask_path),
                        "binary_mask_sha256": sha256(mask_path),
                    }
                )
                if config.mask_study and index in plan["covered_indices"]:
                    records = {}
                    try:
                        for arm, mask, params in variants(
                            binary, config.mask_study, config.seed, plan["name"], frame.id
                        ):
                            path = directory / "variants" / arm / mask_path.name
                            Image.fromarray(mask.astype(np.uint8) * 255).save(path)
                            records[arm] = {**params, "path": str(path), "sha256": sha256(path)}
                    except ValueError as exc:
                        raise ValueError(f"{plan['name']} frame {frame.id}: {exc}") from exc
                    frames[-1]["variants"] = records
            # Generic propagation expects integer object IDs; binary PNG foreground
            # is 255, used as the single object ID (not confused with DAVIS void).
            sparse_path = directory / "sparse_masks.json"
            write_json(sparse_path, {"sequences": {plan["name"]: {"frames": sparse_frames}}})
            propagation = {
                "dataset": {"type": "manifest", "path": str(sparse_path)},
                "sequence": plan["name"],
                "object_id": 255,
                "anchors": plan["anchors"],
                "model": base["model"],
                "interpolation": base["interpolation"],
                "evaluate": False,
                "artifacts": base["artifacts"],
                "seed": config.seed,
                "output_dir": str(directory / "propagation"),
            }
            write_json(directory / "propagation.json", propagation)
            manifest["sequences"].append(
                {
                    **plan,
                    "frames": frames,
                    "propagation_config": str(directory / "propagation.json"),
                    "propagation_sha256": sha256(directory / "propagation.json"),
                    "sparse_manifest_sha256": sha256(sparse_path),
                }
            )
        manifest["status"] = "prepared"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(root / "experiment.json", manifest)
    return root


def load_prepared(config: MattingExperimentConfig) -> dict:
    manifest = json.loads((config.output_dir / "experiment.json").read_text())
    # Models, reporting units and visualization may change without regenerating masks.
    # Sequence selection is compared by resolved names below, allowing a name,
    # a one-item array, and 'all' to address the same prepared selection.
    # Data selection, prompting, timing and RNG remain bound to the prepared run.
    prepared_inputs = {
        k: v
        for k, v in manifest["config"].items()
        if k not in {"models", "metrics", "video", "sequence"}
    }
    current_inputs = {
        k: v for k, v in config.raw.items() if k not in {"models", "metrics", "video", "sequence"}
    }
    if manifest["status"] != "prepared" or prepared_inputs != current_inputs:
        raise ValueError(
            "Prepared experiment failed or config changed; use a new output directory."
        )
    if [sequence["name"] for sequence in manifest["sequences"]] != list(config.sequences):
        raise ValueError("Dataset sequence selection changed since preparation.")
    current = json.loads(
        json.dumps(load_propagation_settings(config.propagation_config), default=str)
    )
    if manifest["propagation_settings"] != current:
        raise ValueError("Propagation template changed; use a new output directory.")
    # Protect resume/re-evaluation from silently changed RGB, reference or binary inputs.
    for sequence in manifest["sequences"]:
        path = Path(sequence["propagation_config"])
        if "propagation_sha256" in sequence and (
            sha256(path) != sequence["propagation_sha256"]
            or sha256(path.parent / "sparse_masks.json") != sequence["sparse_manifest_sha256"]
        ):
            raise ValueError(f"Propagation settings or sparse prompts changed: {path}")
        current_sequence = config.dataset.load_sequence(sequence["name"])
        identities = [
            (frame.id, str(frame.image_path.resolve()), frame.timestamp, str(alpha.resolve()))
            for frame, alpha in zip(current_sequence.video.frames, current_sequence.alpha_paths)
        ]
        expected = [(f["id"], f["image"], f["timestamp"], f["alpha"]) for f in sequence["frames"]]
        if identities != expected:
            raise ValueError(f"Source frame identities/timestamps changed: {sequence['name']}")
        for index, frame in enumerate(sequence["frames"]):
            if config.mask_study and index in sequence["covered_indices"]:
                if set(frame["variants"]) != set(config.mask_study.arms):
                    raise ValueError(f"Changed guidance arms: {sequence['name']} frame {index}")
                for variant in frame["variants"].values():
                    if sha256(Path(variant["path"])) != variant["sha256"]:
                        raise ValueError(f"Changed guidance mask: {variant['path']}")
            for field in ("image", "alpha", "binary_mask"):
                if sha256(Path(frame[field])) != frame[f"{field}_sha256"]:
                    raise ValueError(f"Source {field} changed: {frame[field]}")
    return manifest


def _subprocess(command: list[str], log: Path) -> None:
    # A separate SAM2 fork runs in each model process. Source-path injection also
    # permits a backend's independent Python environment without package installation.
    environment = dict(os.environ)
    source = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = source + os.pathsep + environment.get("PYTHONPATH", "")
    with log.open("a") as stream:
        completed = subprocess.run(
            command, env=environment, stdout=stream, stderr=subprocess.STDOUT
        )
    if completed.returncode:
        raise RuntimeError(f"Stage failed (exit {completed.returncode}); see {log}")


def propagate(config: MattingExperimentConfig, *, resume=False) -> None:
    manifest = load_prepared(config)
    for sequence in manifest["sequences"]:
        path = Path(sequence["propagation_config"])
        output = path.parent / "propagation"
        if output.exists() and not resume:
            saved = json.loads((output / "run.json").read_text())
            if saved["status"] != "completed" or saved["config"] != json.loads(path.read_text()):
                raise ValueError(f"Existing propagation incomplete or settings changed: {output}")
            print(f"Reusing propagation: {sequence['name']}", flush=True)
            continue
        print(f"Propagating masks: {sequence['name']}", flush=True)
        _subprocess(
            [
                sys.executable,
                "-m",
                "ego_exo_matting.matting.propagation_worker",
                *(["--resume"] if resume else []),
                str(path),
            ],
            path.parent / "propagation.log",
        )


def propagated_masks(root: Path, sequence: dict) -> dict[int, str]:
    run, frames = load_saved_mask_frames(root)
    if run["data"]["sequence"] != sequence["name"] or run["data"]["anchors"] != sequence["anchors"]:
        raise ValueError(f"Propagation sequence or anchors changed: {root}")
    masks = {}
    for frame in frames:
        index = frame["index"]
        source = sequence["frames"][index]
        if (source["id"], source["timestamp"]) != (frame["id"], frame["timestamp"]):
            raise ValueError(f"Propagation frame identity changed: {root}")
        masks[index] = str(frame["mask"])
    if list(masks) != sequence["covered_indices"]:
        raise ValueError(f"Propagation coverage changed: {root}")
    return masks


def predict(config: MattingExperimentConfig, *, resume=False) -> None:
    manifest = load_prepared(config)
    sequences = []
    for sequence in manifest["sequences"]:
        sequences.append(
            {
                "name": sequence["name"],
                "key": sequence["key"],
                "frames": [
                    {k: frame[k] for k in ("id", "image", "timestamp")}
                    for frame in sequence["frames"]
                ],
                "masks": {
                    "dense_gt": {
                        i: sequence["frames"][i]["binary_mask"] for i in sequence["covered_indices"]
                    },
                    "sparse_propagated": propagated_masks(
                        Path(sequence["propagation_config"]).parent / "propagation", sequence
                    ),
                    **{
                        arm: {
                            i: sequence["frames"][i]["variants"][arm]["path"]
                            for i in sequence["covered_indices"]
                        }
                        for arm in (config.mask_study.arms if config.mask_study else ())
                    },
                },
            }
        )
    predict_sequences(
        config.output_dir,
        config.models,
        config.seed,
        sequences,
        resume=resume,
        share_image_features=config.mask_study is not None,
    )


def predict_sequences(
    output, models, seed, sequences, *, resume, image_root=None, share_image_features=False
):
    """Keep transient RGB locations outside the request identity across Slurm attempts."""
    requests = output / "requests"
    requests.mkdir(parents=True, exist_ok=True)
    base = image_root or Path()
    arms = tuple(sequences[0]["masks"])
    manifest = {
        "sequences": [
            {"key": s["key"], "name": s["name"], "covered_indices": sorted(s["masks"][arms[0]])}
            for s in sequences
        ]
    }
    for model in models:
        target = output / "predictions" / model["id"]
        request = {
            "model": model,
            "seed": seed,
            "sequences": sequences,
            "output_dir": str(target),
            "model_assets_sha256": {
                name: sha256(Path(model["options"][name]))
                for name in ("checkpoint",)
                if name in model["options"]
            },
        }
        if share_image_features and model["backend"] == "sam2matting":
            request["share_image_features"] = True
        path = requests / f"{model['id']}.json"
        # Include prompt/RGB hashes so cached predictions cannot outlive changed inputs.
        request["input_sha256"] = {
            p: sha256(base / p)
            for item in sequences
            for p in [
                *(f["image"] for f in item["frames"]),
                *(p for masks in item["masks"].values() for p in masks.values()),
            ]
        }
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(request)):
            raise ValueError(
                f"Model request or inputs changed: {path}; use a new output directory."
            )
        write_json(path, request)
        if (target / "job.json").exists():
            job = json.loads((target / "job.json").read_text())
            if job["status"] == "completed":
                prediction_root(output, model, manifest, arms=arms, image_root=base)
                print(f"Reusing mattes: {model['id']}", flush=True)
                continue
            if not resume:
                raise ValueError(f"Incomplete model output: {target}")
        print(f"Predicting mattes: {model['id']}", flush=True)
        _subprocess(
            [
                model["python"],
                "-m",
                "ego_exo_matting.matting.worker",
                *(["--resume"] if resume else []),
                *(["--image-root", str(image_root)] if image_root else []),
                str(path),
            ],
            requests / f"{model['id']}.log",
        )
