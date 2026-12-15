"""One propagation checkpoint is an entire independent anchor interval."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import directory_hashes, read_json, save_interval, sha256, write_json


def frame_manifest(sequence):
    return [
        {
            "index": i,
            "id": frame.id,
            "timestamp": frame.timestamp,
            "image_path": str(frame.image_path),
            "image_sha256": sha256(frame.image_path),
            "annotation": str(annotation)
            if (annotation := sequence.annotation_paths.get(i))
            else None,
            "annotation_sha256": sha256(annotation) if annotation else None,
        }
        for i, frame in enumerate(sequence.video.frames)
    ]


def _identity(run):
    # Ego-Exo4D frames are decoded into job-local scratch. Compare bytes and
    # source identities across invocations, never the temporary extraction path.
    return {
        "settings": run["effective_settings"],
        "checkpoint": run["checkpoint_sha256"],
        "data": run["data"],
        "void_label": run["void_label"],
        "frames": [
            {k: v for k, v in f.items() if k not in ("image_path", "annotation")}
            for f in run["frame_manifest"]
        ],
    }


def restore(root: Path, run: dict, environment: dict):
    previous = read_json(root / "run.json")
    if _identity(previous) != _identity(run):
        raise ValueError(f"Run settings, checkpoint or source frames changed: {root}")
    if (root / "environment.json").exists():
        old = read_json(root / "environment.json")
        # Node identity can change. Inference implementation and software must agree.
        for key in (
            "adapter",
            "source_sha256",
            "sam2_source",
            "packages",
            "torch_cuda_version",
            "cudnn_version",
            "deterministic_algorithms",
            "cudnn_benchmark",
            "cuda_matmul_allow_tf32",
            "cudnn_allow_tf32",
        ):
            if old.get(key) != environment.get(key):
                raise ValueError(f"Cannot resume with changed {key}: {root}")
    elif any(root.glob("interval_*")):
        raise ValueError(f"Missing environment metadata: {root}")
    restored = {}
    anchors = run["data"]["anchors"]
    for start, end in zip(anchors, anchors[1:]):
        directory = root / f"interval_{start:06d}_{end:06d}"
        if not directory.exists():
            if previous["status"] == "completed":
                raise ValueError(f"Missing completed interval: {directory}")
            continue
        checkpoint = read_json(directory / "checkpoint.json")
        if sha256(directory / "checkpoint.json") != (directory / "checkpoint.sha256").read_text():
            raise ValueError(f"Changed interval checkpoint: {directory}")
        hashes = directory_hashes(directory)
        hashes.pop("checkpoint.json")
        hashes.pop("checkpoint.sha256")
        if (
            hashes != checkpoint["files"]
            or checkpoint["start"] != start
            or checkpoint["end"] != end
            or checkpoint["sequence"] != run["data"]["sequence"]
            or checkpoint["object_id"] != run["data"]["object_id"]
        ):
            raise ValueError(f"Changed interval artifacts or identity: {directory}")
        restored[start] = checkpoint
    return restored


def commit_interval(root, video, result, config, rows, timing):
    start, end = timing["start"], timing["end"]
    directory = root / f"interval_{start:06d}_{end:06d}"
    with TemporaryDirectory(dir=root, prefix=".interval-") as tmp:
        staged = Path(tmp) / directory.name
        save_interval(staged, video, result, config.artifacts)
        write_json(
            staged / "checkpoint.json",
            {
                "start": start,
                "end": end,
                "sequence": config.sequence,
                "object_id": config.object_id,
                "accepted": result.accepted,
                "strategy": result.strategy,
                "rows": rows,
                "files": directory_hashes(staged),
            },
        )
        (staged / "checkpoint.sha256").write_text(sha256(staged / "checkpoint.json"))
        staged.rename(directory)
