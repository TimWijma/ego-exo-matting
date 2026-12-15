"""Auditable outputs, including raw logits and a visual preview for each interval."""

import csv
import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from .datasets import AnnotatedSequence, Video
from .interpolation import InterpolationResult


@dataclass(frozen=True)
class ArtifactConfig:
    logit_storage: str = "uncompressed"

    def __post_init__(self) -> None:
        if self.logit_storage not in {"uncompressed", "compressed", "none"}:
            raise ValueError("logit_storage must be 'uncompressed', 'compressed', or 'none'.")


@contextmanager
def atomic_file(path: Path):
    """Publish on the destination filesystem only after the writer closes successfully."""
    with TemporaryDirectory(dir=path.parent, prefix=".writing-") as tmp:
        staged = Path(tmp) / path.name
        yield staged
        staged.replace(path)


def write_json(path: Path, value) -> None:
    with atomic_file(path) as staged:
        staged.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())


def write_csv(path: Path, rows: list[dict]) -> None:
    with atomic_file(path) as staged, staged.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def directory_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_info(*, adapter: str | None = None) -> dict:
    import torch

    source_root = Path(__file__).parent
    packages = {
        dist.metadata["Name"]: dist.version
        for dist in metadata.distributions()
        if dist.metadata["Name"]
    }
    direct_url = None
    if adapter is None:
        direct_url = metadata.distribution("SAM-2").read_text("direct_url.json")
    else:
        from importlib.util import find_spec

        origin = find_spec(adapter.split(":")[0]).origin
        if not origin:
            raise ValueError(f"Cannot identify adapter source: {adapter}")
        adapter = {"backend": adapter, "sha256": sha256(Path(origin))}
    return {
        "packages": dict(sorted(packages.items())),
        "adapter": adapter,
        "sam2_source": json.loads(direct_url) if direct_url else None,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "source_sha256": {
            str(path.relative_to(source_root)): sha256(path)
            for path in sorted(source_root.rglob("*.py"))
        },
    }


def save_interval(
    directory: Path,
    video: Video,
    result: InterpolationResult,
    options: ArtifactConfig = ArtifactConfig(),
) -> None:
    directory.mkdir()
    masks_dir = directory / "masks"
    masks_dir.mkdir()
    for index, mask in enumerate(result.masks):
        # Local index filenames are safe even when source IDs contain path separators.
        Image.fromarray(mask.astype(np.uint8) * 255).save(masks_dir / f"{index:06d}.png")
    if options.logit_storage != "none":
        save_logits = np.savez_compressed if options.logit_storage == "compressed" else np.savez
        save_logits(
            directory / "logits.npz",
            forward=result.forward_logits,
            backward=result.backward_logits,
            fused=result.fused_logits,
        )
    details = {
        "frames": [asdict(frame) for frame in video.frames],
        "accepted": result.accepted,
        "reconstruction": None,
        "logit_storage": options.logit_storage,
    }
    if result.reconstruction is not None:
        reconstruction = result.reconstruction
        details["reconstruction"] = {
            "midpoint_local_index": reconstruction.midpoint,
            "left": reconstruction.left_score.to_dict(),
            "right": reconstruction.right_score.to_dict(),
            "mean": reconstruction.score.to_dict(),
        }
        for side in ("left", "right"):
            mask = getattr(reconstruction, f"{side}_mask")
            Image.fromarray(mask.astype(np.uint8) * 255).save(
                directory / f"reconstructed_{side}.png"
            )
    write_json(directory / "interval.json", details)
    _save_preview(directory / "preview.jpg", video, result)


def _save_preview(path: Path, video: Video, result: InterpolationResult) -> None:
    height, width = video.shape
    caption = 24
    canvas = Image.new("RGB", (width * 3, (height + caption) * 2), "white")
    draw = ImageDraw.Draw(canvas)
    for column, index in enumerate((0, (len(video.frames) - 1) // 2, len(video.frames) - 1)):
        with Image.open(video.frames[index].image_path) as source:
            rgb = np.asarray(source.convert("RGB"))
        overlay = rgb.copy()
        mask = result.masks[index]
        overlay[mask] = (rgb[mask] * 0.55 + np.array([255, 40, 40]) * 0.45).astype(np.uint8)
        canvas.paste(Image.fromarray(rgb), (column * width, caption))
        canvas.paste(Image.fromarray(overlay), (column * width, height + 2 * caption))
        label = f"frame {video.frames[index].id}"
        draw.text((column * width + 5, 5), label, fill="black")
        kind = "manual anchor" if index in (0, len(video.frames) - 1) else "interpolated mask"
        draw.text((column * width + 5, height + caption + 5), kind, fill="black")
    canvas.save(path, quality=90)


def load_saved_mask_frames(
    run_dir: Path, *, sequence: AnnotatedSequence | None = None
) -> tuple[dict, list[dict]]:
    """Resolve mask paths in source order, including each shared anchor once."""
    run = json.loads((run_dir / "run.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    if run["status"] != "completed":
        raise ValueError("Only completed runs can be rendered.")
    if sequence is None:
        source_frames = run["frame_manifest"]
    else:
        if run["data"]["sequence"] != sequence.video.name:
            raise ValueError("The supplied sequence differs from the saved run.")
        source_frames = [
            {"id": frame.id, "timestamp": frame.timestamp} for frame in sequence.video.frames
        ]
    anchors = set(run["data"]["anchors"])
    frames = {}
    previous_end = None
    for interval in summary["intervals"]:
        start, end = interval["start"], interval["end"]
        if not 0 <= start < end < len(source_frames):
            raise ValueError("Saved interval indices are outside the supplied video.")
        if previous_end is not None and start != previous_end:
            raise ValueError("Video export requires consecutive intervals sharing an anchor.")
        directory = run_dir / f"interval_{start:06d}_{end:06d}"
        details = read_json(directory / "interval.json")
        saved = details["frames"]
        hashes = None
        if (directory / "checkpoint.json").is_file():
            if (
                sha256(directory / "checkpoint.json")
                != (directory / "checkpoint.sha256").read_text()
            ):
                raise ValueError(f"Changed interval checkpoint: {directory}")
            hashes = read_json(directory / "checkpoint.json")["files"]
            if (
                sha256(directory / "interval.json") != hashes["interval.json"]
                or details["accepted"] != interval["accepted"]
            ):
                raise ValueError(f"Changed interval metadata: {directory}")
        if len(saved) != end - start + 1:
            raise ValueError("Saved interval frame count does not match its indices.")
        for offset, index in enumerate(range(start, end + 1)):
            source = source_frames[index]
            if saved[offset]["id"] != source["id"] or not np.isclose(
                saved[offset]["timestamp"], source["timestamp"]
            ):
                raise ValueError(f"Saved frame identity/time does not match source frame {index}.")
            mask_path = directory / "masks" / f"{offset:06d}.png"
            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)
            if hashes and sha256(mask_path) != hashes[f"masks/{offset:06d}.png"]:
                raise ValueError(f"Changed mask: {mask_path}")
            if index in frames:
                with Image.open(frames[index]["mask"]) as left, Image.open(mask_path) as right:
                    if not np.array_equal(np.asarray(left), np.asarray(right)):
                        raise ValueError("The shared anchor has inconsistent exported masks.")
                continue  # Render a shared anchor exactly once.
            frames[index] = {
                "index": index,
                "id": source["id"],
                "timestamp": source["timestamp"],
                "mask": mask_path,
                "anchor": index in anchors,
                "accepted": interval["accepted"],
            }
        previous_end = end
    if not frames:
        raise ValueError("The saved run contains no frames to render.")
    return run, list(frames.values())
