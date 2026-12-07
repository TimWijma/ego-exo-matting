"""Auditable outputs, including raw logits and a visual preview for each interval."""

import hashlib
import json
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .datasets import Video
from .interpolation import InterpolationResult


@dataclass(frozen=True)
class ArtifactConfig:
    logit_storage: str = "uncompressed"

    def __post_init__(self) -> None:
        if self.logit_storage not in {"uncompressed", "compressed", "none"}:
            raise ValueError("logit_storage must be 'uncompressed', 'compressed', or 'none'.")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_info() -> dict:
    import torch

    source_root = Path(__file__).parent
    packages = {
        dist.metadata["Name"]: dist.version
        for dist in metadata.distributions()
        if dist.metadata["Name"]
    }
    sam2_distribution = metadata.distribution("SAM-2")
    direct_url = sam2_distribution.read_text("direct_url.json")
    return {
        "packages": dict(sorted(packages.items())),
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
