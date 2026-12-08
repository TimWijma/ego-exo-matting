"""Render saved soft mattes; video quantization is for display only."""

import json
import os
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from ego_exo_matting.artifacts import sha256, write_json
from ego_exo_matting.datasets.alpha import load_alpha
from ego_exo_matting.video import _VideoWriter, check_ffmpeg

from .base import validate_alpha


@dataclass(frozen=True)
class VideoExportConfig:
    enabled: bool = False
    encoder_preset: str = "veryfast"

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("video.enabled must be a boolean.")
        if self.encoder_preset not in {
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
            "slower",
            "veryslow",
        }:
            raise ValueError("Unknown video.encoder_preset for x264.")


def _checkerboard(shape: tuple[int, int]) -> np.ndarray:
    y, x = np.indices(shape)
    gray = np.where((x // 16 + y // 16) % 2, 192, 128).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _composite(rgb: np.ndarray, alpha: np.ndarray, background: np.ndarray) -> np.ndarray:
    return np.rint(rgb * alpha[..., None] + background * (1 - alpha[..., None])).astype(np.uint8)


def _titled_panels(panels: list[np.ndarray], titles: list[str], caption: str) -> np.ndarray:
    height, width = panels[0].shape[:2]
    header = 52
    result = np.zeros((height + header, width * len(panels), 3), np.uint8)
    result[header:] = np.concatenate(panels, axis=1)
    scale = min(0.55, width / 500)
    for column, title in enumerate(titles):
        for line, text in enumerate((title, caption)):
            cv2.putText(
                result,
                text,
                (column * width + 5, 20 + line * 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return result


def export_sequence_videos(
    sequence: dict, prediction_root: Path, output_dir: Path, options: VideoExportConfig
) -> dict[str, Path]:
    """Export only the contiguous covered span, including explicitly labeled anchors.

    Metrics still exclude anchors. Cutouts use input RGB as the foreground-color
    approximation; the grayscale alpha comparison displays the actual soft matte.
    """
    indices = sequence["covered_indices"]
    if len(indices) < 2 or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError("Video export requires consecutive covered frames.")
    frames = [sequence["frames"][index] for index in indices]
    times = np.asarray([frame["timestamp"] for frame in frames])
    steps = np.diff(times)
    if not np.isfinite(times).all() or steps[0] <= 0 or not np.allclose(steps, steps[0]):
        raise ValueError("Video export requires uniform source timestamps; no resampling.")
    fps = float(1 / steps[0])
    shape = tuple(sequence["shape"])
    height, width = shape
    background = _checkerboard(shape)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    paths = {kind: output_dir / f"{kind}.mp4" for kind in ("comparison", "alpha_comparison")}
    # Encode to fresh temporary paths first. A failed export preserves previous
    # complete videos and never changes scientific prediction/reference artifacts.
    with TemporaryDirectory(prefix="render_", dir=output_dir.parent) as temporary:
        temporary = Path(temporary)
        with ExitStack() as stack:
            writers = {
                kind: stack.enter_context(
                    _VideoWriter(
                        temporary / path.name,
                        shape=(height + 52, width * (4 if kind == "comparison" else 3)),
                        fps=fps,
                        preset=options.encoder_preset,
                    )
                )
                for kind, path in paths.items()
            }
            for index, frame in zip(indices, frames):
                with Image.open(frame["image"]) as image:
                    rgb = np.asarray(image.convert("RGB"))
                if rgb.shape != (*shape, 3):
                    raise ValueError(f"RGB resolution differs from prepared data: {frame['image']}")
                alphas = [load_alpha(Path(frame["alpha"]), shape)]
                for arm in ("dense_gt", "sparse_propagated"):
                    path = prediction_root / sequence["key"] / arm / f"{index:06d}.npz"
                    with np.load(path, allow_pickle=False) as saved:
                        if set(saved.files) != {"alpha"}:
                            raise ValueError(f"Expected a single float alpha array: {path}")
                        alphas.append(validate_alpha(saved["alpha"], shape))
                role = "anchor (not scored)" if index in sequence["anchors"] else "evaluated"
                caption = f"frame {frame['id']} | {role}"
                titles = ["Ground truth", "Dense-mask prediction", "Propagated-mask prediction"]
                composites = [_composite(rgb, alpha, background) for alpha in alphas]
                writers["comparison"].write(
                    _titled_panels(
                        [rgb, *composites],
                        ["Original RGB", *titles],
                        caption,
                    )
                )
                gray = [
                    np.repeat(np.rint(alpha[..., None] * 255).astype(np.uint8), 3, axis=2)
                    for alpha in alphas
                ]
                writers["alpha_comparison"].write(_titled_panels(gray, titles, caption))
        write_json(
            temporary / "videos.json",
            {
                "sequence": sequence["name"],
                "prediction_root": str(prediction_root),
                "fps": fps,
                "frame_indices": indices,
                "frame_ids": [frame["id"] for frame in frames],
                "anchors": sequence["anchors"],
                "evaluation_indices": sequence["evaluation_indices"],
                "options": asdict(options),
                "comparison_columns": [
                    "original_rgb",
                    "ground_truth",
                    "dense_gt",
                    "sparse_propagated",
                ],
                "alpha_comparison_columns": ["ground_truth", "dense_gt", "sparse_propagated"],
                "display": "8-bit H.264; cutout = alpha * input RGB + (1-alpha) * checkerboard",
            },
        )
        output_dir.mkdir(exist_ok=True)
        for name in [*(path.name for path in paths.values()), "videos.json"]:
            os.replace(temporary / name, output_dir / name)
    return paths


def export_experiment_videos(config) -> list[Path]:
    # Local import keeps config parsing independent of experiment orchestration.
    from .experiment import load_prepared

    check_ffmpeg()
    manifest = load_prepared(config)
    exported = []
    for model in config.models:
        root = config.output_dir / "predictions" / model["id"]
        job = json.loads((root / "job.json").read_text())
        request = config.output_dir / "requests" / f"{model['id']}.json"
        if (
            job["status"] != "completed"
            or job["model"] != model
            or job["request_sha256"] != sha256(request)
        ):
            raise ValueError(f"Incomplete/incompatible model output: {root}")
        entries = {(entry["sequence"], entry["arm"]): entry for entry in job["predictions"]}
        if len(entries) != len(job["predictions"]) or len(entries) != 2 * len(
            manifest["sequences"]
        ):
            raise ValueError("Missing/duplicate prediction index entries.")
        for sequence in manifest["sequences"]:
            for arm in ("dense_gt", "sparse_propagated"):
                entry = entries[(sequence["name"], arm)]
                if (
                    entry["key"] != sequence["key"]
                    or entry["frame_indices"] != sequence["covered_indices"]
                ):
                    raise ValueError("Video frame identities differ from saved predictions.")
            paths = export_sequence_videos(
                sequence,
                root,
                config.output_dir / "videos" / model["id"] / sequence["key"],
                config.video,
            )
            print(f"Videos for {model['id']} / {sequence['name']}:", flush=True)
            for kind, path in paths.items():
                print(f"  {kind}: {path}", flush=True)
                exported.append(path)
    return exported
