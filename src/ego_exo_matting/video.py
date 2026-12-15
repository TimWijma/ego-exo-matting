"""Render saved predictions without rerunning inference or modifying source data."""

import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .artifacts import load_saved_mask_frames, write_json
from .datasets import AnnotatedSequence


def check_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("Video export requires ffmpeg with the libx264 encoder installed.")
    return executable


class VideoWriter:
    """Stream RGB to H.264, surfacing encoder errors without a codec fallback."""

    def __init__(self, path: Path, *, shape: tuple[int, int], fps: float, preset: str):
        self.path = path
        self.shape = shape
        self.log = TemporaryFile()
        height, width = shape
        command = [
            check_ffmpeg(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            preset,
            "-threads",
            "2",
            "-filter_threads",
            "1",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log
            )
        except BaseException:
            self.log.close()
            raise

    def __enter__(self) -> "VideoWriter":
        return self

    def write(self, rgb: np.ndarray) -> None:
        if rgb.shape != (*self.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid RGB frame for video {self.path}.")
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def __exit__(self, error_type, error, traceback) -> bool:
        broken_pipe = None
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError as close_error:
                broken_pipe = close_error
            if error is not None and self.process.poll() is None:
                self.process.terminate()
            return_code = self.process.wait()
            self.log.seek(0)
            details = self.log.read().decode(errors="replace").strip()
            if isinstance(error, BrokenPipeError) or broken_pipe or (error is None and return_code):
                raise RuntimeError(f"ffmpeg failed for {self.path}: {details}") from error
        finally:
            self.log.close()
        return False


def overlay(rgb: np.ndarray, mask: np.ndarray, opacity: float) -> np.ndarray:
    result = rgb.copy()
    result[mask] = ((1 - opacity) * rgb[mask] + opacity * np.array([255, 40, 40])).astype(np.uint8)
    return result


def checkerboard(shape: tuple[int, int]) -> np.ndarray:
    y, x = np.indices(shape)
    gray = np.where((x // 16 + y // 16) % 2, 192, 128).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def composite(rgb: np.ndarray, alpha: np.ndarray, background: np.ndarray) -> np.ndarray:
    return np.rint(rgb * alpha[..., None] + background * (1 - alpha[..., None])).astype(np.uint8)


def titled_panels(panels: list[np.ndarray], titles: list[str], caption: str) -> np.ndarray:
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


def export_comparison_videos(
    sequence: AnnotatedSequence,
    *,
    run_dir: Path,
    output_dir: Path,
    fps: float,
    overlay_opacity: float = 0.45,
    encoder_preset: str = "medium",
) -> dict[str, Path]:
    """Export aligned RGB, prediction overlay, and RGB/GT/prediction comparison videos.

    Only the contiguous anchored portion is rendered. Shared anchors occur once.
    Playback timing must match the source timestamps; this exporter does not resample.
    Predicted masks and metric inputs are never resized or altered by rendering.
    """
    started = perf_counter()
    check_ffmpeg()
    if encoder_preset not in {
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
        raise ValueError("Unknown x264 encoder preset.")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Playback fps must be finite and positive.")
    if not np.isfinite(overlay_opacity) or not 0 <= overlay_opacity <= 1:
        raise ValueError("Overlay opacity must be in [0, 1].")
    run, frames = load_saved_mask_frames(run_dir, sequence=sequence)
    if not np.allclose(np.diff([frame["timestamp"] for frame in frames]), 1 / fps):
        raise ValueError(
            "Playback fps must match uniform source timestamps; no resampling is applied."
        )
    height, width = sequence.video.shape
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {
        kind: output_dir / f"{kind}.mp4" for kind in ("original", "interpolated", "comparison")
    }
    object_id = run["data"]["object_id"]
    header = 32
    with ExitStack() as stack:
        writers = {
            kind: stack.enter_context(
                VideoWriter(
                    path,
                    shape=(height + header, width * 3) if kind == "comparison" else (height, width),
                    fps=fps,
                    preset=encoder_preset,
                )
            )
            for kind, path in paths.items()
        }
        for frame in frames:
            index = frame["index"]
            with Image.open(sequence.video.frames[index].image_path) as image:
                rgb = np.asarray(image.convert("RGB"))
            with Image.open(frame["mask"]) as image:
                labels = np.asarray(image)
            if rgb.shape != (height, width, 3) or labels.shape != (height, width):
                raise ValueError(f"Image/mask resolution mismatch at frame {index}.")
            if not np.isin(labels, [0, 255]).all():
                raise ValueError(f"Expected a binary 0/255 exported mask at frame {index}.")
            prediction = overlay(rgb, labels > 0, overlay_opacity)
            has_ground_truth = index in sequence.annotation_paths
            if has_ground_truth:
                reference = sequence.load_mask(index, object_id)
                ground_truth = overlay(rgb, reference.foreground, overlay_opacity)
                ground_truth[reference.void] = 128
            else:
                ground_truth = rgb.copy()
            caption = "Manual anchor" if frame["anchor"] else "Interpolated"
            if not frame["anchor"] and frame["accepted"] is False:
                caption += " (rejected candidate)"
            titles = [
                f"Original RGB | frame {frame['id']}",
                "Ground truth (void = gray)" if has_ground_truth else "Ground truth unavailable",
                caption,
            ]
            comparison = np.zeros((height + header, width * 3, 3), np.uint8)
            comparison[header:] = np.concatenate((rgb, ground_truth, prediction), axis=1)
            for column, title in enumerate(titles):
                cv2.putText(
                    comparison,
                    title,
                    (column * width + 8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            writers["original"].write(rgb)
            writers["interpolated"].write(prediction)
            writers["comparison"].write(comparison)
    write_json(
        output_dir / "videos.json",
        {
            "run_dir": run_dir.resolve(),
            "sequence": sequence.video.name,
            "object_id": object_id,
            "fps": fps,
            "frame_count": len(frames),
            "frames": frames,
            "overlay_opacity": overlay_opacity,
            "comparison_columns": ["original_rgb", "ground_truth_overlay", "interpolated_overlay"],
            "encoding": "H.264, CRF 18, yuv420p, right/bottom padding to even dimensions if needed",
            "encoder_preset": encoder_preset,
            "export_seconds": perf_counter() - started,
        },
    )
    return paths


# Original standalone preview scripts import these names.
_VideoWriter = VideoWriter
_overlay = overlay
