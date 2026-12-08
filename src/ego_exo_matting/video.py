"""Render saved predictions without rerunning inference or modifying source data."""

import json
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .artifacts import write_json
from .datasets import AnnotatedSequence


def check_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("Video export requires ffmpeg with the libx264 encoder installed.")
    return executable


class _VideoWriter:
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

    def __enter__(self) -> "_VideoWriter":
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
        saved = json.loads((directory / "interval.json").read_text())["frames"]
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


def _overlay(rgb: np.ndarray, mask: np.ndarray, opacity: float) -> np.ndarray:
    overlay = rgb.copy()
    overlay[mask] = ((1 - opacity) * rgb[mask] + opacity * np.array([255, 40, 40])).astype(np.uint8)
    return overlay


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
                _VideoWriter(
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
            prediction = _overlay(rgb, labels > 0, overlay_opacity)
            has_ground_truth = index in sequence.annotation_paths
            if has_ground_truth:
                reference = sequence.load_mask(index, object_id)
                ground_truth = _overlay(rgb, reference.foreground, overlay_opacity)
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
