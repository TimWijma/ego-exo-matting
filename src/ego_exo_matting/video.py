"""Render saved predictions without rerunning inference or modifying source data."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np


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
