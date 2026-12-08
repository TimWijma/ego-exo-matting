"""Dataset-independent dense alpha references; models receive RGB and masks only."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from .base import Frame, Video


def load_alpha(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Decode an 8/16-bit single-channel matte without binarization or resizing."""
    with Image.open(path) as image:
        if image.mode not in {"L", "I;16", "I;16B", "I"}:
            raise ValueError(f"Alpha must be a grayscale image, got {image.mode}: {path}")
        alpha = np.asarray(image)
        scale = 255 if image.mode == "L" else 65535
    if alpha.shape != shape or alpha.min() < 0 or alpha.max() > scale:
        raise ValueError(f"Invalid alpha resolution/range: {path}")
    return alpha.astype(np.float32) / scale


@dataclass(frozen=True)
class AlphaSequence:
    video: Video
    alpha_paths: tuple[Path, ...]

    def __post_init__(self):
        if len(self.alpha_paths) != len(self.video.frames):
            raise ValueError("Every RGB frame needs exactly one alpha reference.")
        for path in self.alpha_paths:
            if not path.is_file():
                raise FileNotFoundError(path)

    def load_alpha(self, index: int) -> np.ndarray:
        return load_alpha(self.alpha_paths[index], self.video.shape)


class AlphaDataset(Protocol):
    @property
    def sequence_names(self) -> tuple[str, ...]: ...

    def load_sequence(self, name: str) -> AlphaSequence: ...


class VideoMatteDataset:
    """RVM benchmark layout: <partition>/<clip>/{com,pha}/<frame>.png.

    Static/moving-background partitions remain separate sequence identities.
    FPS is required: the extracted PNG benchmark does not encode a timebase.
    """

    def __init__(self, root: Path, *, partitions: list[str], fps: float):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("An explicit positive source FPS is required.")
        if not partitions or len(set(partitions)) != len(partitions):
            raise ValueError("Specify unique VideoMatte partitions.")
        self.root, self.fps = Path(root).resolve(), fps
        self._directories = {}
        for partition in partitions:
            if partition not in {"videomatte_static", "videomatte_motion"}:
                raise ValueError(f"Unknown VideoMatte partition: {partition}")
            directory = self.root / partition
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            for clip in sorted(directory.iterdir()):
                if clip.is_dir():
                    self._directories[f"{partition}/{clip.name}"] = clip
        if not self._directories:
            raise ValueError("No VideoMatte sequences found.")

    @property
    def sequence_names(self) -> tuple[str, ...]:
        return tuple(self._directories)

    def load_sequence(self, name: str) -> AlphaSequence:
        directory = self._directories[name]
        images = sorted((directory / "com").glob("*.png"))
        alphas = sorted((directory / "pha").glob("*.png"))
        if not images or [p.stem for p in images] != [p.stem for p in alphas]:
            raise ValueError(f"RGB/alpha frame identities do not match in {name}.")
        numbers = [int(p.stem) for p in images]
        if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
            raise ValueError(f"Nonconsecutive VideoMatte frame numbers in {name}.")
        return AlphaSequence(
            Video(name, tuple(Frame(p.stem, p, i / self.fps) for i, p in enumerate(images))),
            tuple(alphas),
        )


class AlphaManifestDataset:
    """Alternative datasets: sequences -> frames [{id,image,alpha,timestamp}]."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self.data = json.loads(self.path.read_text())["sequences"]
        if not self.data:
            raise ValueError("An alpha manifest must have sequences.")

    @property
    def sequence_names(self) -> tuple[str, ...]:
        return tuple(self.data)

    def load_sequence(self, name: str) -> AlphaSequence:
        items = self.data[name]["frames"]
        return AlphaSequence(
            Video(
                name,
                tuple(
                    Frame(
                        str(item["id"]),
                        (self.path.parent / item["image"]).resolve(),
                        float(item["timestamp"]),
                    )
                    for item in items
                ),
            ),
            tuple((self.path.parent / item["alpha"]).resolve() for item in items),
        )
