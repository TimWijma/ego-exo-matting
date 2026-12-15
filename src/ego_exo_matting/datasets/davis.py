"""DAVIS 2017 train/val indexed PNG annotations, without modifying the source data."""

from pathlib import Path

import numpy as np

from .base import AnnotatedSequence, Frame, Video

DAVIS_VOID_LABEL = 255


class DAVISDataset:
    def __init__(self, root: Path, *, split: str, resolution: str, fps: float):
        self.root = Path(root).resolve()
        if split not in {"train", "val", "all"}:
            raise ValueError("DAVIS split must be 'train', 'val', or 'all' (train + val).")
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive.")
        self.fps = fps
        self.resolution = resolution
        self.split = split
        names = []
        for subset in ("train", "val") if split == "all" else (split,):
            split_path = self.root / "ImageSets" / "2017" / f"{subset}.txt"
            subset_names = [
                line.strip() for line in split_path.read_text().splitlines() if line.strip()
            ]
            if not subset_names or len(set(subset_names)) != len(subset_names):
                raise ValueError(f"Empty or duplicate sequence names in {split_path}.")
            names.extend(subset_names)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate sequence names across the requested DAVIS splits.")
        self._names = tuple(names)

    @property
    def sequence_names(self) -> tuple[str, ...]:
        return self._names

    def load_sequence(self, name: str) -> AnnotatedSequence:
        if name not in self.sequence_names:
            raise ValueError(f"Sequence {name!r} is not in the {self.split!r} split.")
        image_dir = self.root / "JPEGImages" / self.resolution / name
        paths = sorted(image_dir.glob("*.jpg"), key=lambda path: int(path.stem))
        if not paths:
            raise FileNotFoundError(f"No JPEG frames in {image_dir}.")
        if [int(path.stem) for path in paths] != list(range(len(paths))):
            raise ValueError("DAVIS frame numbers must be contiguous and start at zero.")
        frames = tuple(Frame(path.stem, path, index / self.fps) for index, path in enumerate(paths))
        annotation_dir = self.root / "Annotations" / self.resolution / name
        annotations = {
            index: annotation_dir / f"{frame.id}.png" for index, frame in enumerate(frames)
        }
        return AnnotatedSequence(Video(name, frames), annotations, void_label=DAVIS_VOID_LABEL)
