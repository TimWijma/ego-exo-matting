"""Shared data contract. Frame indices are positions within a video, starting at zero."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from PIL import Image


@dataclass(frozen=True)
class Frame:
    id: str
    image_path: Path
    timestamp: float  # Seconds on this video's timebase.


@dataclass(frozen=True)
class Video:
    """RGB inputs only: propagation backends never receive annotation paths."""

    name: str
    frames: tuple[Frame, ...]

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError("A video must contain at least one frame.")
        if len({frame.id for frame in self.frames}) != len(self.frames):
            raise ValueError("Frame IDs must be unique within a video.")
        timestamps = np.asarray([frame.timestamp for frame in self.frames])
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
            raise ValueError("Frame timestamps must be finite and strictly increasing.")
        for frame in self.frames:
            if not frame.image_path.is_file():
                raise FileNotFoundError(frame.image_path)

    @property
    def shape(self) -> tuple[int, int]:
        with Image.open(self.frames[0].image_path) as image:
            return image.height, image.width

    def clip(self, start: int, end: int) -> "Video":
        """Inclusive interval; local frame zero corresponds to `start` in the parent."""
        if not 0 <= start < end < len(self.frames):
            raise ValueError(f"Invalid inclusive interval [{start}, {end}].")
        return Video(self.name, self.frames[start : end + 1])


@dataclass(frozen=True)
class ObjectMask:
    foreground: NDArray[np.bool_]
    void: NDArray[np.bool_]


@dataclass(frozen=True)
class AnnotatedSequence:
    """Missing annotation means unknown; an existing zero mask means absent.

    Label images are integer instance IDs, with zero reserved for background.
    `void_label` optionally identifies pixels excluded from evaluation.
    """

    video: Video
    annotation_paths: Mapping[int, Path]
    void_label: int | None = None

    def __post_init__(self) -> None:
        if any(index < 0 or index >= len(self.video.frames) for index in self.annotation_paths):
            raise ValueError("An annotation index is outside the video.")
        for path in self.annotation_paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)

    def load_mask(self, frame_index: int, object_id: int) -> ObjectMask:
        if object_id <= 0 or object_id == self.void_label:
            raise ValueError("Object ID must be positive and different from the void label.")
        labels = self._load_labels(frame_index)
        void = (
            labels == self.void_label
            if self.void_label is not None
            else np.zeros_like(labels, bool)
        )
        return ObjectMask(labels == object_id, void)

    def object_ids(self) -> tuple[int, ...]:
        """All annotated instance IDs, excluding background and void; not model prompts.

        Scan available annotations so objects absent from the first frame are included.
        Sparse datasets can only enumerate objects present in their available labels.
        """
        objects = set()
        for index in sorted(self.annotation_paths):
            objects.update(int(value) for value in np.unique(self._load_labels(index)))
        return tuple(sorted(value for value in objects if value > 0 and value != self.void_label))

    def _load_labels(self, frame_index: int) -> NDArray:
        if frame_index not in self.annotation_paths:
            raise ValueError(f"No annotation for frame index {frame_index}; absence is unknown.")
        with Image.open(self.annotation_paths[frame_index]) as image:
            labels = np.asarray(image)
        if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Annotations must be integer ID images, not RGB visualizations.")
        if labels.shape != self.video.shape:
            raise ValueError(
                f"Annotation shape {labels.shape} differs from RGB {self.video.shape}."
            )
        return labels


class VideoDataset(Protocol):
    """Implement this small interface for another dataset or annotation encoding."""

    @property
    def sequence_names(self) -> tuple[str, ...]: ...

    def load_sequence(self, name: str) -> AnnotatedSequence: ...
