"""Model contract shared by matting backends, independent of reference datasets."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from ego_exo_matting.datasets import Video


@dataclass(frozen=True)
class MattePrediction:
    frame_index: int
    alpha: np.ndarray  # Floating HxW, original resolution, finite and in [0,1].


class MattingModel(Protocol):
    def predict(self, video: Video, masks: Mapping[int, Path]) -> Iterator[MattePrediction]:
        """Yield exactly one prediction per supplied mask; no GT alpha is provided.

        Each call is an independent sequence/experiment arm. Backends must reset
        temporal state between calls. A backend may process frames sequentially.
        """
        ...


def validate_alpha(alpha: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if (
        len(shape) != 2
        or min(shape) <= 0
        or alpha.shape != shape
        or not np.issubdtype(alpha.dtype, np.floating)
        or not np.isfinite(alpha).all()
        or np.any(alpha < 0)
        or np.any(alpha > 1)
    ):
        raise ValueError("Predicted alpha must be floating HxW, finite and in [0,1].")
    return alpha.astype(np.float32)


def load_binary(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as source:
        labels = np.asarray(source)
    if labels.shape != shape or not ((labels == 0) | (labels == 255)).all():
        raise ValueError(f"Expected an original-resolution binary 0/255 mask: {path}")
    return labels == 255
