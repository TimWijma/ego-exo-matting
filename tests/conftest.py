from contextlib import contextmanager

import numpy as np
import pytest
from PIL import Image

from ego_exo_matting.datasets import Frame, Video
from ego_exo_matting.interpolation import InterpolationConfig


@pytest.fixture
def video(tmp_path):
    frames = []
    for index, timestamp in enumerate((0.0, 0.1, 0.5, 0.9, 1.0)):
        path = tmp_path / f"{index:05d}.jpg"
        Image.new("RGB", (16, 12), "gray").save(path)
        frames.append(Frame(str(index), path, timestamp))
    return Video("synthetic", tuple(frames))


@pytest.fixture
def interpolation_config():
    return InterpolationConfig(
        logit_threshold=0.0,
        reconstruct=True,
        acceptance_threshold=None,
        boundary_tolerance=0.008,
    )


class ScriptedModel:
    """Returns a prescribed logit map for each call and records every seed."""

    def __init__(self, scripts):
        self.scripts = scripts
        self.calls = []

    @contextmanager
    def open(self, video):
        self.video = video
        yield self

    def propagate(self, *, start, end, mask):
        self.calls.append((start, end, mask.copy()))
        script = self.scripts[len(self.calls) - 1]
        return {
            index: np.full(mask.shape, script, dtype=np.float32)
            if np.isscalar(script)
            else script[index].copy()
            for index in range(min(start, end), max(start, end) + 1)
        }
