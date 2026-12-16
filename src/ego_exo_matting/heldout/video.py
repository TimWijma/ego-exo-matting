"""Decode each source video once, keeping only overlapping RGB windows on scratch."""

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..datasets import Frame, ObjectMask, Video
from ..datasets.egoexo import write_rgb
from ..models.sam2 import RGBClip, RGBFrame


def clips(path, jobs):
    """Jobs are sorted by start. Several objects can use the same source frames."""
    import av

    with TemporaryDirectory(prefix="heldout-") as tmp, av.open(str(path)) as container:
        frames = {}
        source = enumerate(container.decode(video=0))
        for job in jobs:
            first, last = job["start"], job["end"]
            for i in list(frames):
                if i < first:
                    frames.pop(i).image_path.unlink()
            if last not in frames:
                for index, frame in source:
                    if index < first:
                        continue
                    if frame.is_corrupt or frame.time is None:
                        raise ValueError(f"Corrupt frame or missing timestamp at {index} in {path}")
                    frames[index] = Frame(
                        str(index), write_rgb(Path(tmp), index, frame), frame.time
                    )
                    if index == last:
                        break
                if last not in frames:
                    raise ValueError(f"{path} ended before scheduled frame {last}.")
            yield job, Video(path.stem, tuple(frames[i] for i in range(first, last + 1)))


def rgb_clips(path: Path, jobs, prepare_rgb: Callable, cache_frames: int):
    """Keep resized, normalized images for overlapping windows and objects in memory."""
    import av

    with av.open(str(path)) as container:
        frames = {}
        source = enumerate(container.decode(video=0))
        for job in jobs:
            first, last = job["start"], job["end"]
            for i in list(frames):
                if i < first:
                    del frames[i]
            if last not in frames:
                for index, frame in source:
                    if index < first:
                        continue
                    if frame.is_corrupt or frame.time is None:
                        raise ValueError(f"Corrupt frame or missing timestamp at {index} in {path}")
                    rgb = frame.to_ndarray(format="bgr24")[..., ::-1]
                    frames[index] = RGBFrame(
                        str(index), frame.time, rgb.shape[:2], prepare_rgb(rgb)
                    )
                    if index == last:
                        break
                if last not in frames:
                    raise ValueError(f"{path} ended before scheduled frame {last}.")
            yield job, RGBClip(path, tuple(frames[i] for i in range(first, last + 1)), cache_frames)


def load_label(track, index, state, shape):
    """Decode just one known annotation. Never synthesize a label from missing data."""
    from ego4d.research.util.masks import decode_mask

    if index not in track["annotated_frames"]:
        raise ValueError(f"Unscheduled annotation at {index}.")
    masks = track["annotation"]
    if state == "A" and str(index) not in masks:
        mask = np.zeros(shape, bool)
    elif state == "V":
        entry = masks[str(index)]
        if (entry["height"], entry["width"]) != shape:
            raise ValueError(f"Frame {index} mask and video resolution differ.")
        mask = decode_mask(entry).astype(bool)
        if not mask.any():
            raise ValueError(f"Expected nonempty mask at {index}.")
    else:
        raise ValueError(f"Unknown or inconsistent annotation at {index}.")
    return ObjectMask(mask, np.zeros(shape, bool))
