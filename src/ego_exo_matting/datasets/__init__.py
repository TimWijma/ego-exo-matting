"""Adapters returning the same video and indexed-mask representation."""

from .base import AnnotatedSequence, Frame, ObjectMask, Video, VideoDataset
from .davis import DAVISDataset
from .manifest import ManifestDataset

__all__ = [
    "AnnotatedSequence",
    "DAVISDataset",
    "Frame",
    "ManifestDataset",
    "ObjectMask",
    "Video",
    "VideoDataset",
]
