"""Generic JSON adapter for extracted images with sparse or dense indexed masks."""

import json
from pathlib import Path

from .base import AnnotatedSequence, Frame, Video


class ManifestDataset:
    def __init__(self, manifest_path: Path):
        self.path = Path(manifest_path).resolve()
        self._data = json.loads(self.path.read_text())
        if set(self._data) != {"sequences"} or not self._data["sequences"]:
            raise ValueError("A manifest must contain a nonempty 'sequences' object.")

    @property
    def sequence_names(self) -> tuple[str, ...]:
        return tuple(self._data["sequences"])

    def load_sequence(self, name: str) -> AnnotatedSequence:
        data = self._data["sequences"][name]
        if set(data) - {"frames", "void_label"}:
            raise ValueError(f"Unknown sequence fields in {name!r}.")
        frames = []
        annotations = {}
        for index, item in enumerate(data["frames"]):
            if set(item) - {"id", "image", "timestamp", "annotation"}:
                raise ValueError(f"Unknown frame fields at index {index}.")
            frames.append(
                Frame(str(item["id"]), self._resolve(item["image"]), float(item["timestamp"]))
            )
            if item.get("annotation") is not None:
                annotations[index] = self._resolve(item["annotation"])
        return AnnotatedSequence(Video(name, tuple(frames)), annotations, data.get("void_label"))

    def _resolve(self, value: str) -> Path:
        return (self.path.parent / value).resolve()
