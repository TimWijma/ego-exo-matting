"""Explicit experiment settings; filesystem paths are relative to the config file."""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from .artifacts import ArtifactConfig
from .datasets import AnnotatedSequence, DAVISDataset, ManifestDataset, VideoDataset
from .interpolation import InterpolationConfig
from .models.factory import AdapterConfig, parse_model
from .models.sam2 import SAM2Config


@dataclass(frozen=True)
class ExperimentConfig:
    source: Path
    raw: dict[str, Any]
    dataset: VideoDataset
    sequence: str | tuple[str, ...]
    object_id: int | tuple[int, ...] | Literal["all"]
    anchors: tuple[int, ...] | None
    anchor_stride: int | None
    model: SAM2Config | AdapterConfig
    interpolation: InterpolationConfig
    evaluate: bool
    seed: int
    output_dir: Path
    artifacts: ArtifactConfig = field(default_factory=ArtifactConfig)

    @property
    def is_batch(self) -> bool:
        return (
            not isinstance(self.sequence, str)
            or self.sequence == "all"
            or type(self.object_id) is not int
        )

    def selected_sequences(self) -> tuple[str, ...]:
        """Preserve list order, or use the adapter's split order for 'all'."""
        if isinstance(self.sequence, str):
            names = self.dataset.sequence_names if self.sequence == "all" else (self.sequence,)
        elif isinstance(self.sequence, tuple):
            names = self.sequence
        else:
            raise ValueError("sequence must be a name, a nonempty array of names, or 'all'.")
        if not names or any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("sequence must contain at least one nonempty sequence name.")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate names in sequence selection.")
        unknown = [name for name in names if name not in self.dataset.sequence_names]
        if unknown:
            raise ValueError(f"Sequences are not in the configured dataset/split: {unknown}.")
        return tuple(names)

    def selected_objects(self, sequence: AnnotatedSequence) -> tuple[int, ...]:
        available = sequence.object_ids()
        if self.object_id == "all":
            if not available:
                raise ValueError(f"Sequence {sequence.video.name!r} has no annotated objects.")
            return available
        objects = self.object_id if isinstance(self.object_id, tuple) else (self.object_id,)
        missing = [object_id for object_id in objects if object_id not in available]
        if missing:
            raise ValueError(
                f"Sequence {sequence.video.name!r} has no annotations for object IDs {missing}."
            )
        return objects

    def sequence_configs(self) -> tuple["ExperimentConfig", ...]:
        """Keep the single-run layout; give batch videos separate safe directories."""
        names = self.selected_sequences()
        if not self.is_batch:
            return (self,)
        return tuple(
            replace(
                self,
                sequence=name,
                output_dir=self.output_dir / quote(name, safe="").replace(".", "%2E"),
            )
            for name in names
        )

    def anchor_indices(self, frame_count: int) -> tuple[int, ...]:
        anchors = self.anchors
        if anchors is None:
            anchors = tuple(range(0, frame_count, self.anchor_stride))
        if len(anchors) < 2 or any(type(index) is not int for index in anchors):
            raise ValueError("Provide at least two integer anchor indices.")
        if anchors[0] < 0 or anchors[-1] >= frame_count:
            raise ValueError("Anchor indices are outside the video.")
        if any(right - left < 2 for left, right in zip(anchors, anchors[1:])):
            raise ValueError("Anchors must increase, with at least one intermediate frame per gap.")
        return anchors


def load_config(path: Path) -> ExperimentConfig:
    path = path.resolve()
    return parse_config(path, json.loads(path.read_text()))


def parse_config(path: Path, raw: dict) -> ExperimentConfig:
    required = {
        "dataset",
        "sequence",
        "object_id",
        "model",
        "interpolation",
        "evaluate",
        "seed",
        "output_dir",
    }
    if not required <= raw.keys() or raw.keys() - required - {
        "anchors",
        "anchor_stride",
        "artifacts",
    }:
        raise ValueError(f"Config requires {sorted(required)} and one of anchors/anchor_stride.")
    if ("anchors" in raw) == ("anchor_stride" in raw):
        raise ValueError("Specify exactly one of 'anchors' or 'anchor_stride'.")
    object_selection = raw["object_id"]
    if object_selection != "all":
        objects = object_selection if isinstance(object_selection, list) else [object_selection]
        if not objects or any(type(value) is not int or value <= 0 for value in objects):
            raise ValueError("object_id must be a positive integer, a nonempty ID array, or 'all'.")
        if len(set(objects)) != len(objects):
            raise ValueError("Duplicate IDs in object_id selection.")
    if type(raw["seed"]) is not int or not 0 <= raw["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    if type(raw["evaluate"]) is not bool:
        raise ValueError("evaluate must be a JSON boolean.")
    stride = raw.get("anchor_stride")
    if "anchor_stride" in raw and (type(stride) is not int or stride < 2):
        raise ValueError("anchor_stride must be an integer of at least two frames.")
    if "anchors" in raw and not isinstance(raw["anchors"], list):
        raise ValueError("anchors must be a list of frame indices.")
    dataset_data = raw["dataset"]
    if dataset_data["type"] == "davis":
        if set(dataset_data) != {"type", "root", "split", "resolution", "fps"}:
            raise ValueError("DAVIS dataset settings require type/root/split/resolution/fps.")
        dataset = DAVISDataset(
            (path.parent / dataset_data["root"]).resolve(),
            split=dataset_data["split"],
            resolution=dataset_data["resolution"],
            fps=dataset_data["fps"],
        )
    elif dataset_data["type"] == "manifest":
        if set(dataset_data) != {"type", "path"}:
            raise ValueError("Manifest dataset settings require only type/path.")
        dataset = ManifestDataset((path.parent / dataset_data["path"]).resolve())
    else:
        raise ValueError(f"Unknown dataset type: {dataset_data['type']!r}.")
    model_data = dict(raw["model"])
    model_data["checkpoint"] = (path.parent / model_data["checkpoint"]).resolve()
    config = ExperimentConfig(
        source=path,
        raw=raw,
        dataset=dataset,
        sequence=tuple(raw["sequence"]) if isinstance(raw["sequence"], list) else raw["sequence"],
        object_id=tuple(object_selection)
        if isinstance(object_selection, list)
        else object_selection,
        anchors=tuple(raw["anchors"]) if "anchors" in raw else None,
        anchor_stride=stride,
        model=parse_model(model_data),
        interpolation=InterpolationConfig(**raw["interpolation"]),
        evaluate=raw["evaluate"],
        seed=raw["seed"],
        output_dir=(path.parent / raw["output_dir"]).resolve(),
        artifacts=ArtifactConfig(**raw.get("artifacts", {})),
    )
    config.selected_sequences()
    return config
