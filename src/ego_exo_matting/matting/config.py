"""Explicit settings for paired mask-source experiments; paths are config-relative."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ego_exo_matting.artifacts import ArtifactConfig
from ego_exo_matting.datasets.alpha import AlphaDataset, AlphaManifestDataset, VideoMatteDataset
from ego_exo_matting.interpolation import InterpolationConfig
from ego_exo_matting.models.factory import parse_model

from .metrics import MattingMetricConfig
from .outputs import ARMS


@dataclass(frozen=True)
class VideoExportConfig:
    enabled: bool = False
    encoder_preset: str = "veryfast"

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("video.enabled must be a boolean.")
        if self.encoder_preset not in {
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
            "slower",
            "veryslow",
        }:
            raise ValueError("Unknown video.encoder_preset for x264.")


@dataclass(frozen=True)
class MaskStudy:
    dilation_iou: list[float]
    erosion_iou: list[float]
    cutout_fraction: list[float]
    radii: str
    cutout_sampling: str

    def __post_init__(self):
        if self.radii not in ("euclidean", "integer"):
            raise ValueError("radii must be euclidean or integer.")
        if self.cutout_sampling not in ("nested", "independent"):
            raise ValueError("cutout_sampling must be nested or independent.")
        for name in ("dilation_iou", "erosion_iou", "cutout_fraction"):
            levels = getattr(self, name)
            if (
                not isinstance(levels, list)
                or any(type(x) not in (int, float) or not 0 < x < 1 for x in levels)
                or len(set(levels)) != len(levels)
            ):
                raise ValueError(f"{name} must list unique targets strictly between 0 and 1.")

    @property
    def arms(self):
        return tuple(
            f"{kind}_{level}"
            for kind, levels in (
                ("dilation", self.dilation_iou),
                ("erosion", self.erosion_iou),
                ("cutout", self.cutout_fraction),
            )
            for level in levels
        )


@dataclass(frozen=True)
class MattingExperimentConfig:
    source: Path
    raw: dict
    dataset: AlphaDataset
    sequences: tuple[str, ...]
    binary_threshold: float
    anchor_fps: float
    propagation_config: dict
    models: tuple[dict, ...]
    metrics: MattingMetricConfig
    seed: int
    output_dir: Path
    video: VideoExportConfig = VideoExportConfig()
    mask_study: MaskStudy | None = None

    @property
    def prediction_arms(self):
        return (*ARMS, *self.mask_study.arms) if self.mask_study else ARMS


def load_propagation_settings(raw: dict) -> dict:
    if set(raw) != {"model", "interpolation", "artifacts"}:
        raise ValueError("Propagation template requires only model/interpolation/artifacts.")
    model = dict(raw["model"])
    checkpoint = Path(model["checkpoint"])
    if not checkpoint.is_absolute():
        raise ValueError("Inline propagation settings require a resolved checkpoint path.")
    model["checkpoint"] = checkpoint
    interpolation = InterpolationConfig(**raw["interpolation"])
    if interpolation.acceptance_threshold is not None:
        raise ValueError("This paired protocol requires acceptance_threshold=null (no filtering).")
    return {
        "model": asdict(parse_model(model)),
        "interpolation": asdict(interpolation),
        "artifacts": asdict(ArtifactConfig(**raw["artifacts"])),
    }


def parse_config(path: Path, raw: dict) -> MattingExperimentConfig:
    required = {
        "dataset",
        "sequence",
        "binary_threshold",
        "anchor_fps",
        "protocol",
        "propagation_config",
        "models",
        "metrics",
        "seed",
        "output_dir",
    }
    if not required <= raw.keys() or raw.keys() - required - {"video", "mask_study"}:
        raise ValueError(
            f"Matting config requires {sorted(required)}; video and mask_study are optional."
        )
    if raw["protocol"] != "paired_intermediate_per_frame_unfiltered":
        raise ValueError(
            "Only the paired per-frame, intermediate-only, unfiltered protocol is supported."
        )
    data = raw["dataset"]
    if data["type"] == "videomatte":
        if set(data) != {"type", "root", "partitions", "fps"}:
            raise ValueError("VideoMatte requires type/root/partitions/fps.")
        dataset = VideoMatteDataset(
            (path.parent / data["root"]).resolve(), partitions=data["partitions"], fps=data["fps"]
        )
    elif data["type"] == "alpha_manifest":
        if set(data) != {"type", "path"}:
            raise ValueError("Alpha manifest requires type/path.")
        dataset = AlphaManifestDataset((path.parent / data["path"]).resolve())
    else:
        raise ValueError(f"Unknown alpha dataset: {data['type']}")
    selection = raw["sequence"]
    names = (
        dataset.sequence_names
        if selection == "all"
        else (selection,)
        if isinstance(selection, str)
        else tuple(selection)
    )
    if (
        not names
        or len(set(names)) != len(names)
        or any(name not in dataset.sequence_names for name in names)
    ):
        raise ValueError("Select unique existing sequence names, an array, or 'all'.")
    threshold, anchor_fps = raw["binary_threshold"], raw["anchor_fps"]
    if not np.isfinite(threshold) or not 0 <= threshold < 1:
        raise ValueError("binary_threshold must be in [0,1).")
    if not np.isfinite(anchor_fps) or anchor_fps <= 0:
        raise ValueError("anchor_fps must be finite and positive.")
    if type(raw["seed"]) is not int or raw["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer.")
    load_propagation_settings(raw["propagation_config"])
    return MattingExperimentConfig(
        path,
        raw,
        dataset,
        tuple(names),
        threshold,
        anchor_fps,
        raw["propagation_config"],
        parse_models(path, raw["models"]),
        MattingMetricConfig(**raw["metrics"]),
        raw["seed"],
        (path.parent / raw["output_dir"]).resolve(),
        VideoExportConfig(**raw.get("video", {})),
        MaskStudy(**raw["mask_study"]) if "mask_study" in raw else None,
    )


def parse_models(path: Path, entries: list[dict]) -> tuple[dict, ...]:
    models = []
    for model in entries:
        if set(model) != {"id", "backend", "python", "options"}:
            raise ValueError("Each matting model requires id/backend/python/options.")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", model["id"]):
            raise ValueError("Model IDs must be safe directory names.")
        if model["backend"] != "sam2matting" and ":" not in model["backend"]:
            raise ValueError("Backend must be 'sam2matting' or a module:factory import path.")
        options = dict(model["options"])
        if model["backend"] == "sam2matting":
            for key in ("repository", "checkpoint"):
                options[key] = str((path.parent / options[key]).resolve())
        models.append(
            {**model, "python": str((path.parent / model["python"]).absolute()), "options": options}
        )
    if not models or len({model["id"] for model in models}) != len(models):
        raise ValueError("Specify at least one uniquely named matting model.")
    return tuple(models)
