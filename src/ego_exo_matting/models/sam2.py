"""Thin adapter over the official SAM 2 video predictor, imported only when needed."""

import warnings
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ego_exo_matting.datasets import Video

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, eq=False)
class RGBFrame:
    id: str
    timestamp: float
    shape: tuple[int, int]
    image: "Tensor"


@dataclass(frozen=True)
class RGBClip:
    source: Path
    frames: tuple[RGBFrame, ...]
    cache_frames: int

    @property
    def shape(self):
        return self.frames[0].shape


# Match the pinned SAM 2 PNG/JPEG loader's float32 normalization on CPU.
_rgb_values = (np.arange(256) / 255.0).astype(np.float32)
_RGB_NORMALIZED = (
    _rgb_values - np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None]
) / np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None]


def prepare_rgb(rgb, image_size):
    import torch

    resized = np.asarray(
        Image.fromarray(np.ascontiguousarray(rgb)).resize((image_size, image_size))
    )
    return torch.from_numpy(
        np.stack([_RGB_NORMALIZED[channel, resized[..., channel]] for channel in range(3)])
    )


@dataclass(frozen=True)
class SAM2Config:
    config: str  # Hydra config name within the installed SAM 2 package.
    checkpoint: Path
    device: str
    precision: str
    postprocessing: bool
    offload_video_to_cpu: bool
    offload_state_to_cpu: bool
    cache_image_features: bool = False

    def __post_init__(self) -> None:
        if self.precision not in {"float32", "bfloat16"}:
            raise ValueError("SAM 2 precision must be 'float32' or 'bfloat16'.")
        for flag in (
            self.postprocessing,
            self.offload_video_to_cpu,
            self.offload_state_to_cpu,
            self.cache_image_features,
        ):
            if type(flag) is not bool:
                raise ValueError(
                    "SAM 2 postprocessing, offloading, and cache flags must be booleans."
                )


class SAM2Propagator:
    def __init__(self, config: SAM2Config):
        import torch
        from sam2.build_sam import build_sam2_video_predictor

        self.config = config
        self.device = torch.device(config.device)
        if self.device.type not in {"cuda", "cpu"}:
            raise ValueError("Supported devices are cpu and cuda[:index].")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; no CPU fallback is applied.")
        if config.precision == "bfloat16" and (
            self.device.type != "cuda" or not torch.cuda.is_bf16_supported()
        ):
            raise ValueError("bfloat16 requires a CUDA device supporting bfloat16.")
        if not config.checkpoint.is_file():
            raise FileNotFoundError(config.checkpoint)
        if config.postprocessing:
            if self.device.type != "cuda":
                raise ValueError("Official hole-filling postprocessing requires CUDA.")
            # Upstream otherwise catches a missing extension and silently skips hole filling.
            from sam2 import _C  # noqa: F401

        overrides = []
        if config.cache_image_features:
            overrides.append(
                "++model._target_="
                "ego_exo_matting.models.sam2_cached.FeatureCachedSAM2VideoPredictor"
            )
        self.predictor = build_sam2_video_predictor(
            config.config,
            str(config.checkpoint),
            device=str(self.device),
            apply_postprocessing=config.postprocessing,
            hydra_overrides_extra=overrides,
        )

    def prepare_rgb(self, rgb):
        return prepare_rgb(rgb, self.predictor.image_size)

    @contextmanager
    def open(self, video: Video | RGBClip) -> Iterator["_SAM2Session"]:
        import torch

        shape = video.shape
        with ExitStack() as stack:
            if isinstance(video, RGBClip):
                timestamps = [frame.timestamp for frame in video.frames]
                if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
                    raise ValueError("RGB clip timestamps must be finite and strictly increasing.")
                if any(frame.shape != shape for frame in video.frames):
                    raise ValueError("All frames in a propagation clip must share a resolution.")
                if getattr(self, "_rgb_source", None) != video.source:
                    self._rgb_source = video.source
                    self._rgb_features = OrderedDict()
            else:
                # The official loader expects numeric JPEG names and reads PNG by content.
                directory = stack.enter_context(TemporaryDirectory(prefix="ego_exo_sam2_"))
                for index, frame in enumerate(video.frames):
                    with Image.open(frame.image_path) as image:
                        if (image.height, image.width) != shape:
                            raise ValueError(
                                "All frames in a propagation clip must share a resolution."
                            )
                    (Path(directory) / f"{index:08d}.jpg").symlink_to(frame.image_path.resolve())
            precision_context = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.config.precision == "bfloat16"
                else nullcontext()
            )
            with warnings.catch_warnings(), torch.inference_mode(), precision_context:
                if self.config.postprocessing:
                    warnings.filterwarnings(
                        "error",
                        message=r"(?s).*Skipping the post-processing step due to the error above.*",
                        category=UserWarning,
                    )
                if isinstance(video, RGBClip):
                    state = self.predictor.init_rgb_state(
                        video, self.config.offload_state_to_cpu, self._rgb_features
                    )
                else:
                    state = self.predictor.init_state(
                        video_path=directory,
                        offload_video_to_cpu=self.config.offload_video_to_cpu,
                        offload_state_to_cpu=self.config.offload_state_to_cpu,
                    )
                try:
                    yield _SAM2Session(self.predictor, state, shape)
                finally:
                    self.predictor.reset_state(state)
                    state.get("cached_features", {}).clear()


class _SAM2Session:
    def __init__(self, predictor, state: dict, shape: tuple[int, int]):
        self.predictor = predictor
        self.state = state
        self.shape = shape

    def propagate(
        self, *, start: int, end: int, mask: NDArray[np.bool_]
    ) -> dict[int, NDArray[np.float32]]:
        return self.propagate_selected(start=start, end=end, mask=mask, retain=None)

    def propagate_selected(self, *, start, end, mask, retain, on_intermediate=None):
        if not 0 <= start < self.state["num_frames"] or not 0 <= end < self.state["num_frames"]:
            raise ValueError("Propagation indices are outside the clip.")
        if mask.shape != self.shape or mask.dtype != np.bool_:
            raise ValueError("A seed must be a boolean mask at the original frame resolution.")
        self.predictor.reset_state(self.state)
        self.predictor.add_new_mask(self.state, frame_idx=start, obj_id=1, mask=mask)
        results = {}
        visited = set()
        for frame_index, object_ids, logits in self.predictor.propagate_in_video(
            self.state,
            start_frame_idx=start,
            max_frame_num_to_track=abs(end - start),
            reverse=end < start,
        ):
            if list(object_ids) != [1]:
                raise RuntimeError(f"Unexpected SAM 2 object IDs: {object_ids}.")
            visited.add(frame_index)
            if retain is not None and frame_index not in retain:
                if on_intermediate is not None:
                    on_intermediate(frame_index, logits[0, 0].float().cpu().numpy())
                continue
            results[frame_index] = logits[0, 0].float().cpu().numpy().copy()
        expected = set(range(min(start, end), max(start, end) + 1))
        if visited != expected:
            raise RuntimeError(f"SAM 2 returned {sorted(visited)}, expected {sorted(expected)}.")
        return results
