"""Bidirectional propagation, timestamp-weighted fusion and midpoint reconstruction."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .datasets import ObjectMask, Video
from .metrics import MaskScore, mean_score, score_mask
from .models import PropagationModel


@dataclass(frozen=True)
class InterpolationConfig:
    logit_threshold: float
    reconstruct: bool
    acceptance_threshold: float | None
    boundary_tolerance: float
    allow_empty_anchors: bool = False
    anchor_void_policy: str = "error"
    visibility_aware: bool = False

    def __post_init__(self) -> None:
        if type(self.visibility_aware) is not bool:
            raise ValueError("visibility_aware must be a boolean.")
        if type(self.reconstruct) is not bool:
            raise ValueError("reconstruct must be a boolean.")
        if type(self.allow_empty_anchors) is not bool:
            raise ValueError("allow_empty_anchors must be a boolean.")
        if self.anchor_void_policy not in ("error", "background"):
            raise ValueError("anchor_void_policy must be 'error' or 'background'.")
        if not np.isfinite(self.logit_threshold):
            raise ValueError("Logit threshold must be finite.")
        if not np.isfinite(self.boundary_tolerance) or self.boundary_tolerance <= 0:
            raise ValueError("Boundary tolerance must be finite and positive.")
        if self.acceptance_threshold is not None:
            if not self.reconstruct:
                raise ValueError("Acceptance filtering requires midpoint reconstruction.")
            if (
                not np.isfinite(self.acceptance_threshold)
                or not 0 <= self.acceptance_threshold <= 1
            ):
                raise ValueError(
                    "Acceptance threshold must be in [0, 1], or null for no filtering."
                )


@dataclass(frozen=True)
class Reconstruction:
    midpoint: int
    left_mask: NDArray[np.bool_]
    right_mask: NDArray[np.bool_]
    left_score: MaskScore
    right_score: MaskScore

    @property
    def score(self) -> MaskScore:
        return mean_score([self.left_score, self.right_score])


@dataclass(frozen=True)
class InterpolationResult:
    forward_logits: NDArray[np.float32] | None
    backward_logits: NDArray[np.float32] | None
    fused_logits: NDArray[np.float32] | None
    masks: NDArray[np.bool_]
    reconstruction: Reconstruction | None
    accepted: bool | None  # None means filtering was not configured.

    @property
    def strategy(self) -> str:
        if self.forward_logits is None:
            return "skipped" if self.backward_logits is None else "backward"
        return "forward" if self.backward_logits is None else "fused"


def _stack_logits(
    predictions: dict[int, NDArray[np.float32]], indices: range | list[int], shape: tuple[int, int]
) -> NDArray[np.float32]:
    if set(predictions) != set(indices):
        raise RuntimeError(
            "Propagation backend did not return exactly the requested frame indices."
        )
    logits = np.stack([predictions[index] for index in indices]).astype(np.float32)
    if logits.shape != (len(indices), *shape) or not np.isfinite(logits).all():
        raise RuntimeError("Propagation backend returned invalid logit shapes or nonfinite values.")
    return logits


def fuse_logits(video, forward, backward, indices):
    """Timestamp weighting on the original timeline, including for sparse outputs."""
    if forward is None or backward is None:
        return forward if forward is not None else backward
    first, last = video.frames[0].timestamp, video.frames[-1].timestamp
    timestamps = np.asarray([video.frames[i].timestamp for i in indices], dtype=np.float64)
    weight = ((timestamps - first) / (last - first)).astype(np.float32)[:, None, None]
    return (1 - weight) * forward + weight * backward


def selected_logits(session, start, end, mask, indices, *, on_intermediate=None):
    """Retain only requested outputs. Tracking still visits every intervening frame."""
    kwargs = dict(start=start, end=end, mask=mask.copy())
    if hasattr(session, "propagate_selected"):
        if on_intermediate is not None:
            kwargs["on_intermediate"] = on_intermediate
        predictions = session.propagate_selected(**kwargs, retain=set(indices))
    else:
        predictions = session.propagate(**kwargs)
        if set(predictions) != set(range(min(start, end), max(start, end) + 1)):
            raise RuntimeError("Incomplete propagation pass.")
        if on_intermediate is not None:
            for index, logits in predictions.items():
                if index not in indices:
                    on_intermediate(index, logits)
        predictions = {i: predictions[i] for i in indices}
    return _stack_logits(predictions, indices, mask.shape)


def reconstruct_endpoints(session, count, midpoint, mask, left, right, config):
    def predict(end):
        logits = selected_logits(session, midpoint, end, mask, [end])
        return logits[0] > config.logit_threshold

    a, b = predict(0), predict(count - 1)
    return Reconstruction(
        midpoint,
        a,
        b,
        score_mask(a, left, boundary_tolerance=config.boundary_tolerance),
        score_mask(b, right, boundary_tolerance=config.boundary_tolerance),
    )


def interpolate_interval(
    video: Video,
    left: ObjectMask,
    right: ObjectMask,
    model: PropagationModel,
    config: InterpolationConfig,
) -> InterpolationResult:
    """Only RGB and the two anchor masks enter inference; withheld labels are unavailable.

    Both anchors seed tracking by default. Visibility-aware mode omits empty seeds.
    The midpoint is the lower central frame by index.
    Endpoint foreground is preserved, with void pixels set to background only
    under the configured prompting policy. Void remains excluded from scoring.
    """
    count = len(video.frames)
    if count < 3:
        raise ValueError("An interpolation interval needs at least one intermediate frame.")
    shape = video.shape
    seeds = []
    for anchor in (left, right):
        if anchor.foreground.shape != shape or anchor.foreground.dtype != np.bool_:
            raise ValueError("Anchor masks must be boolean and match the RGB resolution.")
        if anchor.void.shape != shape or anchor.void.dtype != np.bool_:
            raise ValueError("Anchor void masks must be boolean and match the RGB resolution.")
        if anchor.void.any() and config.anchor_void_policy == "error":
            raise ValueError("Void pixels in anchors require an explicit prompting policy.")
        foreground = anchor.foreground & ~anchor.void
        if not foreground.any() and not config.allow_empty_anchors:
            raise ValueError("Empty anchors require allow_empty_anchors=true.")
        seeds.append(foreground)
    left_seed, right_seed = seeds

    left_visible = not config.visibility_aware or left_seed.any()
    right_visible = not config.visibility_aware or right_seed.any()
    if not left_visible and not right_visible:
        masks = np.zeros((count, *shape), dtype=bool)
        accepted = None if config.acceptance_threshold is None else False
        return InterpolationResult(None, None, None, masks, None, accepted)

    with model.open(video) as session:
        forward = backward = None
        if left_visible:
            forward = _stack_logits(
                session.propagate(start=0, end=count - 1, mask=left_seed.copy()),
                range(count),
                shape,
            )
        if right_visible:
            backward = _stack_logits(
                session.propagate(start=count - 1, end=0, mask=right_seed.copy()),
                range(count),
                shape,
            )
        fused = fuse_logits(video, forward, backward, range(count))

        masks = fused > config.logit_threshold
        masks[0] = left_seed
        masks[-1] = right_seed

        reconstruction = None
        accepted = None
        if config.reconstruct:
            midpoint = (count - 1) // 2
            reconstruction = reconstruct_endpoints(
                session, count, midpoint, masks[midpoint], left, right, config
            )
            if config.acceptance_threshold is not None:
                accepted = reconstruction.score.jf > config.acceptance_threshold
    return InterpolationResult(forward, backward, fused, masks, reconstruction, accepted)
