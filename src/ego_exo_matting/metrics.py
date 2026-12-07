"""Validated wrappers around the official DAVIS J and F metric functions."""

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from .datasets import ObjectMask
from .vendor.davis_metrics import db_eval_boundary, db_eval_iou


@dataclass(frozen=True)
class MaskScore:
    j: float
    f: float

    @property
    def jf(self) -> float:
        return (self.j + self.f) / 2

    def to_dict(self) -> dict[str, float]:
        return {**asdict(self), "jf": self.jf}


def score_mask(
    prediction: NDArray[np.bool_], reference: ObjectMask, *, boundary_tolerance: float
) -> MaskScore:
    if prediction.dtype != np.bool_ or reference.foreground.dtype != np.bool_:
        raise ValueError("Metric inputs must be boolean masks.")
    if prediction.ndim != 2 or prediction.shape != reference.foreground.shape:
        raise ValueError("Prediction and reference must have the same two-dimensional shape.")
    if reference.void.shape != prediction.shape or reference.void.dtype != np.bool_:
        raise ValueError("Void mask must be boolean and match the prediction shape.")
    if reference.void.all():
        raise ValueError("Cannot evaluate a frame containing only void pixels.")
    if not np.isfinite(boundary_tolerance) or boundary_tolerance <= 0:
        raise ValueError("Boundary tolerance must be finite and positive.")
    # Upstream divides by zero before assigning 1 for an empty union. Handle the
    # same defined case explicitly, preserving its result without a RuntimeWarning.
    valid_union = (prediction | reference.foreground) & ~reference.void
    j = (
        float(db_eval_iou(reference.foreground, prediction, reference.void))
        if valid_union.any()
        else 1.0
    )
    f = float(
        db_eval_boundary(
            reference.foreground, prediction, reference.void, bound_th=boundary_tolerance
        )
    )
    if not np.isfinite([j, f]).all():
        raise RuntimeError("The DAVIS metric returned a nonfinite score.")
    return MaskScore(j, f)


def mean_score(scores: list[MaskScore]) -> MaskScore:
    if not scores:
        raise ValueError("Cannot average an empty list of scores.")
    return MaskScore(
        float(np.mean([score.j for score in scores])), float(np.mean([s.f for s in scores]))
    )
