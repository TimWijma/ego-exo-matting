import numpy as np
import pytest

from ego_exo_matting.datasets import ObjectMask
from ego_exo_matting.metrics import score_mask
from ego_exo_matting.vendor.davis_metrics import db_eval_boundary, db_eval_iou


def test_scores_match_official_metrics_with_void_pixels():
    truth = np.zeros((48, 64), bool)
    truth[10:30, 20:40] = True
    prediction = np.roll(truth, 3, axis=1)
    void = np.zeros_like(truth)
    void[:, 39:] = True
    actual = score_mask(prediction, ObjectMask(truth, void), boundary_tolerance=0.008)
    assert actual.j == db_eval_iou(truth, prediction, void)
    assert actual.f == db_eval_boundary(truth, prediction, void, bound_th=0.008)
    assert 0 < actual.j < 1 and 0 < actual.f < 1


def test_empty_masks_have_official_perfect_score_without_warnings():
    empty = np.zeros((12, 16), bool)
    with np.errstate(divide="raise", invalid="raise"):
        score = score_mask(empty, ObjectMask(empty, empty), boundary_tolerance=0.008)
    assert score.j == score.f == score.jf == 1


def test_all_void_is_not_reported_as_perfect():
    empty = np.zeros((12, 16), bool)
    with pytest.raises(ValueError, match="only void"):
        score_mask(empty, ObjectMask(empty, ~empty), boundary_tolerance=0.008)
