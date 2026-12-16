"""Numerical checks independent of model inference."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from ego_exo_matting.matting.config import MaskStudy
from ego_exo_matting.matting.imperfections import variants

STUDY = MaskStudy([0.95, 0.85, 0.70], [0.95, 0.85, 0.70], [0.05, 0.15, 0.30], "euclidean", "nested")


@pytest.mark.parametrize("radii", ["euclidean", "integer"])
def test_morphology_matches_exhaustive_disks(radii):
    # Include image edges and a hole. Compare against direct disk kernels with
    # zero padding, independently of the distance-transform implementation.
    study = replace(STUDY, radii=radii, cutout_fraction=[])
    mask = np.zeros((15, 19), bool)
    mask[:12, 4:] = True
    mask[4:6, 8:11] = False
    y, x = np.mgrid[-25:26, -25:26]
    squared = x * x + y * y
    disks = np.unique(squared) if radii == "euclidean" else np.arange(26) ** 2
    for name, result, params in variants(mask, study, 0, "clip", "frame"):
        operation = cv2.dilate if name.startswith("dilation") else cv2.erode
        errors = []
        for distance in disks:
            expected = operation(
                mask.astype(np.uint8),
                (squared <= distance).astype(np.uint8),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            ).astype(bool)
            iou = (expected & mask).sum() / (expected | mask).sum()
            errors.append(abs(iou - params["target_iou"]))
            if distance == round(params["radius_px"] ** 2):
                np.testing.assert_array_equal(result, expected)
        assert params["radius_px"] == pytest.approx(np.sqrt(disks[np.argmin(errors)]))


def test_unattainable_target_and_tie():
    study = replace(STUDY, dilation_iou=[0.7], erosion_iou=[0.5], cutout_fraction=[])
    mask = np.ones((1, 3), bool)
    for _, result, params in variants(mask, study, 0, "clip", "frame"):
        assert params["radius_px"] == 0
        np.testing.assert_array_equal(result, mask)


@pytest.mark.parametrize("sampling", ["nested", "independent"])
def test_cutout_is_connected_reproducible_and_order_independent(sampling):
    mask = np.zeros((22, 24), bool)
    mask[1:21, 2:19] = True
    mask[5:15, 6:10] = False
    mask[21, 23] = True
    source = mask.copy()
    study = replace(STUDY, dilation_iou=[], erosion_iou=[], cutout_sampling=sampling)

    def sample(config, seed):
        return {k: (m, info) for k, m, info in variants(mask, config, seed, "a/b", "001")}

    first = sample(study, 78)
    again = sample(replace(study, cutout_fraction=study.cutout_fraction[::-1]), 78)
    other = sample(study, 79)
    previous = np.zeros_like(mask)
    for name, (result, info) in first.items():
        np.testing.assert_array_equal(result, again[name][0])
        assert info == again[name][1]
        assert info["seed_sha256"] != other[name][1]["seed_sha256"]
        assert not (result & ~mask).any()
        removed = mask & ~result
        assert removed.sum() == info["removed_pixels"] == round(301 * info["target_fraction"])
        assert cv2.connectedComponents(removed.astype(np.uint8), connectivity=4)[0] == 2
        if sampling == "nested":
            assert not (previous & ~removed).any()
        previous = removed
    np.testing.assert_array_equal(mask, source)


def test_infeasible_cutout_and_bad_settings_fail_explicitly():
    for mask, match in [(np.eye(20, dtype=bool), "component"), (np.zeros((2, 2), bool), "zero")]:
        with pytest.raises(ValueError, match=match):
            list(variants(mask, STUDY, 0, "seq", "frame"))
    for levels in ([0], [1], [float("nan")], [0.95, 0.95], "0.95"):
        with pytest.raises(ValueError, match="unique targets"):
            replace(STUDY, dilation_iou=levels)
