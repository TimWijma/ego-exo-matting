from dataclasses import replace

import numpy as np
import pytest
from conftest import ScriptedModel

from ego_exo_matting.datasets import ObjectMask
from ego_exo_matting.interpolation import interpolate_interval


def anchor(video):
    foreground = np.zeros(video.shape, bool)
    foreground[3:9, 4:12] = True
    return ObjectMask(foreground, np.zeros(video.shape, bool))


def reconstruction_model(video):
    exact_logits = np.where(anchor(video).foreground, 2.0, -2.0).astype(np.float32)
    return ScriptedModel([2.0, -6.0, -2.0, {index: exact_logits for index in range(5)}])


def test_time_weighting_fuses_logits_before_threshold_and_preserves_anchors(
    video, interpolation_config
):
    model = ScriptedModel([2.0, -6.0])
    result = interpolate_interval(
        video,
        anchor(video),
        anchor(video),
        model,
        replace(interpolation_config, reconstruct=False),
    )
    # Timestamp fraction .1 gives .9*2 + .1*(-6) = 1.2, not index-based fusion.
    np.testing.assert_allclose(result.fused_logits[:, 0, 0], [2, 1.2, -2, -5.2, -6])
    assert result.masks[1].all()
    assert not result.masks[2].any()
    np.testing.assert_array_equal(result.masks[0], anchor(video).foreground)
    np.testing.assert_array_equal(result.masks[-1], anchor(video).foreground)
    assert result.accepted is None
    assert [(start, end) for start, end, _ in model.calls] == [(0, 4), (4, 0)]


def test_reconstruction_uses_predicted_midpoint_and_scores_both_endpoints(
    video, interpolation_config
):
    model = reconstruction_model(video)
    result = interpolate_interval(video, anchor(video), anchor(video), model, interpolation_config)
    assert [(a, b) for a, b, _ in model.calls] == [(0, 4), (4, 0), (2, 0), (2, 4)]
    assert not model.calls[2][2].any() and not model.calls[3][2].any()
    assert result.reconstruction.midpoint == 2
    assert result.reconstruction.left_score.jf == 0
    assert result.reconstruction.right_score.jf == 1
    assert result.reconstruction.score.jf == 0.5


@pytest.mark.parametrize("threshold, accepted", [(0.49, True), (0.5, False), (0.51, False)])
def test_explicit_acceptance_cutoff(video, interpolation_config, threshold, accepted):
    model = reconstruction_model(video)
    result = interpolate_interval(
        video,
        anchor(video),
        anchor(video),
        model,
        replace(interpolation_config, acceptance_threshold=threshold),
    )
    assert result.accepted is accepted


def test_void_or_absent_anchors_raise_instead_of_skipping(video, interpolation_config):
    empty = ObjectMask(np.zeros(video.shape, bool), np.zeros(video.shape, bool))
    with pytest.raises(ValueError, match="Empty anchors"):
        interpolate_interval(video, empty, anchor(video), ScriptedModel([]), interpolation_config)
    invalid = ObjectMask(np.ones(video.shape, bool), np.ones(video.shape, bool))
    with pytest.raises(ValueError, match="Void pixels"):
        interpolate_interval(
            video,
            invalid,
            anchor(video),
            ScriptedModel([]),
            replace(interpolation_config, allow_empty_anchors=True),
        )


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_only_visible_anchor_seeds_tracking_and_both_endpoints_are_reconstructed(
    video, interpolation_config, direction
):
    empty = ObjectMask(np.zeros(video.shape, bool), np.zeros(video.shape, bool))
    visible = anchor(video)
    forward = direction == "forward"
    left, right = (visible, empty) if forward else (empty, visible)
    left_logits = np.where(left.foreground, 2.0, -2.0).astype(np.float32)
    right_logits = np.where(right.foreground, 2.0, -2.0).astype(np.float32)
    model = ScriptedModel(
        [
            2.0,
            {index: left_logits for index in range(5)},
            {index: right_logits for index in range(5)},
        ]
    )
    result = interpolate_interval(
        video,
        left,
        right,
        model,
        replace(interpolation_config, allow_empty_anchors=True, visibility_aware=True),
    )
    assert result.strategy == direction
    assert [(a, b) for a, b, _ in model.calls] == [(0, 4) if forward else (4, 0), (2, 0), (2, 4)]
    np.testing.assert_array_equal(model.calls[0][2], visible.foreground)
    assert model.calls[1][2].all() and model.calls[2][2].all()
    assert result.masks[1:-1].all()
    assert (result.backward_logits if forward else result.forward_logits) is None
    assert result.fused_logits is (result.forward_logits if forward else result.backward_logits)
    np.testing.assert_array_equal(result.masks[0], left.foreground)
    np.testing.assert_array_equal(result.masks[-1], right.foreground)
    assert result.reconstruction.left_score.jf == 1
    assert result.reconstruction.right_score.jf == 1


def test_two_empty_anchors_skip_model_and_reconstruction(video, interpolation_config):
    empty = ObjectMask(np.zeros(video.shape, bool), np.zeros(video.shape, bool))
    model = ScriptedModel([])
    result = interpolate_interval(
        video,
        empty,
        empty,
        model,
        replace(interpolation_config, allow_empty_anchors=True, visibility_aware=True),
    )
    assert not hasattr(model, "video")
    assert result.strategy == "skipped"
    assert result.forward_logits is result.backward_logits is result.fused_logits is None
    assert result.masks.shape == (len(video.frames), *video.shape)
    assert not result.masks.any()
    assert result.reconstruction is None
    assert result.accepted is None


def test_void_background_policy_normalizes_only_prompts_and_preserves_scoring_void(
    video, interpolation_config
):
    foreground = np.ones(video.shape, bool)
    void = np.zeros(video.shape, bool)
    void[3:6, 4:7] = True
    reference = ObjectMask(foreground.copy(), void.copy())
    model = ScriptedModel([2.0, 2.0, 2.0, 2.0])
    result = interpolate_interval(
        video,
        reference,
        reference,
        model,
        replace(interpolation_config, anchor_void_policy="background"),
    )
    np.testing.assert_array_equal(model.calls[0][2], foreground & ~void)
    np.testing.assert_array_equal(model.calls[1][2], foreground & ~void)
    np.testing.assert_array_equal(result.masks[0], foreground & ~void)
    np.testing.assert_array_equal(result.masks[-1], foreground & ~void)
    np.testing.assert_array_equal(reference.foreground, foreground)
    np.testing.assert_array_equal(reference.void, void)
    # Predictions within void are ignored during reconstruction scoring, not penalized.
    assert result.reconstruction.left_score.jf == 1
    assert result.reconstruction.right_score.jf == 1
    assert result.masks[1].all()  # No withheld annotation is used to zero predictions.


def test_invalid_backend_output_fails(video, interpolation_config):
    class BrokenModel(ScriptedModel):
        def propagate(self, **kwargs):
            return {0: np.ones(video.shape, np.float32)}

    with pytest.raises(RuntimeError, match="exactly the requested"):
        interpolate_interval(
            video, anchor(video), anchor(video), BrokenModel([]), interpolation_config
        )


def test_filter_requires_reconstruction(interpolation_config):
    with pytest.raises(ValueError, match="requires midpoint"):
        replace(interpolation_config, reconstruct=False, acceptance_threshold=0.85)


def test_empty_anchor_policy_requires_a_boolean(interpolation_config):
    with pytest.raises(ValueError, match="allow_empty_anchors must be a boolean"):
        replace(interpolation_config, allow_empty_anchors="true")


def test_void_anchor_policy_requires_a_known_value(interpolation_config):
    with pytest.raises(ValueError, match="anchor_void_policy must be"):
        replace(interpolation_config, anchor_void_policy="ignore")
