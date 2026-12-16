import numpy as np
import pytest
from PIL import Image

from ego_exo_matting.models.sam2 import SAM2Config, SAM2Propagator, _SAM2Session


def test_sam2_resets_state_and_requests_exact_inclusive_ranges():
    torch = pytest.importorskip("torch")

    class Predictor:
        def __init__(self):
            self.events = []

        def reset_state(self, state):
            self.events.append("reset")
            state.pop("prompt", None)

        def add_new_mask(self, state, *, frame_idx, obj_id, mask):
            assert "prompt" not in state
            state["prompt"] = frame_idx
            self.events.append(("seed", frame_idx, obj_id))

        def propagate_in_video(self, state, *, start_frame_idx, max_frame_num_to_track, reverse):
            self.events.append(("track", start_frame_idx, max_frame_num_to_track, reverse))
            step = -1 if reverse else 1
            for index in range(
                start_frame_idx, start_frame_idx + step * max_frame_num_to_track + step, step
            ):
                yield index, [1], torch.ones((1, 1, 12, 16))

    predictor = Predictor()
    session = _SAM2Session(predictor, {"num_frames": 25}, (12, 16))
    mask = np.ones((12, 16), bool)
    assert set(session.propagate(start=0, end=24, mask=mask)) == set(range(25))
    assert set(session.propagate(start=24, end=0, mask=mask)) == set(range(25))
    assert set(session.propagate(start=12, end=0, mask=mask)) == set(range(13))
    assert set(session.propagate(start=12, end=24, mask=mask)) == set(range(12, 25))
    assert predictor.events.count("reset") == 4
    assert ("track", 24, 24, True) in predictor.events
    assert ("track", 12, 12, False) in predictor.events
    intermediate = []
    retained = session.propagate_selected(
        start=24,
        end=12,
        mask=mask,
        retain={12},
        on_intermediate=lambda index, logits: intermediate.append((index, logits.shape)),
    )
    assert intermediate == [(i, mask.shape) for i in range(24, 12, -1)]
    assert set(retained) == {12}
    assert predictor.events.count("reset") == 5


def test_staging_preserves_png_bytes_and_postprocessing_failure_is_fatal(video, tmp_path):
    import warnings

    torch = pytest.importorskip("torch")
    original = video.frames[0].image_path
    png_path = tmp_path / "source.png"
    with Image.open(original) as image:
        image.save(png_path)
    from dataclasses import replace

    png_video = replace(
        video, frames=(replace(video.frames[0], image_path=png_path), *video.frames[1:])
    )
    before = png_path.read_bytes()

    class Predictor:
        def init_state(self, *, video_path, **kwargs):
            from pathlib import Path

            staged = Path(video_path) / "00000000.jpg"
            assert staged.is_symlink() and staged.read_bytes() == before
            with Image.open(staged) as image:
                assert image.format == "PNG"
            return {}

        def reset_state(self, state):
            pass

    model = SAM2Propagator.__new__(SAM2Propagator)
    model.predictor = Predictor()
    model.device = torch.device("cpu")
    model.config = SAM2Config("test", tmp_path / "unused.pt", "cpu", "float32", True, True, True)
    with pytest.raises(UserWarning, match="Skipping the post-processing"):
        with model.open(png_video):
            warnings.warn(
                "kernel failed\n\nSkipping the post-processing step due to the error above."
            )
    assert png_path.read_bytes() == before


def test_rgb_features_are_reused_without_caching_tracking_outputs(monkeypatch):
    pytest.importorskip("sam2")
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    from ego_exo_matting.models.sam2_cached import FeatureCachedSAM2VideoPredictor

    encoder_calls = []

    def upstream_one_frame_cache(self, state, frame_idx, batch_size):
        if frame_idx not in state["cached_features"]:
            encoder_calls.append(frame_idx)
            state["cached_features"] = {frame_idx: (f"rgb-{frame_idx}", f"features-{frame_idx}")}
        return state["cached_features"][frame_idx]

    monkeypatch.setattr(SAM2VideoPredictor, "_get_image_feature", upstream_one_frame_cache)
    predictor = FeatureCachedSAM2VideoPredictor.__new__(FeatureCachedSAM2VideoPredictor)
    state = {"cached_features": {}, "tracking_outputs": {"prompt": "left anchor"}}
    for order in (range(5), range(4, -1, -1), range(2, -1, -1), range(2, 5)):
        state["tracking_outputs"].clear()
        for index in order:
            result = predictor._get_image_feature(state, index, 1)
            assert result == (f"rgb-{index}", f"features-{index}")
        assert state["tracking_outputs"] == {}
    assert encoder_calls == [0, 1, 2, 3, 4]
    assert set(state["cached_features"]) == set(range(5))


def test_in_memory_rgb_preprocessing_matches_pinned_loader(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("sam2")
    from sam2.utils.misc import load_video_frames_from_jpg_images

    from ego_exo_matting.models.sam2 import prepare_rgb

    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, (83, 177, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(tmp_path / "0.jpg", format="PNG")
    loaded, height, width = load_video_frames_from_jpg_images(
        str(tmp_path), image_size=64, offload_video_to_cpu=True
    )
    assert (height, width) == rgb.shape[:2]
    assert torch.equal(prepare_rgb(rgb, 64), loaded[0])
