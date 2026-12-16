import json
import shutil
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from ego_exo_matting import visualization
from ego_exo_matting.artifacts import sha256
from ego_exo_matting.matting.config import VideoExportConfig


@pytest.fixture
def saved_mattes(tmp_path, monkeypatch):
    frames = []
    predictions = tmp_path / "predictions"
    for arm in ("dense_gt", "sparse_propagated"):
        (predictions / "example" / arm).mkdir(parents=True)
    for index in range(3):
        rgb, alpha = tmp_path / f"rgb_{index}.png", tmp_path / f"alpha_{index}.png"
        Image.new("RGB", (32, 24), (20, 40, 100)).save(rgb)
        Image.new("L", (32, 24), 128).save(alpha)
        frames.append(
            {
                "id": f"source_{index}",
                "image": str(rgb),
                "alpha": str(alpha),
                "timestamp": index / 2,
            }
        )
        for arm, value in (("dense_gt", 0.25), ("sparse_propagated", 0.75)):
            np.savez_compressed(
                predictions / "example" / arm / f"{index:06d}.npz",
                alpha=np.full((24, 32), value, np.float32),
            )
    sequence = {
        "name": "example",
        "key": "example",
        "frames": frames,
        "shape": [24, 32],
        "covered_indices": [0, 1, 2],
        "anchors": [0, 2],
        "evaluation_indices": [1],
    }
    # Exercise panel composition and encoding with an already verified prediction index.
    config = SimpleNamespace(
        video=VideoExportConfig(),
        models=[{"id": "test"}],
        prediction_arms=("dense_gt", "sparse_propagated"),
    )
    monkeypatch.setattr(
        visualization, "saved_config", lambda root: {"type": "matting", "settings": {}}
    )
    monkeypatch.setattr(visualization, "parse_config", lambda path, settings: config)
    monkeypatch.setattr(visualization, "load_prepared", lambda cfg: {"sequences": [sequence]})

    def checked_root(root, backend, manifest, *, arms):
        assert arms == config.prediction_arms
        return predictions

    monkeypatch.setattr(visualization, "prediction_root", checked_root)
    return sequence, predictions


def test_video_options_are_explicit_and_validated():
    assert not VideoExportConfig().enabled
    with pytest.raises(ValueError, match="boolean"):
        VideoExportConfig(enabled="yes")
    with pytest.raises(ValueError, match="preset"):
        VideoExportConfig(encoder_preset="unknown")


def test_export_rejects_nonuniform_timestamps(saved_mattes, tmp_path):
    sequence, _ = saved_mattes
    sequence["frames"][2]["timestamp"] = 1.1
    with pytest.raises(ValueError, match="No resampling"):
        visualization.render(tmp_path, output_dir=tmp_path / "videos")
    assert not (tmp_path / "videos").exists()


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="Video integration check requires ffmpeg/ffprobe.",
)
def test_videos_keep_soft_alpha_alignment_and_preserve_sources(saved_mattes, tmp_path):
    _, predictions = saved_mattes
    sources = [*predictions.rglob("*.npz"), *tmp_path.glob("*.png")]
    before = {p: sha256(p) for p in sources}
    output = tmp_path / "videos"
    paths = {}
    for kind, panels in {
        "comparison": ["rgb", "gt_cutout", "dense_cutout", "cutout"],
        "alpha_comparison": ["gt_alpha", "dense_alpha", "alpha"],
    }.items():
        (paths[kind],) = visualization.render(tmp_path, output_dir=output, panels=panels)
    for kind, path in paths.items():
        stream = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames,width,height,r_frame_rate",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )["streams"][0]
        assert int(stream["nb_frames"]) == 3
        assert int(stream["width"]) == (128 if kind == "comparison" else 96)
        assert int(stream["height"]) == 76
        assert stream["r_frame_rate"] == "2/1"
    capture = cv2.VideoCapture(str(paths["alpha_comparison"]))
    try:
        ok, decoded = capture.read()
        assert ok
        # Mid-gray, quarter-opacity and three-quarter-opacity remain distinct.
        for column, expected in enumerate((128, 64, 191)):
            assert float(
                decoded[60:70, column * 32 + 8 : column * 32 + 24].mean()
            ) == pytest.approx(expected, abs=3)
    finally:
        capture.release()
    frames = json.loads(paths["alpha_comparison"].with_suffix(".json").read_text())["frames"]
    assert [f["index"] for f in frames] == [0, 1, 2]
    assert [f["id"] for f in frames] == ["source_0", "source_1", "source_2"]
    assert [f["index"] for f in frames if not f["anchor"]] == [1]
    assert {p: sha256(p) for p in sources} == before
    # A failed refresh must preserve the previous complete videos.
    previous = {p: sha256(p) for p in paths.values()}
    np.savez_compressed(
        predictions / "example/dense_gt/000001.npz", alpha=np.full((24, 32), np.nan, np.float32)
    )
    with pytest.raises(ValueError, match="Predicted alpha"):
        visualization.render(
            tmp_path, output_dir=output, panels=["gt_alpha", "dense_alpha", "alpha"], overwrite=True
        )
    assert {p: sha256(p) for p in paths.values()} == previous
