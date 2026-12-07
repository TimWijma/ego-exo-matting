import csv
import json
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from ego_exo_matting.config import load_config
from ego_exo_matting.experiment import prepare, run_experiment


@pytest.fixture
def config_path(tmp_path):
    frames = []
    foreground = np.zeros((12, 16), bool)
    foreground[3:9, 4:12] = True
    for index in range(7):
        Image.new("RGB", (16, 12), "gray").save(tmp_path / f"image_{index}.png")
        Image.fromarray(foreground.astype(np.uint8) * 2).save(tmp_path / f"mask_{index}.png")
        frames.append(
            {
                "id": f"camera/{index}",
                "image": f"image_{index}.png",
                "annotation": f"mask_{index}.png",
                "timestamp": index / 3,
            }
        )
    (tmp_path / "data.json").write_text(
        json.dumps({"sequences": {"synthetic": {"frames": frames}}})
    )
    (tmp_path / "checkpoint.pt").write_bytes(b"not a real checkpoint; unit test backend only")
    path = tmp_path / "experiment.json"
    path.write_text(
        json.dumps(
            {
                "dataset": {"type": "manifest", "path": "data.json"},
                "sequence": "synthetic",
                "object_id": 2,
                "anchors": [0, 3, 6],
                "model": {
                    "config": "unused-by-test-backend",
                    "checkpoint": "checkpoint.pt",
                    "device": "cpu",
                    "precision": "float32",
                    "postprocessing": False,
                    "offload_video_to_cpu": True,
                    "offload_state_to_cpu": True,
                },
                "interpolation": {
                    "logit_threshold": 0,
                    "reconstruct": True,
                    "acceptance_threshold": None,
                    "boundary_tolerance": 0.008,
                },
                "evaluate": True,
                "seed": 0,
                "output_dir": "results",
            }
        )
    )
    return path


class CopyMaskModel:
    calls = []

    def __init__(self, config):
        self.calls.clear()

    @contextmanager
    def open(self, video):
        # Backends receive RGB only, even when the dataset has dense annotations.
        assert not hasattr(video, "annotation_paths")
        yield self

    def propagate(self, *, start, end, mask):
        self.calls.append((start, end))
        return {
            index: np.where(mask, 2.0, -2.0).astype(np.float32)
            for index in range(min(start, end), max(start, end) + 1)
        }


def test_runner_saves_auditable_outputs_and_excludes_all_anchors(config_path, monkeypatch):
    pytest.importorskip("torch")
    import ego_exo_matting.experiment as experiment
    import ego_exo_matting.models.sam2 as sam2

    monkeypatch.setattr(sam2, "SAM2Propagator", CopyMaskModel)
    monkeypatch.setattr(experiment, "environment_info", lambda: {"backend": "unit-test-only"})
    config = load_config(config_path)
    original_label = (config_path.parent / "mask_0.png").read_bytes()
    output = run_experiment(config)
    with (output / "frame_scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 * 3
    assert {int(row["frame_index"]) for row in rows} == {1, 2, 4, 5}
    assert {row["frame_id"] for row in rows} == {"camera/1", "camera/2", "camera/4", "camera/5"}
    assert {float(row["jf"]) for row in rows} == {1.0}
    assert len(CopyMaskModel.calls) == 8
    assert json.loads((output / "run.json").read_text())["status"] == "completed"
    assert json.loads((output / "summary.json").read_text())["coverage"] == 1
    timings = json.loads((output / "timings.json").read_text())
    assert len(timings["intervals"]) == 2
    assert timings["total_seconds"] > 0
    for interval_times in timings["intervals"]:
        for phase in ("propagation_seconds", "artifacts_seconds", "evaluation_seconds"):
            assert interval_times[phase] >= 0
    interval = output / "interval_000000_000003"
    assert len(list((interval / "masks").glob("*.png"))) == 4
    assert (interval / "preview.jpg").is_file()
    with np.load(interval / "logits.npz") as logits:
        assert logits["fused"].shape == (4, 12, 16)
    assert (config_path.parent / "mask_0.png").read_bytes() == original_label
    with pytest.raises(FileExistsError):
        run_experiment(config)


def test_missing_evaluation_labels_fail_but_sparse_generation_is_allowed(config_path):
    data_path = config_path.parent / "data.json"
    data = json.loads(data_path.read_text())
    data["sequences"]["synthetic"]["frames"][1].pop("annotation")
    data_path.write_text(json.dumps(data))
    config = load_config(config_path)
    with pytest.raises(ValueError, match="annotations are missing"):
        prepare(config)
    _, anchors, _ = prepare(replace(config, evaluate=False))
    assert anchors == (0, 3, 6)


def test_stride_does_not_add_a_shorter_tail_anchor(config_path):
    config = replace(load_config(config_path), anchors=None, anchor_stride=3)
    assert config.anchor_indices(9) == (0, 3, 6)
    assert config.anchor_indices(10) == (0, 3, 6, 9)


def test_rejected_intervals_remain_auditable_and_have_zero_coverage(config_path, monkeypatch):
    pytest.importorskip("torch")
    import ego_exo_matting.experiment as experiment
    import ego_exo_matting.models.sam2 as sam2

    monkeypatch.setattr(sam2, "SAM2Propagator", CopyMaskModel)
    monkeypatch.setattr(experiment, "environment_info", lambda: {})
    config = load_config(config_path)
    config = replace(config, interpolation=replace(config.interpolation, acceptance_threshold=1.0))
    output = run_experiment(config)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["coverage"] == 0
    assert summary["metrics"]["fused"]["retained_frames"] is None
    assert (output / "interval_000000_000003/masks/000001.png").is_file()
