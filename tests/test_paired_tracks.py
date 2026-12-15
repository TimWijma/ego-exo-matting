"""Sparse synchronized object selection and per-object execution."""

import json
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ego_exo_matting.artifacts import read_json, write_json
from ego_exo_matting.commands import main
from ego_exo_matting.egoexo import selection_plan
from ego_exo_matting.runs import status

pytest.importorskip("ijson")


def track(*visible):
    return {"annotated_frames": [0, 3, 6], "annotation": {str(i): {"mask": i} for i in visible}}


@pytest.fixture
def settings(tmp_path):
    cameras = {"gp01": True, "gp02": False, "gp03": False, "gp04": True}
    takes = []
    for name in ("tea", "coffee", "plate"):
        takes.append(
            {
                "take_uid": name + "-uid",
                "take_name": name,
                "root_dir": name,
                "capture": {"cameras": [{"cam_id": k, "is_ego": v} for k, v in cameras.items()]},
                "frame_aligned_videos": {k: {"0": {"relative_path": f"{k}.mp4"}} for k in cameras},
            }
        )
    write_json(tmp_path / "takes.json", takes)
    objects = {
        "mug/0": {"gp01": track(0, 3), "gp02": track(3), "gp03": track(0, 6)},
        "spoon": {"gp01": track(3), "gp02": track(3, 6)},
        "only_ego": {"gp01": track(3), "gp04": track(3)},
        "no_mask": {"gp01": track(), "gp02": track(3)},
        "different_times": {"gp01": track(0), "gp02": track(3, 6)},
        "knife_0": {"gp01": track(0)},
        "knife_1": {"gp02": track(0)},
    }
    write_json(
        tmp_path / "annotations.json",
        {
            "annotations": {
                "tea-uid": {"take_name": "tea", "object_masks": objects},
                "coffee-uid": {"take_name": "coffee", "object_masks": {"mug/0": objects["mug/0"]}},
                "plate-uid": {
                    "take_name": "plate",
                    "object_masks": {"plate": objects["different_times"]},
                },
                "missing": {"take_name": "missing", "object_masks": objects},
            }
        },
    )
    return {
        "dataset": {
            "type": "egoexo",
            "root": str(tmp_path),
            "annotations": str(tmp_path / "annotations.json"),
        },
        "selection": {"strategy": "explicit", "takes": ["tea"]},
    }


def test_shared_frame_required_for_each_exact_track_and_pair(settings):
    item = selection_plan(settings)["takes"][0]
    mug, spoon = item["objects"]
    assert mug["object"] == "mug/0"
    assert mug["cameras"] == ["gp01", "gp02", "gp03"]
    assert mug["pairs"] == [
        {"ego": "gp01", "exo": "gp02", "shared_frames": [3]},
        {"ego": "gp01", "exo": "gp03", "shared_frames": [0]},
    ]
    assert spoon["object"] == "spoon"
    limited = selection_plan({**settings, "frames": [3, 6]})["takes"][0]
    assert limited["objects"][0]["cameras"] == ["gp01", "gp02"]
    settings["selection"]["takes"] = ["plate-uid"]
    with pytest.raises(ValueError, match="synchronized"):
        selection_plan(settings)


def test_sampling_is_over_eligible_takes_before_video_staging(settings, capsys):
    settings["selection"] = {"strategy": "all"}
    result = selection_plan(settings)
    assert result["eligible_count"] == 2
    assert result["missing_metadata"] == [{"take_name": "missing", "take_uid": "missing"}]
    assert "missing from takes.json" in capsys.readouterr().err
    settings["selection"] = {"strategy": "random", "count": 1, "seed": 11}
    chosen = selection_plan(settings)
    assert chosen == selection_plan(settings)
    assert len(chosen["takes"]) == 1
    assert chosen["takes"][0]["take_name"] in {"tea", "coffee"}
    settings["selection"]["count"] = 3
    with pytest.raises(ValueError, match="Only 2 eligible"):
        selection_plan(settings)


def test_shared_tracks_run_once_per_camera_with_sparse_anchors(settings, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from ego_exo_matting.datasets.manifest import ManifestDataset

    weights = tmp_path / "weights"
    weights.write_bytes(b"test")
    settings.update(
        model=dict(
            config="test",
            checkpoint=str(weights),
            device="cpu",
            precision="float32",
            postprocessing=False,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        ),
        interpolation=dict(
            logit_threshold=0,
            reconstruct=False,
            acceptance_threshold=None,
            boundary_tolerance=0.008,
            allow_empty_anchors=True,
        ),
        seed=0,
        artifacts={"logit_storage": "none"},
    )
    path = tmp_path / "config.yaml"
    write_json(path, {"type": "egoexo", "name": "paired", "run_id": "test", "settings": settings})
    env = tmp_path / "env.yaml"
    env.write_text("outputs: out\nscratch: work\n")
    args = [str(path), "--env", str(env)]
    root = tmp_path / "out/paired/test"
    main(["validate", *args, "--metadata-only"])
    assert not root.exists()
    with pytest.raises(FileNotFoundError, match="Stage"):
        main(["run", *args])
    (tmp_path / "tea").mkdir()
    for cam in ("gp01", "gp02", "gp03"):
        (tmp_path / "tea" / f"{cam}.mp4").touch()
    calls = []

    def extract(directory, sequence, video, anchors, visible):
        assert anchors == [0, 3, 6]
        frames = []
        for i in range(7):
            item = {"id": str(i), "timestamp": i / 3, "image": f"{i}.png"}
            Image.new("RGB", (24, 16)).save(directory / item["image"])
            if i in anchors:
                item["annotation"] = f"label{i}.png"
                Image.new("L", (24, 16), int(i in visible)).save(directory / item["annotation"])
            frames.append(item)
        manifest = directory / "manifest.json"
        write_json(manifest, {"sequences": {sequence: {"frames": frames}}})
        assert set(ManifestDataset(manifest).load_sequence(sequence).annotation_paths) == set(
            anchors
        )
        return manifest

    class Model:
        @contextmanager
        def open(self, video):
            calls.append(video.name)
            yield self

        def propagate(self, *, start, end, mask):
            return {i: np.where(mask, 1, -1).astype(np.float32) for i in range(4)}

    monkeypatch.setattr("ego_exo_matting.egoexo.extract_manifest", extract)
    monkeypatch.setattr("ego_exo_matting.experiment.build_model", lambda cfg: Model())
    monkeypatch.setattr("ego_exo_matting.experiment.environment_info", lambda: {})
    main(["run", *args, "--resume"])
    assert len(calls) == 10
    assert len(status(root)["propagation"]) == 5
    assert len(list(root.glob("predictions/*/mug%2F0/*/source.json"))) == 3
    main(["run", *args, "--resume"])
    assert len(calls) == 10
    if shutil.which("ffmpeg"):
        main(["render", str(root), "--object", "mug/0", "--camera", "gp01", "--panels", "mask"])
        assert len(list(root.glob("visualizations/**/*.mp4"))) == 1
    annotations = Path(settings["dataset"]["annotations"])
    data = read_json(annotations)
    del data["annotations"]["tea-uid"]["object_masks"]["spoon"]
    annotations.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="selection changed"):
        main(["run", *args, "--resume"])
