import csv
import json
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from ego_exo_matting.config import load_config
from ego_exo_matting.evaluation import evaluate_scores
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


def test_skipped_interval_requires_no_target_and_contributes_no_scores(config_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr("ego_exo_matting.experiment.build_model", CopyMaskModel)
    monkeypatch.setattr("ego_exo_matting.experiment.environment_info", lambda: {})
    for index in (0, 3):
        Image.new("L", (16, 12), 0).save(config_path.parent / f"mask_{index}.png")
    path = config_path.parent / "data.json"
    data = json.loads(path.read_text())
    del data["sequences"]["synthetic"]["frames"][1]["annotation"]
    path.write_text(json.dumps(data))
    config = load_config(config_path)
    config = replace(
        config,
        interpolation=replace(
            config.interpolation, allow_empty_anchors=True, visibility_aware=True
        ),
    )
    output = run_experiment(config)
    assert CopyMaskModel.calls == [(3, 0), (1, 0), (1, 3)]
    report = evaluate_scores(output)
    assert report["all_object_frames"] == 4
    assert report["method_frames"] == {"forward": 0, "backward": 2, "fused": 2}
    assert report["coverage"] == 0.5
    assert report["scores"]["frame_mean"]["forward"] is None
    assert report["scores"]["frame_mean"]["fused"]["jf"] == 1
    filtered = evaluate_scores(output, acceptance_threshold=0.5)
    assert filtered["method_frames"] == {"forward": 0, "backward": 0, "fused": 0}
    assert filtered["objects"][0]["intervals"][0]["reconstruction_jf"] is None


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


def test_common_cli_resumes_only_committed_intervals(config_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    from ego_exo_matting.commands import main

    base = config_path.parent
    raw = json.loads(config_path.read_text())
    raw.pop("output_dir")
    raw["artifacts"] = {"logit_storage": "none"}
    raw["model"]["checkpoint"] = "${checkpoints}/checkpoint.pt"
    spec = {"name": "example", "type": "propagation", "run_id": "test", "settings": raw}
    path = base / "config.yaml"
    path.write_text(json.dumps(spec))
    env = base / "cluster.yaml"
    env.write_text("outputs: ${OUT}\nscratch: work\ncheckpoints: .\n")
    root = base / "out/example/test"
    args = [str(path), "--env", str(env)]
    monkeypatch.setenv("OUT", str(base / "out"))
    main(["validate", *args])
    assert not root.exists()
    assert not (base / "work").exists()

    class Interrupted(CopyMaskModel):
        @contextmanager
        def open(self, video):
            if video.frames[0].id == "camera/3":
                raise RuntimeError("interrupted")
            yield self

    monkeypatch.setattr("ego_exo_matting.models.sam2.SAM2Propagator", Interrupted)
    monkeypatch.setattr("ego_exo_matting.experiment.environment_info", lambda: {})
    with pytest.raises(RuntimeError, match="interrupted"):
        main(["run", *args])
    first = root / "predictions/interval_000000_000003"
    assert (first / "checkpoint.json").is_file()
    assert not (first / "logits.npz").exists()
    capsys.readouterr()
    main(["status", str(root)])
    state = json.loads(capsys.readouterr().out)
    assert state["status"] == "failed"
    assert state["propagation"][0]["committed"] == 1
    monkeypatch.setattr("ego_exo_matting.models.sam2.SAM2Propagator", CopyMaskModel)
    main(["run", *args, "--resume"])
    assert len(CopyMaskModel.calls) == 4
    assert (root / "logs/run.log").read_text().count("Run directory") == 2
    assert json.loads((root / "run.json").read_text())["status"] == "completed"
    main(["evaluate", str(root), "--acceptance-threshold", "0.5"])
    assert (root / "evaluation/threshold_0.5.json").exists()
    main(["run", *args, "--run-id", "uninterrupted"])
    for filename in ("summary.json", "frame_scores.csv"):
        saved = root / "predictions" / filename
        assert (
            saved.read_bytes()
            == (root.parent / "uninterrupted/predictions" / filename).read_bytes()
        )
    with pytest.raises(FileExistsError):
        main(["run", *args])
    raw["seed"] += 1
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="configuration changed"):
        main(["run", *args, "--resume"])
    raw["seed"] -= 1
    path.write_text(json.dumps(spec))
    (first / "masks/000001.png").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed interval"):
        main(["run", *args, "--resume"])


def test_common_cli_overwrite_starts_fresh(config_path, monkeypatch):
    pytest.importorskip("torch")
    from ego_exo_matting.commands import main

    raw = json.loads(config_path.read_text())
    raw.pop("output_dir")
    spec = {"name": "example", "type": "propagation", "run_id": "test", "settings": raw}
    config_path.write_text(json.dumps(spec))
    env = config_path.parent / "local.yaml"
    env.write_text("outputs: out\nscratch: tmp\n")
    root = config_path.parent / "out/example/test"
    monkeypatch.setattr("ego_exo_matting.models.sam2.SAM2Propagator", CopyMaskModel)
    monkeypatch.setattr("ego_exo_matting.experiment.environment_info", lambda: {})
    args = ["run", str(config_path), "--env", str(env), "--overwrite"]
    main(args)
    stale = root / "visualizations/old.mp4"
    stale.write_bytes(b"old")
    old_lock = (root / ".lock").stat().st_ino
    raw["seed"] += 1
    config_path.write_text(json.dumps(spec))
    with pytest.raises(SystemExit) as exc:
        main([*args, "--resume"])
    assert exc.value.code == 2
    main([*args, "--dry-run"])
    assert stale.read_bytes() == b"old"
    assert json.loads((root / "config.json").read_text())["settings"]["seed"] == 0
    main(args)
    assert not stale.exists()
    assert (root / ".lock").stat().st_ino == old_lock
    assert json.loads((root / "config.json").read_text())["settings"]["seed"] == 1
    state = json.loads((root / "run.json").read_text())
    assert state["status"] == "completed" and len(state["attempts"]) == 1
    assert state["attempts"][0]["overwrite"] is True
    assert (root / "logs/run.log").read_text().count("Run directory") == 1
    assert (root / "evaluation/summary.json").is_file()


def test_common_render_reads_saved_run_only(config_path, monkeypatch):
    import shutil
    import subprocess

    pytest.importorskip("torch")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Video integration check requires FFmpeg")
    from ego_exo_matting.commands import main

    raw = json.loads(config_path.read_text())
    raw.pop("output_dir")
    spec = {"name": "example", "type": "propagation", "run_id": "test", "settings": raw}
    config_path.write_text(json.dumps(spec))
    env = config_path.parent / "local.yaml"
    env.write_text("outputs: out\nscratch: tmp\n")
    root = config_path.parent / "out/example/test"
    monkeypatch.setattr("ego_exo_matting.models.sam2.SAM2Propagator", CopyMaskModel)
    monkeypatch.setattr("ego_exo_matting.experiment.environment_info", lambda: {})
    main(["run", str(config_path), "--env", str(env)])
    config_path.unlink()
    (config_path.parent / "checkpoint.pt").unlink()
    args = ["render", str(root), "--sequence", "synthetic", "--panels", "rgb", "gt_mask", "mask"]
    main(args)
    mp4 = next(root.glob("visualizations/**/*.mp4"))
    info = json.loads(mp4.with_suffix(".json").read_text())
    assert [f["id"] for f in info["frames"]] == [f"camera/{i}" for i in range(7)]
    assert (
        int(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames",
                    "-of",
                    "csv=p=0",
                    str(mp4),
                ]
            )
        )
        == 7
    )
    with pytest.raises(FileExistsError):
        main(args)
    with pytest.raises(ValueError, match="No matching"):
        main(["render", str(root), "--object", "7"])
