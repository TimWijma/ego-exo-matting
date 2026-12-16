"""Integration boundaries that do not require a cluster, GPU or thesis data."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

from ego_exo_matting.artifacts import read_json
from ego_exo_matting.runs import run_session
from ego_exo_matting.settings import resolve

ROOT = Path(__file__).resolve().parents[1]


def test_profile_composition_no_silent_overrides(tmp_path, monkeypatch):
    cfg = ROOT / "configs/experiments/davis.yaml"
    monkeypatch.delenv("DATASET_ROOT", raising=False)
    with pytest.raises(ValueError, match="DATASET_ROOT"):
        resolve(cfg, "cluster")
    for key in ("DATASET_ROOT", "CHECKPOINT_ROOT", "OUTPUT_ROOT", "SCRATCH_ROOT"):
        monkeypatch.setenv(key, str(tmp_path / key))
    root, spec, scratch = resolve(cfg, "cluster", "trial")
    assert root == tmp_path / "OUTPUT_ROOT/davis_propagation/trial"
    assert scratch == tmp_path / "SCRATCH_ROOT"
    raw = spec["settings"]
    assert raw["dataset"]["root"] == str(tmp_path / "DATASET_ROOT/DAVIS")
    assert raw["model"]["checkpoint"] == str(tmp_path / "CHECKPOINT_ROOT/sam2.1_hiera_tiny.pt")
    assert raw["interpolation"] == yaml.safe_load(
        (ROOT / "configs/methods/bidirectional.yaml").read_text()
    )
    assert not root.exists()
    with pytest.raises(ValueError, match="run_id"):
        resolve(cfg, "cluster", "../escape")
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\nseed: 2\n")
    with pytest.raises(ValueError, match="Duplicate YAML"):
        resolve(bad, str(ROOT / "configs/environments/local.yaml"))
    bad.write_text("include: bad.yaml\n")
    with pytest.raises(ValueError, match="Circular include"):
        resolve(bad, str(ROOT / "configs/environments/local.yaml"))


def test_egoexo_matting_cluster_profile(tmp_path, monkeypatch):
    for key in (
        "DATASET_ROOT",
        "CHECKPOINT_ROOT",
        "OUTPUT_ROOT",
        "SCRATCH_ROOT",
        "THIRD_PARTY_ROOT",
        "MATTING_PYTHON",
    ):
        monkeypatch.setenv(key, str(tmp_path / key))
    root, spec, scratch = resolve(ROOT / "configs/experiments/egoexo_matting.yaml", "cluster")
    assert root == tmp_path / "OUTPUT_ROOT/egoexo_matting/basketball"
    assert scratch == tmp_path / "SCRATCH_ROOT"
    settings = spec["settings"]
    assert settings["dataset"]["root"] == str(tmp_path / "DATASET_ROOT/egoexo4d_raw")
    assert settings["frames"] == [30, 120]
    weights = tmp_path / "CHECKPOINT_ROOT"
    assert settings["model"]["checkpoint"] == str(weights / "sam2.1_hiera_tiny.pt")
    (model,) = settings["models"]
    assert model["python"] == str(tmp_path / "MATTING_PYTHON")
    assert model["options"]["repository"] == str(tmp_path / "THIRD_PARTY_ROOT/SAM2Matting")
    assert model["options"]["checkpoint"] == str(weights / "SAM2Matting-SAM2.1Tiny.pt")


def test_run_excludes_concurrent_writers_and_changed_weights(tmp_path):
    weights = tmp_path / "checkpoint"
    weights.write_bytes(b"first")
    spec = {
        "name": "example",
        "type": "propagation",
        "run_id": "test",
        "settings": {"model": {"checkpoint": str(weights)}},
    }
    root = tmp_path / "run"
    scratch = tmp_path / "scratch"
    with run_session(root, spec, scratch, False):
        with pytest.raises(BlockingIOError), run_session(root, spec, scratch, True):
            pytest.fail("A concurrent job acquired the lock")
        with (
            pytest.raises(BlockingIOError),
            run_session(root, spec, scratch, False, overwrite=True),
        ):
            pytest.fail("A concurrent job overwrote an active run")
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights changed"), run_session(root, spec, scratch, True):
        pytest.fail("A different checkpoint was accepted")
    assert read_json(root / "run.json")["status"] == "completed"


def test_overwrite_protects_unrelated_directories_symlinks_and_inputs(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    weights = root / "checkpoint"
    weights.write_bytes(b"model")
    spec = {
        "name": "example",
        "type": "propagation",
        "run_id": "test",
        "settings": {"model": {"checkpoint": str(weights)}},
    }
    scratch = tmp_path / "scratch"
    link = tmp_path / "link"
    link.symlink_to(root)
    with (
        pytest.raises(ValueError, match="symbolic link"),
        run_session(link, spec, scratch, False, overwrite=True),
    ):
        pytest.fail("Followed a symlink")
    with (
        pytest.raises(ValueError, match="unrelated"),
        run_session(root, spec, scratch, False, overwrite=True),
    ):
        pytest.fail("Overwrote an unrelated directory")
    (root / "config.json").write_text(json.dumps(spec))
    with (
        pytest.raises(ValueError, match="input"),
        run_session(root, spec, scratch, False, overwrite=True),
    ):
        pytest.fail("Removed a model input")
    assert weights.read_bytes() == b"model"


def test_sbatch_runs_selected_config_with_external_backend(tmp_path):
    pytest.importorskip("torch")
    module = tmp_path / "test_adapter.py"
    module.write_text("""
from contextlib import contextmanager
import numpy as np

class Backend:
    def __init__(self, checkpoint, options):
        assert checkpoint.read_bytes() == b"model"
        assert options == {"test": True}

    @contextmanager
    def open(self, video):
        yield self

    def propagate(self, *, start, end, mask):
        return {i: np.where(mask, 1, -1).astype(np.float32)
                for i in range(min(start, end), max(start, end)+1)}
""")
    (tmp_path / "weights").write_bytes(b"model")
    frames = []
    for i in range(3):
        Image.new("RGB", (16, 12)).save(tmp_path / f"{i}.png")
        Image.new("L", (16, 12), 1).save(tmp_path / f"label{i}.png")
        frames.append(
            {"id": str(i), "image": f"{i}.png", "annotation": f"label{i}.png", "timestamp": i}
        )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"sequences": {"sample": {"frames": frames}}})
    )
    _, spec, _ = resolve(ROOT / "configs/experiments/davis.yaml", "local")
    data = spec["settings"]
    data.pop("output_dir")
    data.update(
        dataset={"type": "manifest", "path": "manifest.json"},
        sequence="sample",
        object_id=1,
        anchors=[0, 2],
        model={
            "backend": "test_adapter:Backend",
            "checkpoint": "weights",
            "options": {"test": True},
        },
    )
    config = tmp_path / "experiment.yaml"
    config.write_text(
        yaml.safe_dump(
            {"name": "job", "run_id": "example", "type": "propagation", "settings": data}
        )
    )
    profile = tmp_path / "env.yaml"
    profile.write_text("outputs: output\nscratch: work\n")
    env = dict(
        os.environ,
        EEM_PYTHON=sys.executable,
        EEM_PROFILE=str(profile),
        SLURM_SUBMIT_DIR=str(ROOT),
        SLURM_ARRAY_TASK_ID="1",
        PYTHONPATH=os.pathsep.join([str(tmp_path), str(ROOT / "src")]),
    )
    subprocess.run(
        ["bash", str(ROOT / "slurm/experiment.sbatch"), "unused", str(config)],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    root = tmp_path / "output/job/example"
    state = read_json(root / "run.json")
    assert state["attempts"][0]["slurm_array_task_id"] == "1"
    assert state["status"] == "completed"
    assert read_json(root / "evaluation/summary.json")["scored_object_frames"] == 1
