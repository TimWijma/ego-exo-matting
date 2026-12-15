"""Check the offline comparison without requiring a downloaded DAVIS batch."""

import csv
import runpy
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
from conftest import ScriptedModel
from PIL import Image

from ego_exo_matting.artifacts import read_json, write_csv, write_json
from ego_exo_matting.datasets import AnnotatedSequence

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/davis_fusion.py"


def test_replay_visibility_and_probability(tmp_path):
    root = tmp_path / "DAVIS"
    split = root / "ImageSets/2017"
    split.mkdir(parents=True)
    (split / "val.txt").write_text("clip\n")
    rgb = root / "JPEGImages/480p/clip"
    labels = root / "Annotations/480p/clip"
    rgb.mkdir(parents=True)
    labels.mkdir(parents=True)
    anchors = [0, 3, 6, 9, 12]
    empty = [0, 3, 12]
    target = np.zeros((16, 16), dtype=np.uint8)
    target[4:12, 4:12] = 1
    for i in range(13):
        Image.new("RGB", (16, 16)).save(rgb / f"{i:05d}.jpg")
        Image.fromarray(target * int(i not in empty)).save(labels / f"{i:05d}.png")

    batch = tmp_path / "batch"
    directory = batch / "clip/object_1"
    directory.mkdir(parents=True)
    config = dict(
        dataset=dict(type="davis", split="val", resolution="480p", fps=24),
        sequence="all",
        evaluate=True,
        interpolation=dict(logit_threshold=0, boundary_tolerance=0.008),
    )
    run = dict(status="completed", sequence="clip", object_id=1, output_dir=str(directory))
    write_json(
        batch / "batch.json",
        dict(status="completed", config=config, data=dict(output_dir=str(batch)), runs=[run]),
    )
    write_json(
        directory / "run.json",
        dict(
            status="completed",
            config=config,
            effective_settings=config,
            checkpoint_sha256="test",
            data=dict(
                sequence="clip",
                object_id=1,
                intermediate_frames=8,
                empty_anchor_indices=empty,
                anchors=anchors,
            ),
        ),
    )
    scores = []
    for start, end in zip(anchors, anchors[1:]):
        path = directory / f"interval_{start:06d}_{end:06d}"
        path.mkdir()
        frames = [dict(id=f"{i:05d}", timestamp=i / 24) for i in range(start, end + 1)]
        write_json(path / "interval.json", dict(frames=frames))
        for i in (start + 1, start + 2):
            scores.append(dict(frame_index=i, frame_id=f"{i:05d}", method="fused", j=0, f=0))
        if start == 0:
            continue  # Both absent. There must be no attempt to load logits.
        good = np.tile(np.where(target, 8, -8).astype(np.float32), (4, 1, 1))
        bad = np.full_like(good, -1024)
        forward, backward = (bad, good) if start == 3 else (good, bad)
        w = np.linspace(0, 1, 4, dtype=np.float32)[:, None, None]
        np.savez(
            path / "logits.npz",
            forward=forward,
            backward=backward,
            fused=(1 - w) * forward + w * backward,
        )
    write_csv(directory / "frame_scores.csv", scores)
    output = tmp_path / "report"
    subprocess.run([sys.executable, SCRIPT, batch, "--davis", root, "--output", output], check=True)
    with (output / "frame_scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["visibility_logit_jf"] for r in rows] == [
        "",
        "",
        "1.0",
        "1.0",
        "0.0",
        "0.0",
        "1.0",
        "1.0",
    ]
    assert [r["probability_jf"] for r in rows[2:]] == ["0.0", "1.0", "1.0", "0.0", "1.0", "0.0"]
    assert [r["visibility_probability_jf"] for r in rows[2:]] == [
        "1.0",
        "1.0",
        "1.0",
        "0.0",
        "1.0",
        "1.0",
    ]
    with (output / "summary.csv").open() as stream:
        overall = next(csv.DictReader(stream))
    assert (overall["scored"], overall["skipped"]) == ("6", "2")
    assert float(overall["visibility_logit_jf"]) == 4 / 6


@pytest.mark.parametrize("storage", ["none", "uncompressed"])
def test_egoexo_reconstruction_uses_changed_midpoint(tmp_path, video, storage):
    replay = runpy.run_path(str(SCRIPT))["egoexo_interval"]
    path = tmp_path / "interval_000000_000004"
    masks = path / "masks"
    masks.mkdir(parents=True)
    blank = np.zeros(video.shape, np.uint8)
    target = blank.copy()
    target[3:9, 4:12] = 1
    annotations = {}
    for i, mask in [(0, target), (2, blank), (4, blank)]:
        Image.fromarray(mask * 255).save(masks / f"{i:06d}.png")
        if i != 2:
            annotations[i] = tmp_path / f"source_{i}.png"
            Image.fromarray(mask).save(annotations[i])
    frames = [dict(id=str(30 + i), timestamp=f.timestamp) for i, f in enumerate(video.frames)]
    run = dict(
        frame_manifest=frames,
        data=dict(object_id=1, empty_anchor_indices=[4]),
        effective_settings=dict(interpolation=dict(logit_threshold=0, boundary_tolerance=0.008)),
    )
    scores = dict(
        midpoint_local_index=2, left=dict(jf=0), right=dict(jf=1), mean=dict(j=0.5, f=0.5, jf=0.5)
    )
    write_json(
        path / "interval.json", dict(logit_storage=storage, reconstruction=scores, frames=frames)
    )
    good = np.where(target, 8, -8).astype(np.float32)
    scripts = []
    if storage == "none":
        scripts.extend([{i: good for i in range(3)}, -1024.0])
    else:
        forward = np.tile(good, (5, 1, 1))
        np.savez(path / "logits.npz", forward=forward, backward=np.full_like(forward, -1024))
    model = ScriptedModel([*scripts, {i: good for i in range(3)}, -1024.0])
    sequence = AnnotatedSequence(video, annotations)
    with ExitStack() as stack:
        row = replay(path, run, 0, 4, lambda: (model, sequence), stack)
    assert (row["start"], row["midpoint"], row["end"]) == ("30", "32", "34")
    assert row["logit_jf"] == row["probability_jf"] == 0.5
    assert row["visibility_probability_jf"] == row["visibility_logit_jf"] == 1
    assert row["delta_jf"] == 0.5
    assert len(model.calls) == len(scripts) + 2
    assert [(a, b) for a, b, _ in model.calls[-2:]] == [(2, 0), (2, 4)]
    for _, _, prompt in model.calls[-2:]:
        np.testing.assert_array_equal(prompt, target)


def test_egoexo_single_run_skips_empty_interval_without_model(tmp_path):
    root = tmp_path / "predictions/take/ball/cam04"
    interval = root / "run/interval_000000_000002"
    (interval / "masks").mkdir(parents=True)
    for i in (0, 1, 2):
        Image.new("L", (16, 16)).save(interval / f"masks/{i:06d}.png")
    frames = [dict(id=str(i), timestamp=i / 30) for i in (30, 31, 32)]
    write_json(
        root / "source.json",
        dict(
            take_name="take",
            camera="cam04",
            object="ball",
            source_anchor_frames=[30, 32],
            source_empty_anchor_frames=[30, 32],
        ),
    )
    write_json(
        root / "run/run.json",
        dict(
            status="completed",
            config=dict(dataset=dict(type="manifest")),
            effective_settings=dict(interpolation=dict(logit_threshold=0)),
            checkpoint_sha256="test",
            frame_manifest=frames,
            data=dict(sequence="take/cam04", anchors=[0, 2], empty_anchor_indices=[0, 2]),
        ),
    )
    write_json(
        interval / "interval.json", dict(frames=frames, reconstruction=None, logit_storage="none")
    )
    output = tmp_path / "results"
    subprocess.run([sys.executable, SCRIPT, "--run", root, "--output", output], check=True)
    assert read_json(output / "source.json")["source"]["object"] == "ball"
    with (output / "summary.csv").open() as stream:
        all_rows = next(csv.DictReader(stream))
    assert (all_rows["skipped"], all_rows["scored"], all_rows["delta_jf"]) == ("1", "0", "")


def test_single_run_requires_one_view(tmp_path):
    resolve = runpy.run_path(str(SCRIPT))["single_run"]
    for camera in ("aria", "cam04"):
        directory = tmp_path / camera / "run"
        directory.mkdir(parents=True)
        write_json(directory / "run.json", dict(effective_settings={}))
        assert resolve(directory.parent) == resolve(directory / "run.json") == directory
    with pytest.raises(ValueError, match="Select one object and camera"):
        resolve(tmp_path)
