import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import ScriptedModel
from PIL import Image

from ego_exo_matting.artifacts import read_json, write_json
from ego_exo_matting.commands import main
from ego_exo_matting.datasets import ObjectMask
from ego_exo_matting.heldout import evaluation, experiment
from ego_exo_matting.heldout.evaluation import aggregate, evaluate_window
from ego_exo_matting.heldout.selection import (
    CONFIGURATIONS,
    mask_issue,
    sample,
    timeline,
    windows,
)
from ego_exo_matting.heldout.statistics import describe, excluded_windows
from ego_exo_matting.interpolation import interpolate_interval
from ego_exo_matting.runs import status

# LZ-string encoded COCO counts "0P6" for 192 foreground pixels.
FULL = {"height": 12, "width": 16, "encodedMask": "AwBQbEA"}


@pytest.mark.parametrize("states", CONFIGURATIONS)
def test_all_configurations(states):
    (w,) = windows(dict(frames=[13, 43, 343], states=states))
    assert (w["start"], w["target"], w["end"]) == (13, 43, 343)
    assert w["exclusion"] == (states if states in {"AVA", "AAA"} else None)


def test_missing_annotations_and_corrupt_runs_never_seed_absence():
    pytest.importorskip("ego4d")
    t = timeline(
        {
            "annotated_frames": [0, 3, 7, 9, 15, 32],
            "annotation": {"0": FULL, "7": None, "9": FULL, "15": FULL, "40": FULL},
        }
    )
    assert t["states"] == "VAUVVA"
    assert t["unscheduled_entries"] == ["40"]
    assert [w["exclusion"] for w in windows(t)] == ["unknown"] * 3 + [None]
    assert timeline({"annotated_frames": [1, 2, 3]})["states"] == "UUU"
    assert timeline({"annotation": {"1": FULL}})["states"] == ""
    assert mask_issue({**FULL, "encodedMask": "AoNiA"}) == "empty_mask_entry"
    assert mask_issue({**FULL, "encodedMask": "??"}) == "invalid_compression"
    assert mask_issue({**FULL, "height": 3}) == "invalid_rle"


def test_seeded_strata_use_parent_task():
    pool = {str(i): dict(parent_task="a" if i < 9 else "b", scenario=str(i)) for i in range(10)}
    selection = dict(strategy="stratified", count=4, seed=12)
    chosen = sample(pool, selection)
    assert chosen == sample(dict(reversed(list(pool.items()))), selection)
    assert len(set(chosen)) == 4 and "9" in chosen
    with pytest.raises(ValueError):
        sample(pool, {**selection, "count": 11})


def test_default_preserves_empty_seed_for_baseline(video, interpolation_config):
    empty = ObjectMask(np.zeros(video.shape, bool), np.zeros(video.shape, bool))
    left = ObjectMask(~empty.foreground, empty.void)
    model = ScriptedModel([1, -1024])
    result = interpolate_interval(
        video,
        left,
        empty,
        model,
        replace(interpolation_config, allow_empty_anchors=True, reconstruct=False),
    )
    assert result.strategy == "fused" and len(model.calls) == 2
    assert not result.masks[2].any()


@pytest.mark.parametrize("states", ["VVA", "VAA", "AVV", "AAV", "VAV", "VVV"])
def test_endpoint_only_inference_and_independent_confidence(
    states, video, interpolation_config, monkeypatch
):
    cfg = replace(interpolation_config, allow_empty_anchors=True)
    job = dict(configuration=states, start=0, target=1, end=4)
    # A noncentral target with timestamp weight .1.
    model = ScriptedModel(
        [
            2 if states[0] == "V" else -1024,
            (2 if states[0] == "A" else -6) if states[2] == "V" else -1024,
            2,
            -2,
            2,
            -2,
        ]
    )

    def label(track, index, state, shape):
        if index == 1:
            assert len(model.calls) == 6
        mask = np.full(shape, state == "V")
        if index == 1:
            mask[0, :] = False
        return ObjectMask(mask, np.zeros(shape, bool))

    monkeypatch.setattr(evaluation, "load_label", label)
    rows = {r["method"]: r for r in evaluate_window(job, video, {}, model, cfg)}
    assert [(a, b) for a, b, _ in model.calls] == [(0, 1), (4, 1), (1, 0), (1, 4), (1, 0), (1, 4)]
    for _, _, mask in model.calls:
        assert mask.all() or not mask.any()
    for method, visible in [("forward", states[0] == "V"), ("backward", states[2] == "V")]:
        assert rows[method]["available"] == visible
        assert (rows[method]["confidence_jf"] is not None) == visible
        assert (rows[method]["predicted_pixels"] is not None) == visible
    assert rows["original"]["predicted_pixels"] == (192 if states[0] == states[2] else 0)
    assert rows["visibility_aware"]["predicted_pixels"] == 192
    if states[1] == "A":
        assert rows["original"]["j"] is None
        assert rows["original"]["false_positive_pixels"] is not None


def test_frame_object_aggregation_and_unavailable():
    def row(obj, j, pixels):
        return dict(
            take_uid="take",
            object=obj,
            role="ego",
            method="forward",
            configuration="VVV" if j is not None else "VAA",
            available=pixels is not None,
            predicted_pixels=pixels,
            j=j,
            f=j,
            false_positive_pixels=pixels,
            false_positive_fraction=pixels / 100 if pixels is not None else None,
        )

    rows = [
        row("a", 0.5, 2),
        row("a", 0.75, 2),
        row("b", 0, 0),
        row("a", None, 4),
        row("a", None, 0),
        row("b", None, None),
    ]
    frame, obj = [
        r for r in aggregate(rows) if r["configuration"] == "all" and r["role"] == "overall"
    ]
    assert frame["unavailable"] == 1 and frame["available"] == 5
    assert frame["j"] == pytest.approx(1.25 / 3)
    assert obj["jf"] == pytest.approx(1.25 / 4)
    assert frame["iou_ge_50_pct"] == pytest.approx(200 / 3)
    assert frame["iou_ge_75_pct"] == pytest.approx(100 / 3)
    assert frame["iou_ge_90_pct"] == 0
    assert frame["false_positive_pixels"] == 2
    assert frame["false_positive_rate"] == 0.5
    assert frame["visibility_precision"] == frame["visibility_recall"] == pytest.approx(2 / 3)
    assert frame["balanced_accuracy"] == pytest.approx((2 / 3 + 0.5) / 2)
    assert obj["balanced_accuracy"] == 0.75 and obj["balanced_accuracy_objects"] == 1


def test_overlapping_windows_multiple_objects_and_synchronization():
    def obj(name):
        return dict(
            object=name,
            pairs=[dict(ego="a", exo="b")],
            cameras={
                "a": dict(frames=[0, 3, 6, 9, 12], states="VAVAA", role="ego", annotation_fps=1),
                "b": dict(frames=[0, 3, 6, 9, 12], states="VVVVV", role="exo", annotation_fps=1),
            },
        )

    plan = {
        "takes": [
            dict(
                take_uid="u",
                scenario="tea",
                parent_task="cooking",
                objects=[obj("cup"), obj("pot")],
            )
        ]
    }
    info = describe(plan)
    assert info["overall"]["unique_video_frames"] == 5
    assert info["overall"]["scheduled_anchors"] == 20
    assert info["overall"]["withheld_object_frames"] == 10
    assert info["overall"]["synchronized_object_frame_pairs"] == 4
    assert info["ego"]["object_camera_tracks"] == 2
    assert info["overall"]["object_instances"] == 2
    assert [w["target"] for w in excluded_windows(plan)] == [6, 6]


def test_cli_statistics_resume_and_reaggregate(tmp_path, monkeypatch, video):
    pytest.importorskip("ego4d")
    pytest.importorskip("ijson")
    experiment_yaml = Path(__file__).parents[1] / "configs/experiments/egoexo_heldout.yaml"
    data = tmp_path / "egoexo"
    (data / "annotations").mkdir(parents=True)
    env = tmp_path / "env.yaml"
    env.write_text(
        yaml.safe_dump(
            dict(
                datasets=str(tmp_path),
                checkpoints=str(tmp_path),
                outputs=str(tmp_path / "out"),
                scratch=str(tmp_path / "tmp"),
            )
        )
    )
    take = dict(
        take_uid="uid",
        take_name="sample",
        root_dir=".",
        parent_task_name="abc",
        parent_task_id=1,
        capture={"cameras": [dict(cam_id="a", is_ego=True), dict(cam_id="b", is_ego=False)]},
        frame_aligned_videos={c: {"0": {"relative_path": c + ".mp4"}} for c in "ab"},
    )
    write_json(data / "takes.json", [take])
    track = {"annotated_frames": [0, 1, 4, 5], "annotation": {"0": FULL, "4": FULL, "5": FULL}}
    write_json(
        data / "annotations/relations_train.json",
        {
            "annotations": {
                "uid": dict(
                    take_name="sample",
                    scenario="tea",
                    object_masks={"mug/0": {"a": track, "b": track}},
                )
            }
        },
    )
    cfg = tmp_path / "experiment.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "include": str(experiment_yaml),
                "settings": {
                    "dataset": {
                        "type": "egoexo",
                        "root": str(data),
                        "annotations": str(data / "annotations/relations_train.json"),
                    },
                    "selection": dict(strategy="stratified", count=1, seed=5),
                    "metadata_workers": 1,
                    "interpolation": {
                        "include": str(experiment_yaml.parent.parent / "methods/bidirectional.yaml")
                    },
                    "model": {
                        "include": str(experiment_yaml.parent.parent / "models/sam2_large.yaml")
                    },
                    "seed": 0,
                    "artifacts": {"logit_storage": "none"},
                },
            }
        )
    )
    args = [str(cfg), "--env", str(env)]
    root = tmp_path / "out/egoexo_heldout/relations_train_100"
    main(["run", *args, "--dry-run"])
    assert status(root)["status"] == "prepared"
    assert status(root)["eligible"] == 4
    for name in ("a.mp4", "b.mp4"):
        (data / name).write_bytes(b"fixture")
    (tmp_path / "sam2.1_hiera_large.pt").write_bytes(b"test")
    monkeypatch.setattr(experiment, "_seed_random_generators", lambda seed: None)
    monkeypatch.setattr(experiment, "environment_info", lambda **kwargs: dict(cuda_devices=[]))

    def fixture_clips(path, jobs):
        for job in jobs:
            frames = tuple(replace(f, id=str(job["start"] + i)) for i, f in enumerate(video.frames))
            yield job, replace(video, frames=frames)

    monkeypatch.setattr(experiment, "clips", fixture_clips)
    model = ScriptedModel([1] * 4)
    monkeypatch.setattr(experiment, "build_model", lambda config: model)
    with pytest.raises(RuntimeError, match="Failed held-out window"):
        main(["run", *args, "--resume"])
    assert status(root)["committed"] == 1
    main(["evaluate", str(root), "--partial"])
    partial = read_json(root / "evaluation/partial_summary.json")
    assert partial["committed"] == 1 and partial["eligible"] == 4
    assert not (root / "evaluation/summary.json").exists()
    model = ScriptedModel([1] * 12)
    main(["run", *args, "--resume"])
    assert len(model.calls) == 12
    assert status(root)["committed"] == 4
    main(["evaluate", str(root)])
    with (root / "evaluation/samples.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 16
    assert sum(r["available"] == "False" for r in rows) == 2
    assert not list(root.rglob("*.npz"))
    assert not list(root.rglob("*.png"))
    assert read_json(root / "evaluation/summary.json")
    inspection = [
        "run",
        *args,
        "--take",
        "sample",
        "--camera",
        "a",
        "--object",
        "mug/0",
        "--frames",
        "0",
        "4",
    ]
    model = ScriptedModel([1] * 4)
    main(inspection)
    inspected = root.with_name(root.name + "_inspect")
    assert status(inspected)["eligible"] == status(inspected)["committed"] == 1
    assert [(a, b) for a, b, _ in model.calls] == [(0, 1), (4, 1), (1, 0), (1, 4)]
    masks = inspected / "masks"
    assert {p.relative_to(masks).as_posix() for p in masks.rglob("*.png")} == {
        "forward/0.png",
        "backward/4.png",
        "backward/3.png",
        "backward/2.png",
        "1_forward.png",
        "1_backward.png",
        "1_original.png",
        "1_visibility_aware.png",
        "1_ground_truth.png",
    }
    with Image.open(masks / "1_ground_truth.png") as gt:
        assert gt.size == (16, 12) and gt.getextrema() == (0, 0)
    with Image.open(masks / "backward/2.png") as intermediate:
        assert intermediate.getextrema() == (255, 255)
    with (inspected / "evaluation/samples.csv").open() as f:
        assert list(csv.DictReader(f)) == [
            r for r in rows if r["camera"] == "a" and r["target"] == "1"
        ]
    main([*inspection, "--resume"])
    assert len(model.calls) == 4
    (masks / "backward/2.png").unlink()
    with pytest.raises(ValueError, match="inspection masks"):
        main([*inspection, "--resume"])
    (data / "a.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source video changed"):
        main(["run", *args, "--resume"])


def test_rolling_rgb_decoder_preserves_overlap_and_source_ids(tmp_path):
    av = pytest.importorskip("av")
    from ego_exo_matting.heldout.video import clips

    path = tmp_path / "frames.mkv"
    with av.open(str(path), mode="w") as out:
        stream = out.add_stream("ffv1", rate=30)
        stream.width, stream.height = 16, 12
        for i in range(9):
            frame = av.VideoFrame.from_ndarray(
                np.full((12, 16, 3), i * 20, np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)

    jobs = [dict(start=1, end=5), dict(start=1, end=3), dict(start=3, end=8)]
    seen = {}
    for job, clip in clips(path, jobs):
        assert [int(f.id) for f in clip.frames] == list(range(job["start"], job["end"] + 1))
        for frame in clip.frames:
            assert frame.timestamp == pytest.approx(int(frame.id) / 30, abs=0.001)
            assert seen.setdefault(frame.id, frame.image_path) == frame.image_path
    assert all(not path.exists() for path in seen.values())


def test_no_label_can_turn_an_unscheduled_frame_into_absence():
    pytest.importorskip("ego4d")
    from ego_exo_matting.heldout.video import load_label

    with pytest.raises(ValueError, match="Unscheduled"):
        load_label({"annotated_frames": [0, 3], "annotation": {}}, 1, "A", (12, 16))


def test_stratified_window_selection_and_counts():
    tracks = {
        key: {
            "object": key,
            "pairs": [],
            "cameras": {
                "camera": dict(
                    frames=[0, 3, 6, 9], states=key + key[-1], role="ego", annotation_fps=1
                ),
            },
        }
        for key in CONFIGURATIONS
    }
    manifest = {
        "takes": [
            dict(
                take_uid="uid",
                take_name="take",
                scenario="s",
                parent_task="t",
                videos={"camera": "video"},
                objects=list(tracks.values()),
            )
        ]
    }
    settings = dict(per_configuration=1, seed=2)
    sample = experiment.sample_windows(manifest, settings)
    assert len(sample["windows"]) == 6
    assert {job["configuration"] for job in sample["windows"]} == set(CONFIGURATIONS) - {
        "AAA",
        "AVA",
    }
    manifest["takes"][0]["objects"].reverse()
    assert experiment.sample_windows(manifest, settings) == sample
    summary = describe(manifest, experiment.index_sample(sample))["overall"]
    assert summary["eligible_intervals"] == 6
    assert summary["eligible_unsampled"] + summary["excluded_intervals"] + 6 == 16
    job = sample["windows"][0]
    inspect = dict(camera="camera", object=job["object"], frames=[job["start"], job["end"]])
    selected = experiment.select_windows(manifest, sample, inspect)
    assert selected == {("uid", "camera"): {(job["object"], job["target"])}}
    assert len(sample["windows"]) == 6
    with pytest.raises(ValueError, match="No matching window"):
        experiment.select_windows(manifest, {"windows": sample["windows"][1:]}, inspect)
    with pytest.raises(ValueError, match="Multiple matching"):
        experiment.select_windows(
            manifest, {"windows": [job, dict(job, take_uid="other")]}, inspect
        )


def test_fusion_only_confidence_uses_one_prompt_for_identical_fusion(
    video,
    interpolation_config,
):
    mask = ObjectMask(np.ones(video.shape, bool), np.zeros(video.shape, bool))
    model = ScriptedModel([1, -3, 1, 1])
    out = evaluation.predictions(
        video, mask, mask, 2, model, interpolation_config, fusion_confidence_only=True
    )
    assert [call[:2] for call in model.calls] == [(0, 2), (4, 2), (2, 0), (2, 4)]
    assert out["forward"][0].any() and out["forward"][1] is None
    assert not out["backward"][0].any() and out["backward"][1] is None
    assert out["original"][1] == out["visibility_aware"][1] == 1
