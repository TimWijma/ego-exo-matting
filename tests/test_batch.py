import builtins
import csv
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from ego_exo_matting.commands import main
from ego_exo_matting.config import load_config
from ego_exo_matting.evaluation import evaluate_scores
from ego_exo_matting.experiment import prepare_batch, run_experiment


@pytest.fixture
def batch_config_path(tmp_path):
    sequences = {}
    for name, objects in (("first", (2, 7)), ("second", (2,))):
        frames = []
        labels = np.zeros((12, 16), np.uint8)
        labels[2:6, 2:6] = objects[0]
        if len(objects) == 2:
            labels[6:10, 9:13] = objects[1]
        for index in range(3):
            image = f"{name}_{index}.png"
            annotation = f"{name}_mask_{index}.png"
            Image.new("RGB", (16, 12), "gray").save(tmp_path / image)
            Image.fromarray(labels).save(tmp_path / annotation)
            frames.append(
                {"id": str(index), "image": image, "annotation": annotation, "timestamp": index}
            )
        sequences[name] = {"frames": frames}
    (tmp_path / "data.json").write_text(json.dumps({"sequences": sequences}))
    (tmp_path / "checkpoint.pt").write_bytes(b"test backend only")
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "dataset": {"type": "manifest", "path": "data.json"},
                "sequence": "all",
                "object_id": "all",
                "anchors": [0, 2],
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


def update_config(path, **updates):
    raw = json.loads(path.read_text())
    raw.update(updates)
    path.write_text(json.dumps(raw))
    return load_config(path)


@pytest.fixture
def backend(monkeypatch):
    pytest.importorskip("torch")
    import ego_exo_matting.experiment as experiment
    import ego_exo_matting.models.sam2 as sam2

    class Model:
        instances = []
        fail_sequence = None

        def __init__(self, config):
            self.instances.append(self)
            self.seeds = []

        @contextmanager
        def open(self, video):
            assert not hasattr(video, "annotation_paths")
            if video.name == self.fail_sequence:
                raise RuntimeError("test inference failure")
            yield self

        def propagate(self, *, start, end, mask):
            self.seeds.append(mask.copy())
            return {
                index: np.where(mask, 2.0, -2.0).astype(np.float32)
                for index in range(min(start, end), max(start, end) + 1)
            }

    monkeypatch.setattr(sam2, "SAM2Propagator", Model)
    monkeypatch.setattr(experiment, "environment_info", lambda: {"backend": "test-only"})
    return Model


def test_all_objects_are_resolved_per_video_and_scored_separately(batch_config_path, backend):
    config = load_config(batch_config_path)
    output = run_experiment(config)
    batch = json.loads((output / "batch.json").read_text())
    assert batch["status"] == "completed"
    assert batch["data"]["sequence_count"] == 2
    assert batch["data"]["run_count"] == 3
    assert [(run["sequence"], run["object_id"]) for run in batch["runs"]] == [
        ("first", 2),
        ("first", 7),
        ("second", 2),
    ]
    assert len(backend.instances) == 1
    assert len(backend.instances[0].seeds) == 12  # Four independent passes per object/interval.
    for run in batch["runs"]:
        directory = Path(run["output_dir"])
        assert directory == output / run["sequence"] / f"object_{run['object_id']}"
        assert run["status"] == "completed"
        metadata = json.loads((directory / "run.json").read_text())
        assert metadata["config"]["object_id"] == "all"
        assert metadata["effective_settings"]["object_id"] == run["object_id"]
        assert metadata["effective_settings"]["sequence"] == run["sequence"]
        with (directory / "frame_scores.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 3
        assert {int(row["frame_index"]) for row in rows} == {1}
        assert {int(row["object_id"]) for row in rows} == {run["object_id"]}
        assert {float(row["jf"]) for row in rows} == {1.0}
        assert json.loads((directory / "timings.json").read_text())["model_reused"]
    # Different objects retain distinct masks despite sharing the model instance.
    mask2 = np.asarray(
        Image.open(output / "first/object_2/interval_000000_000002/masks/000001.png")
    )
    mask7 = np.asarray(
        Image.open(output / "first/object_7/interval_000000_000002/masks/000001.png")
    )
    assert not np.array_equal(mask2, mask7)
    before = (output / "batch.json").read_bytes()
    with pytest.raises(FileExistsError):
        run_experiment(config)
    assert (output / "batch.json").read_bytes() == before
    assert len(backend.instances) == 1


def test_explicit_arrays_preserve_order_and_select_only_requested_pairs(batch_config_path):
    config = update_config(batch_config_path, sequence=["second", "first"], object_id=[2])
    info = prepare_batch(config)
    assert [(run["sequence"], run["object_id"]) for run in info["runs"]] == [
        ("second", 2),
        ("first", 2),
    ]
    config = update_config(batch_config_path, sequence="first", object_id=[7, 2])
    assert [run["object_id"] for run in prepare_batch(config)["runs"]] == [7, 2]
    assert not config.output_dir.exists()


def test_allowing_empty_anchors_does_not_create_nonexistent_evaluation_objects(batch_config_path):
    config = update_config(batch_config_path, sequence="second", object_id=[2, 7])
    config = replace(config, interpolation=replace(config.interpolation, allow_empty_anchors=True))
    with pytest.raises(ValueError, match="Sequence 'second' has no annotations for object IDs"):
        prepare_batch(config)
    assert not config.output_dir.exists()


@pytest.mark.parametrize(
    "split,expected", [("train", ["first"]), ("val", ["second"]), ("all", ["first", "second"])]
)
def test_all_sequences_respects_the_configured_davis_split(batch_config_path, split, expected):
    root = batch_config_path.parent / "DAVIS"
    (root / "ImageSets/2017").mkdir(parents=True)
    (root / "ImageSets/2017/train.txt").write_text("first\n")
    (root / "ImageSets/2017/val.txt").write_text("second\n")
    for name in ("first", "second"):
        for kind in ("JPEGImages", "Annotations"):
            (root / kind / "480p" / name).mkdir(parents=True)
        for index in range(3):
            Image.new("RGB", (16, 12)).save(root / f"JPEGImages/480p/{name}/{index:05d}.jpg")
            labels = batch_config_path.parent / f"{name}_mask_{index}.png"
            (root / f"Annotations/480p/{name}/{index:05d}.png").write_bytes(labels.read_bytes())
    config = update_config(
        batch_config_path,
        dataset={"type": "davis", "root": "DAVIS", "split": split, "resolution": "480p", "fps": 24},
        object_id=2,
    )
    info = prepare_batch(config)
    assert [run["sequence"] for run in info["runs"]] == expected


@pytest.mark.parametrize(
    "selection",
    [[], ["first", "first"], ["missing"], ["first", 2], "missing", "", True],
)
def test_invalid_sequence_selections_fail_early(batch_config_path, selection):
    with pytest.raises(ValueError):
        update_config(batch_config_path, sequence=selection)


@pytest.mark.parametrize("selection", [[], [2, 2], [2, "all"], [0], -1, True, "2"])
def test_invalid_object_selections_fail_early(batch_config_path, selection):
    with pytest.raises(ValueError):
        update_config(batch_config_path, object_id=selection)


def batch_cli(path):
    raw = json.loads(path.read_text())
    raw.pop("output_dir")
    config = path.with_suffix(".yaml")
    config.write_text(
        yaml.safe_dump({"name": "batch", "type": "propagation", "run_id": "test", "settings": raw})
    )
    env = path.parent / "env.yaml"
    env.write_text("outputs: out\nscratch: work\n")
    return ["run", str(config), "--env", str(env)], path.parent / "out/batch/test"


def test_dry_run_needs_no_torch_or_sam2_and_creates_no_outputs(
    batch_config_path, monkeypatch, capsys
):
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        assert name.split(".")[0] not in {"torch", "sam2"}
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    args, root = batch_cli(batch_config_path)
    main([*args, "--dry-run"])
    info = json.loads(capsys.readouterr().out)["plan"]
    assert not root.exists()
    assert info["run_count"] == 3
    assert not Path(info["output_dir"]).exists()


def test_invalid_later_object_anchor_fails_before_any_inference(batch_config_path, backend):
    path = batch_config_path.parent / "second_mask_2.png"
    Image.fromarray(np.zeros((12, 16), np.uint8)).save(path)
    config = load_config(batch_config_path)
    with pytest.raises(ValueError, match="Sequence 'second', object 2, anchor 2 is empty"):
        run_experiment(config)
    assert backend.instances == []
    assert not config.output_dir.exists()


@pytest.mark.parametrize(
    "empty_indices, strategy", [((0, 1), "backward"), ((1, 2), "forward"), ((0, 2), "skipped")]
)
def test_only_executed_passes_contribute_to_scores(
    batch_config_path, backend, empty_indices, strategy
):
    for index in empty_indices:
        Image.fromarray(np.zeros((12, 16), np.uint8)).save(
            batch_config_path.parent / f"second_mask_{index}.png"
        )
    config = load_config(batch_config_path)
    config = replace(
        config,
        interpolation=replace(
            config.interpolation, allow_empty_anchors=True, visibility_aware=True
        ),
    )
    info = prepare_batch(config)
    assert info["run_count"] == 3
    assert info["runs"][-1]["empty_anchor_indices"] == [
        index for index in empty_indices if index in (0, 2)
    ]
    output = run_experiment(config)
    skipped = strategy == "skipped"
    assert len(backend.instances[0].seeds) == (8 if skipped else 11)
    run_dir = output / "second/object_2"
    with (run_dir / "frame_scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    methods = set() if skipped else {strategy, "fused"}
    assert {row["method"] for row in rows} == methods
    assert len(rows) == len(methods)
    interval = run_dir / "interval_000000_000002"
    details = json.loads((interval / "interval.json").read_text())
    assert details["strategy"] == strategy
    if skipped:
        assert details["reconstruction"] is None
        assert not (interval / "logits.npz").exists()
    else:
        with np.load(interval / "logits.npz") as logits:
            assert set(logits.files) == methods
            np.testing.assert_array_equal(logits["fused"], logits[strategy])
    for options in ({}, {"retained_only": True}, {"acceptance_threshold": 0.1}):
        report = evaluate_scores(output, **options)
        assert report["all_object_frames"] == 3
        for method in ("forward", "backward", "fused"):
            count = 3 if method in methods else 2
            assert report["method_frames"][method] == count
            assert report["scores"]["frame_mean"][method]["jf"] == pytest.approx(2 / count)
            assert report["scores"]["object_mean"][method]["jf"] == pytest.approx(2 / count)
            assert (report["objects"][-1]["metrics"][method] is None) == (method not in methods)


def test_void_prompt_policy_is_audited_and_void_reference_pixels_remain_excluded(
    batch_config_path, backend
):
    data_path = batch_config_path.parent / "data.json"
    data = json.loads(data_path.read_text())
    data["sequences"]["first"]["void_label"] = 255
    data_path.write_text(json.dumps(data))
    for index in (0, 1):
        path = batch_config_path.parent / f"first_mask_{index}.png"
        with Image.open(path) as image:
            labels = np.asarray(image).copy()
        labels[2, 2] = 255
        Image.fromarray(labels).save(path)
    config = update_config(batch_config_path, sequence="first", object_id=[2])
    with pytest.raises(ValueError, match="anchor 0 contains void pixels"):
        prepare_batch(config)
    config = replace(
        config, interpolation=replace(config.interpolation, anchor_void_policy="background")
    )
    info = prepare_batch(config)
    assert info["runs"][0]["void_anchors"] == [{"frame_index": 0, "void_pixels": 1}]
    output = run_experiment(config)
    directory = output / "first/object_2"
    assert not backend.instances[0].seeds[0][2, 2]
    with (directory / "frame_scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {float(row["jf"]) for row in rows} == {1.0}
    run = json.loads((directory / "run.json").read_text())
    assert run["effective_settings"]["interpolation"]["anchor_void_policy"] == "background"
    assert run["data"]["void_anchors"] == [{"frame_index": 0, "void_pixels": 1}]


def test_inference_failure_is_reported_without_skipping_or_losing_completed_runs(
    batch_config_path, backend
):
    backend.fail_sequence = "second"
    config = load_config(batch_config_path)
    with pytest.raises(RuntimeError, match="test inference failure"):
        run_experiment(config)
    batch = json.loads((config.output_dir / "batch.json").read_text())
    assert batch["status"] == "failed"
    assert [run["status"] for run in batch["runs"]] == ["completed", "completed", "failed"]
    assert "test inference failure" in batch["error"]
    assert (config.output_dir / "first/object_7/summary.json").is_file()
    failed = json.loads((config.output_dir / "second/object_2/run.json").read_text())
    assert failed["status"] == "failed"


def test_manifest_sequence_names_cannot_escape_the_batch_directory(batch_config_path):
    data_path = batch_config_path.parent / "data.json"
    data = json.loads(data_path.read_text())
    name = "../../outside/camera"
    data["sequences"][name] = data["sequences"].pop("first")
    data_path.write_text(json.dumps(data))
    config = update_config(batch_config_path, sequence=[name], object_id=[2])
    info = prepare_batch(config)
    directory = Path(info["runs"][0]["output_dir"])
    assert directory.is_relative_to(config.output_dir)
    assert directory.parent.parent == config.output_dir


def test_single_sequence_and_integer_keep_the_original_layout(batch_config_path, backend):
    config = update_config(batch_config_path, sequence="first", object_id=7)
    assert not config.is_batch
    output = run_experiment(config)
    assert (output / "summary.json").is_file()
    assert not (output / "batch.json").exists()
    # A one-element list still requests the explicit batch layout.
    other = replace(config, object_id=(7,), output_dir=output.with_name("other"))
    output = run_experiment(other)
    assert (output / "first/object_7/summary.json").is_file()


@pytest.mark.parametrize("object_id, metadata", [(2, "run.json"), ("all", "batch.json")])
def test_cli_overwrite_replaces_the_whole_output(batch_config_path, backend, object_id, metadata):
    update_config(batch_config_path, sequence="first", object_id=object_id)
    args, root = batch_cli(batch_config_path)
    main(args)
    stale = root / "predictions/mask_overlay.mp4"
    stale.write_bytes(b"old preview")
    with pytest.raises(FileExistsError, match="--overwrite"):
        main(args)
    main([*args, "--overwrite", "--dry-run"])
    assert stale.read_bytes() == b"old preview"
    main([*args, "--overwrite"])
    assert not stale.exists()
    assert json.loads((root / "predictions" / metadata).read_text())["status"] == "completed"


@pytest.mark.parametrize("via_symlink", [False, True])
def test_overwrite_protects_manifest_inputs_and_symlink_targets(
    batch_config_path, backend, via_symlink
):
    update_config(batch_config_path, sequence="first", object_id=2)
    args, root = batch_cli(batch_config_path)
    main(args)
    target = root / "second_0.png"
    image = batch_config_path.parent / target.name
    if via_symlink:
        target.symlink_to(image)
    else:
        image.rename(target)
    manifest_path = batch_config_path.parent / "data.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sequences"]["second"]["frames"][0]["image"] = str(target)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="containing an input"):
        main([*args, "--overwrite"])
    assert target.is_file()
    link = root.parent / "link"
    link.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        main([*args, "--run-id", "link", "--overwrite"])
    assert target.is_file()


def test_resume_verifies_finished_batch_objects_before_retrying_failure(batch_config_path, backend):
    config = load_config(batch_config_path)
    backend.fail_sequence = "second"
    with pytest.raises(RuntimeError, match="test inference failure"):
        run_experiment(config)
    backend.fail_sequence = None
    run_experiment(config, resume=True)
    assert len(backend.instances[-1].seeds) == 4
    first = config.output_dir / "first/object_2/interval_000000_000002/checkpoint.json"
    first.write_text("{}")
    with pytest.raises(ValueError, match="Changed interval checkpoint"):
        run_experiment(config, resume=True)
