"""Paired sample selection, leak prevention, metric definitions and model isolation."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ego_exo_matting.artifacts import sha256, write_json
from ego_exo_matting.config import load_config as load_mask_config
from ego_exo_matting.datasets.alpha import VideoMatteDataset, load_alpha
from ego_exo_matting.experiment import run_experiment
from ego_exo_matting.matting.base import MattePrediction
from ego_exo_matting.matting.config import parse_config
from ego_exo_matting.matting.evaluation import evaluate
from ego_exo_matting.matting.experiment import (
    load_prepared,
    predict,
    preflight,
    prepare,
    propagate,
)
from ego_exo_matting.matting.metrics import MattingMetricConfig, MattingMetrics
from ego_exo_matting.matting.worker import run_worker
from ego_exo_matting.settings import resolve

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def metric_config():
    return MattingMetricConfig(0.001, 1.0, 0.001, 0.001, 1.4, 0.01, 0.1, 0.15)


def test_alpha_metric_zero_extremes_and_units(metric_config):
    score = MattingMetrics(metric_config)
    zero = np.zeros((12, 16), np.float32)
    one = np.ones_like(zero)
    assert score(zero, zero) == dict(sad=0, mse=0, grad=0, conn=0)
    assert score(one, one) == dict(sad=0, mse=0, grad=0, conn=0)
    assert score(zero, one) == pytest.approx(dict(sad=0.192, mse=1, grad=0, conn=0.192))
    ramp = np.linspace(0, 1, zero.size).astype(np.float32).reshape(zero.shape)
    assert score(ramp, ramp) == dict(sad=0, mse=0, grad=0, conn=0)
    changed = MattingMetrics(replace(metric_config, sad_scale=1, mse_scale=1000))
    assert changed(zero, one)["sad"] == 192
    assert changed(zero, one)["mse"] == 1000


def test_connectivity_uses_four_neighbors(metric_config):
    scorer = MattingMetrics(metric_config)
    # Diagonally touching pixels are separate components. Equal maxima choose
    # the first component, with the isolated semi-transparent pixel disconnecting.
    p = np.zeros((3, 3), np.float32)
    r = p.copy()
    p[0, 0] = r[0, 0] = 1
    p[1, 1], r[1, 1] = 0.8, 0.4
    assert scorer(p, r)["conn"] == pytest.approx(0.0004)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_alpha_is_rejected_without_clipping(metric_config, value):
    alpha = np.zeros((12, 16), np.float32)
    bad = alpha.copy()
    bad[0, 0] = value
    with pytest.raises(ValueError, match="Predicted alpha"):
        MattingMetrics(metric_config)(bad, alpha)


def test_metric_rejects_mismatched_shapes(metric_config):
    with pytest.raises(ValueError):
        MattingMetrics(metric_config)(np.zeros((2, 2), np.float32), np.zeros((3, 3), np.float32))
    with pytest.raises(ValueError):
        replace(metric_config, connectivity_step=0.3)


def test_alpha_loader_preserves_soft_values_and_16_bit(tmp_path):
    p = tmp_path / "alpha.png"
    values = np.array([[0, 64, 127, 128, 255]], np.uint8)
    Image.fromarray(values).save(p)
    np.testing.assert_array_equal(load_alpha(p, values.shape), values.astype(np.float32) / 255)
    values16 = np.array([[0, 32768, 65535]], np.uint16)
    Image.fromarray(values16).save(p)
    np.testing.assert_array_equal(
        load_alpha(p, values16.shape), values16.astype(np.float32) / 65535
    )
    Image.new("RGB", (5, 1)).save(p)
    with pytest.raises(ValueError, match="grayscale"):
        load_alpha(p, (1, 5))


@pytest.fixture
def alpha_experiment(tmp_path):
    data = {"sequences": {}}
    for name, count in (("static/clip", 5), ("motion/clip", 7)):
        frames = []
        for index in range(count):
            rgb = tmp_path / f"{name.replace('/', '_')}_{index}_rgb.png"
            alpha = tmp_path / f"{name.replace('/', '_')}_{index}_alpha.png"
            Image.new("RGB", (16, 12), (30, 70, 100)).save(rgb)
            # Include fractional alpha around the exact binarization threshold.
            value = np.zeros((12, 16), np.uint8)
            value[2:10, 4:12] = 192 if name.startswith("motion") else 255
            value[2, 4], value[2, 5] = 127, 128
            Image.fromarray(value).save(alpha)
            frames.append(
                {
                    "id": f"source_{index}",
                    "image": str(rgb),
                    "alpha": str(alpha),
                    "timestamp": index / 2,
                }
            )
        data["sequences"][name] = {"frames": frames}
    write_json(tmp_path / "alpha_manifest.json", data)
    _, spec, _ = resolve(ROOT / "configs/experiments/videomatte.yaml", "local")
    raw = spec["settings"]
    propagation = raw["propagation_config"]
    checkpoint = tmp_path / "fake_checkpoint.pt"
    checkpoint.write_bytes(b"test backend only")
    propagation["model"].update(
        checkpoint=str(checkpoint), device="cpu", cache_image_features=False
    )
    raw.update(
        dataset={"type": "alpha_manifest", "path": "alpha_manifest.json"},
        sequence="all",
        output_dir=str(tmp_path / "output"),
    )
    raw["models"] = [
        {"id": "model_a", "backend": "example:create_model", "python": "python", "options": {}}
    ]
    return parse_config(tmp_path / "config.yaml", raw)


def test_prepare_binarizes_without_gt_leak_and_excludes_anchors(alpha_experiment):
    config = alpha_experiment
    plans = preflight(config)
    assert plans[0]["evaluation_indices"] == [1, 3]
    assert plans[1]["evaluation_indices"] == [1, 3, 5]
    assert not config.output_dir.exists()
    prepare(config)
    manifest = load_prepared(config)
    for sequence in manifest["sequences"]:
        directory = Path(sequence["propagation_config"]).parent
        sparse = json.loads((directory / "sparse_masks.json").read_text())["sequences"][
            sequence["name"]
        ]
        assert [i for i, f in enumerate(sparse["frames"]) if "annotation" in f] == sequence[
            "anchors"
        ]
        assert all("alpha" not in f for f in sparse["frames"])
        propagation = load_mask_config(Path(sequence["propagation_config"]))
        assert set(propagation.dataset.load_sequence(sequence["name"]).annotation_paths) == set(
            sequence["anchors"]
        )
        binary = np.array(Image.open(directory / "dense_binary/000000.png"))
        assert binary[2, 4] == 0 and binary[2, 5] == 255
        assert not propagation.evaluate
        assert propagation.interpolation.acceptance_threshold is None
    with pytest.raises(FileExistsError):
        prepare(config)


def test_resume_rejects_changed_inputs(alpha_experiment):
    prepare(alpha_experiment)
    manifest = load_prepared(alpha_experiment)
    p = Path(manifest["sequences"][0]["frames"][0]["binary_mask"])
    Image.fromarray(np.zeros((12, 16), np.uint8)).save(p)
    with pytest.raises(ValueError, match="changed"):
        load_prepared(alpha_experiment)


def test_paired_propagation_worker_runs_generated_request(alpha_experiment, monkeypatch):
    pytest.importorskip("torch")
    base = alpha_experiment.source.parent
    (base / "test_propagator.py").write_text("""
from contextlib import contextmanager
import numpy as np

class Model:
    def __init__(self, checkpoint, options):
        assert checkpoint.read_bytes() == b"test backend only"

    @contextmanager
    def open(self, video):
        yield self

    def propagate(self, *, start, end, mask):
        return {i: np.where(mask, 1, -1).astype(np.float32)
                for i in range(min(start, end), max(start, end)+1)}
""")
    monkeypatch.setenv("PYTHONPATH", str(base) + os.pathsep + os.getenv("PYTHONPATH", ""))
    raw = alpha_experiment.raw
    raw["sequence"] = "static/clip"
    raw["propagation_config"]["model"] = {
        "backend": "test_propagator:Model",
        "checkpoint": str(base / "fake_checkpoint.pt"),
        "options": {},
    }
    config = parse_config(alpha_experiment.source, raw)
    prepare(config)
    propagate(config)
    run = config.output_dir / "sequences/static%2Fclip/propagation"
    assert json.loads((run / "run.json").read_text())["status"] == "completed"
    assert len(list(run.glob("interval_*/checkpoint.json"))) == 2


def test_video_settings_are_optional(alpha_experiment):
    config = alpha_experiment
    raw = {k: v for k, v in config.raw.items() if k != "video"}
    assert not parse_config(config.source, raw).video.enabled
    assert parse_config(config.source, {**raw, "video": {"enabled": True}}).video.enabled


@pytest.mark.parametrize("change", ["sequence", "order", "threshold", "failed"])
def test_prepared_run_rejects_changes(alpha_experiment, change):
    config = alpha_experiment
    prepare(config)
    if change == "failed":
        path = config.output_dir / "experiment.json"
        write_json(path, {**json.loads(path.read_text()), "status": "failed"})
    else:
        update = {
            "sequence": {"sequence": ["static/clip"]},
            "order": {"sequence": list(reversed(config.sequences))},
            "threshold": {"binary_threshold": 0.7},
        }[change]
        config = parse_config(config.source, {**config.raw, **update})
    with pytest.raises(ValueError, match="failed|changed"):
        load_prepared(config)


class SeedPropagator:
    """Real pipeline orchestration, with deterministic mask propagation for testing."""

    def open(self, video):
        from contextlib import contextmanager

        @contextmanager
        def opened():
            self.shape = video.shape
            yield self

        return opened()

    def propagate(self, *, start, end, mask):
        return {
            i: np.where(mask, 10, -10).astype(np.float32)
            for i in range(min(start, end), max(start, end) + 1)
        }


class MaskAsMatte:
    def predict(self, video, masks):
        for index, p in masks.items():
            yield MattePrediction(index, (np.asarray(Image.open(p)) > 0).astype(np.float32))


def test_paired_pipeline_same_frames_aggregates_and_cached_scoring(alpha_experiment, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(
        "ego_exo_matting.models.sam2.SAM2Propagator", lambda config: SeedPropagator()
    )
    monkeypatch.setattr(
        "ego_exo_matting.experiment.environment_info", lambda: {"test_backend": True}
    )
    config = alpha_experiment
    prepare(config)
    for sequence in load_prepared(config)["sequences"]:
        run_experiment(load_mask_config(Path(sequence["propagation_config"])))

    # Exercise the actual request assembly and worker, substituting only the model.
    def worker(command, log):
        run_worker(Path(command[-1]), MaskAsMatte())

    monkeypatch.setattr("ego_exo_matting.matting.experiment._subprocess", worker)
    predict(config)
    for path in (config.output_dir / "requests").glob("*.json"):
        request = json.loads(path.read_text())
        assert not any("alpha" in f for s in request["sequences"] for f in s["frames"])
        assert all(
            set(s["masks"]) == {"dense_gt", "sparse_propagated"} for s in request["sequences"]
        )
    before = {p: sha256(p) for p in (config.output_dir / "predictions").rglob("*.npz")}
    report = evaluate(config)
    assert report["paired_frames_per_model"] == 5
    assert report["sequence_count"] == 2
    assert len(report["sequences"]) == 4
    per_sequence = [r["sad"] for r in report["sequences"] if r["arm"] == "dense_gt"]
    aggregate = report["aggregates"]["model_a"]
    assert aggregate["sequence_mean"]["dense_gt"]["sad"] == pytest.approx(sum(per_sequence) / 2)
    assert aggregate["frame_mean"]["dense_gt"]["sad"] == pytest.approx(
        (2 * per_sequence[0] + 3 * per_sequence[1]) / 5
    )
    assert aggregate["sequence_mean"] != aggregate["frame_mean"]
    for weighting in ("sequence_mean", "frame_mean"):
        assert all(
            v == 0
            for v in report["aggregates"]["model_a"][weighting]["sparse_minus_dense"].values()
        )
    assert {p: sha256(p) for p in before} == before
    predict(config)  # Completed predictions are reused.
    # A second model reuses all preparation/propagation and preserves model A.
    second = {**config.models[0], "id": "model_b"}
    new_raw = {**config.raw, "models": [*config.raw["models"], second]}
    multi = replace(config, raw=new_raw, models=(*config.models, second))
    predict(multi)
    assert {p: sha256(p) for p in before} == before
    assert set(evaluate(multi)["aggregates"]) == {"model_a", "model_b"}
    missing = next(iter(before))
    missing.unlink()
    with pytest.raises(ValueError, match="alpha files"):
        evaluate(config)


@pytest.mark.parametrize("behavior", ["missing", "duplicate", "nan"])
def test_worker_detects_invalid_outputs_and_records_failure(alpha_experiment, behavior):
    config = alpha_experiment
    sequence = config.dataset.load_sequence(config.sequences[0])
    frame = sequence.video.frames[0]
    directory = config.output_dir.parent
    request = {
        "model": config.models[0],
        "seed": 0,
        "output_dir": str(directory / "worker"),
        "sequences": [
            {
                "name": "example",
                "key": "example",
                "frames": [{"id": frame.id, "image": str(frame.image_path), "timestamp": 0}],
                "masks": {"dense_gt": {"0": str(sequence.alpha_paths[0])}},
            }
        ],
    }
    path = directory / "request.json"
    write_json(path, request)

    class Broken:
        def predict(self, video, masks):
            if behavior == "missing":
                return
            alpha = np.zeros(video.shape, np.float32)
            if behavior == "nan":
                alpha[0, 0] = np.nan
            yield MattePrediction(0, alpha)
            yield MattePrediction(0, alpha)

    with pytest.raises(ValueError):
        run_worker(path, Broken())
    assert json.loads((directory / "worker/job.json").read_text())["status"] == "failed"


def test_videomatte_adapter_matches_frame_identity(tmp_path):
    root = tmp_path / "videomatte_static/0000"
    (root / "com").mkdir(parents=True)
    (root / "pha").mkdir()
    for index in range(3):
        Image.new("RGB", (16, 12)).save(root / f"com/{index:04d}.png")
        Image.new("L", (16, 12)).save(root / f"pha/{index:04d}.png")
    dataset = VideoMatteDataset(tmp_path, partitions=["videomatte_static"], fps=30)
    assert dataset.sequence_names == ("videomatte_static/0000",)
    assert dataset.load_sequence(dataset.sequence_names[0]).video.frames[2].timestamp == 2 / 30
    (root / "pha/0002.png").rename(root / "pha/0003.png")
    with pytest.raises(ValueError, match="identities"):
        dataset.load_sequence(dataset.sequence_names[0])


def test_common_matting_cli_restarts_interrupted_arm(alpha_experiment, monkeypatch):
    import shutil

    pytest.importorskip("torch")
    from ego_exo_matting.commands import main

    base = alpha_experiment.source.parent
    raw = dict(alpha_experiment.raw)
    raw.pop("output_dir")
    spec = {"name": "paired", "type": "matting", "run_id": "test", "settings": raw}
    path = base / "config.yaml"
    write_json(path, spec)
    env = base / "local.yaml"
    env.write_text("outputs: out\nscratch: tmp\n")
    args = ["run", str(path), "--env", str(env)]
    root = base / "out/paired/test"
    monkeypatch.setattr("ego_exo_matting.models.sam2.SAM2Propagator", lambda cfg: SeedPropagator())
    monkeypatch.setattr("ego_exo_matting.experiment.environment_info", lambda: {})
    calls = []

    class InterruptOnce(MaskAsMatte):
        def predict(self, video, masks):
            calls.append(video.name)
            for item in super().predict(video, masks):
                yield item
                if len(calls) == 2:
                    raise RuntimeError("timeout")

    def worker(command, log):
        request = Path(command[-1])
        if "ego_exo_matting.matting.worker" in command:
            run_worker(request, InterruptOnce(), resume="--resume" in command)
        else:
            run_experiment(load_mask_config(request), resume="--resume" in command)

    monkeypatch.setattr("ego_exo_matting.matting.experiment._subprocess", worker)
    with pytest.raises(RuntimeError, match="timeout"):
        main(args)
    assert len(list(root.glob("predictions/*/*/*/checkpoint.json"))) == 1
    main([*args, "--resume"])
    assert len(calls) == 5
    main(["evaluate", str(root)])
    report = json.loads((root / "evaluation/summary.json").read_text())
    assert report["paired_frames_per_model"] == 5
    if shutil.which("ffmpeg"):
        main(
            [
                "render",
                str(root),
                "--sequence",
                "static/clip",
                "--model",
                "model_a",
                "--panels",
                "gt_alpha",
                "dense_alpha",
                "alpha",
                "cutout",
            ]
        )
        assert len(list(root.glob("visualizations/**/*.mp4"))) == 1


def test_mask_study_paired_scores_direct_binary_and_resume(alpha_experiment, monkeypatch):
    import csv

    pytest.importorskip("torch")
    monkeypatch.setattr("ego_exo_matting.models.sam2.SAM2Propagator", lambda cfg: SeedPropagator())
    monkeypatch.setattr("ego_exo_matting.experiment.environment_info", lambda: {})
    _, study, _ = resolve(ROOT / "configs/experiments/videomatte_imperfections.yaml", "local")
    _, baseline, _ = resolve(ROOT / "configs/experiments/videomatte.yaml", "local")
    settings = study["settings"]
    assert {k: v for k, v in settings.items() if k != "mask_study"} == {
        **baseline["settings"],
        "output_dir": settings["output_dir"],
    }
    config = parse_config(
        alpha_experiment.source, {**alpha_experiment.raw, "mask_study": settings["mask_study"]}
    )
    prepare(config)
    manifest = load_prepared(config)
    for sequence in manifest["sequences"]:
        run_experiment(load_mask_config(Path(sequence["propagation_config"])))

    class ZeroMatte:
        def predict(self, video, masks):
            for index in masks:
                yield MattePrediction(index, np.zeros(video.shape, np.float32))

    def worker(command, log):
        run_worker(Path(command[-1]), ZeroMatte())

    monkeypatch.setattr("ego_exo_matting.matting.experiment._subprocess", worker)
    predict(config)
    output = config.output_dir / "evaluation"
    report = evaluate(config, resume=True)
    with (output / "frame_scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 * 12
    assert len(report["sequences"]) == 2 * 12
    assert len(list((config.output_dir / "predictions").rglob("checkpoint.json"))) == 2 * 11
    assert len((output / "aggregate_scores.csv").read_text().splitlines()) == 1 + 2 * 12
    for sequence in manifest["sequences"]:
        for index in sequence["evaluation_indices"]:
            arms = {
                r["arm"]: r
                for r in rows
                if r["sequence"] == sequence["name"] and int(r["frame_index"]) == index
            }
            assert set(arms) == {*config.prediction_arms, "propagated_binary"}
            direct, sparse = arms["propagated_binary"], arms["sparse_propagated"]
            for field in ("mask_iou", "boundary_f"):
                assert float(arms["dense_gt"][field]) == 1
                assert direct[field] == sparse[field]
            reference = config.dataset.load_sequence(sequence["name"]).load_alpha(index)
            expected = MattingMetrics(config.metrics)(
                (reference > 0.5).astype(np.float32), reference
            )
            for key, value in expected.items():
                assert float(direct[key]) == pytest.approx(value)
            assert float(sparse["sad"]) > float(direct["sad"])
            for name in config.mask_study.arms:
                if name.startswith("cutout"):
                    assert float(arms[name]["mask_iou"]) == pytest.approx(
                        1 - float(arms[name]["removed_fraction"])
                    )
                else:
                    assert float(arms[name]["radius_px"]) >= 0
    monkeypatch.setattr(MattingMetrics, "__call__", lambda *args: pytest.fail("rescored"))
    assert evaluate(config, resume=True) == report
    path = Path(next(iter(manifest["sequences"][0]["frames"][1]["variants"].values()))["path"])
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed guidance mask"):
        evaluate(config, resume=True)


def test_shared_image_worker_resumes_only_incomplete_sequences(alpha_experiment):
    config = alpha_experiment
    prepare(config)
    items = []
    for sequence in load_prepared(config)["sequences"]:
        masks = {i: sequence["frames"][i]["binary_mask"] for i in sequence["covered_indices"]}
        items.append(
            {
                "name": sequence["name"],
                "key": sequence["key"],
                "frames": [
                    {k: f[k] for k in ("id", "timestamp", "image")} for f in sequence["frames"]
                ],
                "masks": {"first": masks, "second": masks},
            }
        )
    request = config.output_dir / "shared.json"
    target = config.output_dir / "shared"
    write_json(
        request,
        {
            "sequences": items,
            "model": config.models[0],
            "output_dir": str(target),
            "seed": config.seed,
            "share_image_features": True,
        },
    )
    calls = []

    class SharedModel:
        def predict_guidance(self, video, group):
            calls.append(video.name)
            assert set(group) == {"first", "second"}
            for index in group["first"]:
                for arm in group:
                    yield arm, MattePrediction(index, np.zeros(video.shape, np.float32))
                    if len(calls) == 2:
                        raise RuntimeError("timeout")

    with pytest.raises(RuntimeError, match="timeout"):
        run_worker(request, SharedModel())
    assert len(list(target.glob("*/*/checkpoint.json"))) == 2
    run_worker(request, SharedModel(), resume=True)
    assert calls == [config.sequences[0], config.sequences[1], config.sequences[1]]
    assert len(list(target.glob("*/*/checkpoint.json"))) == 4


def test_cli_limit_videos_freezes_order_and_isolates_outputs(alpha_experiment, monkeypatch, capsys):
    from ego_exo_matting.commands import main

    base = alpha_experiment.source.parent
    settings = dict(alpha_experiment.raw)
    settings.pop("output_dir")
    settings["sequence"] = ["motion/clip", "static/clip"]
    path = base / "config.yaml"
    write_json(path, {"name": "paired", "type": "matting", "run_id": "test", "settings": settings})
    env = base / "local.yaml"
    env.write_text("outputs: out\nscratch: tmp\n")
    args = [str(path), "--env", str(env)]
    main(["validate", *args, "--limit-videos", "1"])
    plan = json.loads(capsys.readouterr().out)
    assert [s["name"] for s in plan["plan"]] == ["motion/clip"]
    assert Path(plan["directory"]) == base / "out/paired/test_first_1"

    calls = []
    monkeypatch.setattr(
        "ego_exo_matting.runs.execute", lambda root, spec, *a, **kw: calls.append((root, spec))
    )
    main(["run", *args, "--limit-videos", "1", "--resume"])
    root, spec = calls[-1]
    assert str(root) == spec["settings"]["output_dir"] == plan["directory"]
    assert spec["settings"]["sequence"] == ["motion/clip"]
    assert spec["run_id"] == root.name == "test_first_1"
    main(["run", *args, "--limit-videos", "1", "--run-id", "custom"])
    assert calls[-1][0].name == "custom"
    main(["run", *args])
    assert calls[-1][0].name == "test"
    assert calls[-1][1]["settings"]["sequence"] == settings["sequence"]
    for invalid in ("0", "-1", "3", "1.5"):
        with pytest.raises(SystemExit, match="2"):
            main(["run", *args, "--limit-videos", invalid])
    assert len(calls) == 3
