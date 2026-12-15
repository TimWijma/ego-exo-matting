import builtins
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ego_exo_matting.evaluation import METHODS, evaluate_scores


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def saved_batch(tmp_path):
    original = Path("/original/machine/batch")
    entries = []
    for name, count, j, f in (("short", 2, 1.0, 0.5), ("long", 6, 0.0, 0.5)):
        directory = tmp_path / name / "object_1"
        score = {"j": j, "f": f, "jf": (j + f) / 2}
        write_json(
            directory / "run.json",
            {
                "status": "completed",
                "effective_settings": {"evaluate": True},
                "config": {"dataset": {"type": "manifest", "path": "test.json"}},
                "data": {"sequence": name, "object_id": 1, "intermediate_frames": count},
            },
        )
        write_json(
            directory / "summary.json",
            {
                "intermediate_frames": count,
                "retained_intermediate_frames": count,
                "coverage": 1.0,
                "metrics": {
                    method: {"all_frames": score, "retained_frames": score} for method in METHODS
                },
            },
        )
        entries.append(
            {
                "sequence": name,
                "object_id": 1,
                "status": "completed",
                "output_dir": str(original / name / "object_1"),
            }
        )
    write_json(
        tmp_path / "batch.json",
        {"status": "completed", "data": {"output_dir": str(original)}, "runs": entries},
    )
    return tmp_path


def test_object_and_frame_means_differ_with_unequal_sequence_lengths(saved_batch):
    report = evaluate_scores(saved_batch)
    assert report["video_count"] == 2
    assert report["object_count"] == 2
    assert report["scored_object_frames"] == 8
    assert report["coverage"] == 1
    for method in METHODS:
        assert report["scores"]["object_mean"][method] == {"j": 0.5, "f": 0.5, "jf": 0.5}
        assert report["scores"]["frame_mean"][method] == {"j": 0.25, "f": 0.5, "jf": 0.375}
    # Recorded paths were on another machine; the requested local root is authoritative.
    assert all(Path(item["run_dir"]).is_relative_to(saved_batch) for item in report["objects"])


def test_retained_only_keeps_fully_rejected_objects_visible_and_reports_coverage(saved_batch):
    for name, count, score in (("short", 0, None), ("long", 3, {"j": 0.8, "f": 0.6, "jf": 0.7})):
        path = saved_batch / name / "object_1/summary.json"
        summary = json.loads(path.read_text())
        summary["retained_intermediate_frames"] = count
        summary["coverage"] = count / summary["intermediate_frames"]
        for method in METHODS:
            summary["metrics"][method]["retained_frames"] = score
        write_json(path, summary)
    report = evaluate_scores(saved_batch, retained_only=True)
    assert report["object_count"] == 2
    assert report["objects_with_scores"] == 1
    assert report["scored_object_frames"] == 3
    assert report["coverage"] == 3 / 8
    assert report["objects"][0]["metrics"]["fused"] is None
    assert report["scores"]["object_mean"]["fused"]["jf"] == pytest.approx(0.7)
    assert report["scores"]["frame_mean"]["fused"]["jf"] == pytest.approx(0.7)
    assert evaluate_scores(saved_batch)["scores"]["object_mean"]["fused"]["jf"] == 0.5


@pytest.mark.parametrize(
    "problem", ["failed_batch", "failed_object", "duplicate", "identity", "missing_scores"]
)
def test_failed_missing_or_duplicate_samples_are_not_silently_excluded(saved_batch, problem):
    batch_path = saved_batch / "batch.json"
    batch = json.loads(batch_path.read_text())
    if problem == "failed_batch":
        batch["status"] = "failed"
    elif problem == "failed_object":
        batch["runs"][0]["status"] = "failed"
    elif problem == "duplicate":
        batch["runs"].append(batch["runs"][0])
    elif problem == "identity":
        batch["runs"][0]["object_id"] = 2
    else:
        (saved_batch / "short/object_1/summary.json").unlink()
    write_json(batch_path, batch)
    with pytest.raises((ValueError, FileNotFoundError)):
        evaluate_scores(saved_batch)


@pytest.mark.parametrize("problem", ["counts", "coverage", "metrics", "nan", "jf"])
def test_invalid_saved_scores_fail_with_context(saved_batch, problem):
    path = saved_batch / "short/object_1/summary.json"
    summary = json.loads(path.read_text())
    if problem == "counts":
        summary["intermediate_frames"] = 10
    elif problem == "coverage":
        summary["coverage"] = 0.5
    elif problem == "metrics":
        summary["metrics"] = None
    elif problem == "nan":
        summary["metrics"]["fused"]["all_frames"]["j"] = float("nan")
    else:
        summary["metrics"]["fused"]["all_frames"]["jf"] = 0.0
    write_json(path, summary)
    with pytest.raises(ValueError, match="short"):
        evaluate_scores(saved_batch)


def test_single_run_and_no_retained_frames_are_supported(saved_batch):
    directory = saved_batch / "short/object_1"
    report = evaluate_scores(directory)
    assert report["object_count"] == 1
    path = directory / "summary.json"
    summary = json.loads(path.read_text())
    summary.update(retained_intermediate_frames=0, coverage=0.0)
    for method in METHODS:
        summary["metrics"][method]["retained_frames"] = None
    write_json(path, summary)
    report = evaluate_scores(directory, retained_only=True)
    assert report["objects_with_scores"] == 0
    assert report["coverage"] == 0
    assert report["scores"]["object_mean"]["fused"] is None
    assert report["scores"]["frame_mean"]["fused"] is None


@pytest.fixture
def saved_frame_batch(saved_batch):
    for name in ("short", "long"):
        directory = saved_batch / name / "object_1"
        # Reconstruction ranking deliberately differs from actual intermediate accuracy.
        intervals = (
            [(0, 3, 0.85, 1.0, 0.5)]
            if name == "short"
            else [
                (0, 3, 0.84, 0.0, 0.0),
                (3, 8, 0.86, 0.75, 0.75),
            ]
        )
        rows = []
        for start, end, reconstruction_jf, j, f in intervals:
            score = {"j": reconstruction_jf, "f": reconstruction_jf, "jf": reconstruction_jf}
            write_json(
                directory / f"interval_{start:06d}_{end:06d}/interval.json",
                {
                    "frames": [{"id": f"{index:05d}"} for index in range(start, end + 1)],
                    "reconstruction": {side: score for side in ("left", "right", "mean")},
                },
            )
            for index in range(start + 1, end):
                for method in METHODS:
                    rows.append(
                        {
                            "sequence": name,
                            "object_id": 1,
                            "interval_start": start,
                            "interval_end": end,
                            "frame_index": index,
                            "frame_id": f"{index:05d}",
                            "method": method,
                            "accepted": "",
                            "j": j,
                            "f": f,
                            "jf": (j + f) / 2,
                        }
                    )
        with (directory / "frame_scores.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        path = directory / "summary.json"
        summary = json.loads(path.read_text())
        summary["intervals"] = [
            {"start": start, "end": end, "accepted": None} for start, end, *_ in intervals
        ]
        if name == "long":
            for method in METHODS:
                score = {"j": 0.5, "f": 0.5, "jf": 0.5}
                summary["metrics"][method] = {"all_frames": score, "retained_frames": score}
        write_json(path, summary)
    return saved_batch


def test_posthoc_threshold_uses_reconstruction_and_strict_comparison_without_model_imports(
    saved_frame_batch, monkeypatch
):
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        assert name.split(".")[0] not in {"torch", "sam2", "PIL"}
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    originals = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in saved_frame_batch.rglob("*")
        if path.is_file()
    }
    report = evaluate_scores(saved_frame_batch, acceptance_threshold=0.85)
    assert report["frame_selection"] == "retained"
    assert report["object_count"] == 2
    assert report["objects_with_scores"] == 1
    assert report["all_object_frames"] == 8
    assert report["retained_object_frames"] == report["scored_object_frames"] == 4
    assert report["coverage"] == 0.5
    assert report["interval_count"] == 3
    assert report["retained_interval_count"] == 1
    assert report["interval_coverage"] == 1 / 3
    assert report["filter"]["comparison"] == ">"
    assert report["objects"][0]["intervals"][0]["reconstruction_jf"] == 0.85
    assert report["objects"][0]["intervals"][0]["accepted"] is False
    assert report["objects"][0]["metrics"]["fused"] is None
    for method in METHODS:
        assert report["scores"]["object_mean"][method] == {"j": 0.75, "f": 0.75, "jf": 0.75}
        assert report["scores"]["frame_mean"][method] == {"j": 0.75, "f": 0.75, "jf": 0.75}
        assert report["unfiltered_scores"]["object_mean"][method]["jf"] == 0.625
        assert report["unfiltered_scores"]["frame_mean"][method]["jf"] == 0.5625
    assert all(
        hashlib.sha256(path.read_bytes()).hexdigest() == digest
        for path, digest in originals.items()
    )


def test_posthoc_threshold_replaces_saved_decisions_instead_of_intersecting_them(saved_frame_batch):
    for name in ("short", "long"):
        path = saved_frame_batch / name / "object_1/summary.json"
        summary = json.loads(path.read_text())
        summary.update(retained_intermediate_frames=0, coverage=0.0)
        for interval in summary["intervals"]:
            interval["accepted"] = False
        for method in METHODS:
            summary["metrics"][method]["retained_frames"] = None
        write_json(path, summary)
    report = evaluate_scores(saved_frame_batch, retained_only=True, acceptance_threshold=0.85)
    assert report["retained_object_frames"] == 4


def test_posthoc_threshold_can_reject_every_interval(saved_frame_batch):
    report = evaluate_scores(saved_frame_batch, acceptance_threshold=1.0)
    assert report["coverage"] == 0
    assert report["objects_with_scores"] == 0
    assert report["scores"]["object_mean"]["fused"] is None
    assert report["scores"]["frame_mean"]["fused"] is None


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf")])
def test_posthoc_threshold_must_be_finite_and_in_range(saved_frame_batch, threshold):
    with pytest.raises(ValueError, match="acceptance_threshold must be"):
        evaluate_scores(saved_frame_batch, acceptance_threshold=threshold)


@pytest.mark.parametrize(
    "problem",
    [
        "missing_reconstruction",
        "bad_mean",
        "missing_row",
        "duplicate_row",
        "anchor_row",
        "wrong_id",
        "bad_scores",
    ],
)
def test_posthoc_filter_rejects_missing_or_inconsistent_stats(saved_frame_batch, problem):
    directory = saved_frame_batch / "short/object_1"
    path = directory / "interval_000000_000003/interval.json"
    details = json.loads(path.read_text())
    if problem == "missing_reconstruction":
        details["reconstruction"] = None
    elif problem == "bad_mean":
        details["reconstruction"]["mean"] = {"j": 0.9, "f": 0.9, "jf": 0.9}
    else:
        csv_path = directory / "frame_scores.csv"
        with csv_path.open() as stream:
            rows = list(csv.DictReader(stream))
        if problem == "missing_row":
            rows.pop()
        elif problem == "duplicate_row":
            rows.append(rows[0])
        elif problem == "anchor_row":
            rows[0]["frame_index"] = "0"
        elif problem == "wrong_id":
            rows[0]["frame_id"] = "other"
        else:
            rows[0].update(j="0.0", jf="0.25")
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(path, details)
    with pytest.raises(ValueError, match="short"):
        evaluate_scores(saved_frame_batch, acceptance_threshold=0.85)


def test_posthoc_cli_exports_separate_reports_and_interval_decisions(saved_frame_batch, tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    predictions = root / "predictions"
    predictions.mkdir()
    for entry in ("short", "long", "batch.json"):
        (saved_frame_batch / entry).rename(predictions / entry)
    config = root / "config.json"
    write_json(config, {"type": "propagation", "settings": {"evaluate": True}})
    write_json(
        root / "run.json", {"config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()}
    )
    output = root / "evaluation"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ego_exo_matting",
            "evaluate",
            str(root),
            "--acceptance-threshold",
            "0.85",
        ],
        check=True,
    )
    report = json.loads((output / "threshold_0.85.json").read_text())
    assert report["retained_interval_count"] == 1
    assert report["interval_count"] == 3
    assert report["unfiltered_scores"] != report["scores"]
    assert not (output / "summary.json").exists()
    with (output / "object_scores_threshold_0.85.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert all(row["j"] == "" for row in rows if row["sequence"] == "short")
    with (output / "interval_decisions_threshold_0.85.csv").open() as stream:
        decisions = list(csv.DictReader(stream))
    assert len(decisions) == 3
    assert [row["accepted"] for row in decisions] == ["False", "False", "True"]
