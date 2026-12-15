"""Summarize saved interpolation metrics without loading a model or dataset."""

import csv
import json
import math
from pathlib import Path

from .artifacts import write_csv, write_json

METHODS = ("forward", "backward", "fused")
STRATEGY_METHODS = {
    "fused": METHODS,
    "forward": ("forward", "fused"),
    "backward": ("backward", "fused"),
    "skipped": (),
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def run_paths(root: Path) -> list[tuple[Path, tuple[str, int] | None]]:
    if not (root / "batch.json").is_file():
        return [(root, None)]
    batch = _read(root / "batch.json")
    if batch["status"] != "completed" or not batch["runs"]:
        raise ValueError("The batch must be complete and contain at least one object run.")
    original_root = Path(batch["data"]["output_dir"])
    runs = []
    for entry in batch["runs"]:
        if entry["status"] != "completed":
            raise ValueError(f"Incomplete batch entry: {entry}.")
        # Resolve against the supplied root, including when a batch has been moved.
        relative = Path(entry["output_dir"]).relative_to(original_root)
        directory = (root / relative).resolve()
        if not directory.is_relative_to(root):
            raise ValueError(f"Batch entry points outside the supplied directory: {entry}.")
        runs.append((directory, (entry["sequence"], entry["object_id"])))
    return runs


def _load_object(directory: Path, expected: tuple[str, int] | None, retained_only: bool) -> dict:
    run = _read(directory / "run.json")
    if run["status"] != "completed" or not run["effective_settings"]["evaluate"]:
        raise ValueError(f"A completed run with evaluate=true is required: {directory}.")
    identity = (run["data"]["sequence"], run["data"]["object_id"])
    if expected is not None and identity != expected:
        raise ValueError(f"Object identity differs from batch.json: {directory}.")
    summary = _read(directory / "summary.json")
    total = summary["intermediate_frames"]
    retained = summary["retained_intermediate_frames"]
    if (
        type(total) is not int
        or type(retained) is not int
        or total <= 0
        or not 0 <= retained <= total
        or total != run["data"]["intermediate_frames"]
    ):
        raise ValueError(f"Invalid intermediate-frame counts: {directory}.")
    if not math.isclose(summary["coverage"], retained / total):
        raise ValueError(f"Coverage differs from the saved frame counts: {directory}.")
    if set(summary["metrics"] or {}) != set(METHODS):
        raise ValueError(f"Missing forward/backward/fused metrics: {directory}.")
    selection = "retained_frames" if retained_only else "all_frames"
    metrics = {}
    counts = {}
    for method in METHODS:
        saved = summary["metrics"][method]
        # Older runs executed all three methods on every intermediate frame.
        available = saved.get("all_count", total)
        kept = saved.get("retained_count", retained)
        if (
            type(available) is not int
            or type(kept) is not int
            or not 0 <= kept <= available <= total
            or kept > retained
            or (method == "fused" and kept != retained)
        ):
            raise ValueError(f"Invalid frame counts for {method}: {directory}.")
        counts[method] = kept if retained_only else available
        score = saved[selection]
        if counts[method] == 0:
            if score is not None:
                raise ValueError(f"Scores exist for zero {method} frames: {directory}.")
        else:
            _validate_score(score, f"{directory}, {method}")
        metrics[method] = score
    return {
        "sequence": identity[0],
        "object_id": identity[1],
        "all_frames": total,
        "retained_frames": retained,
        "scored_frames": counts["fused"],
        "method_frames": counts,
        "coverage": retained / total,
        "metrics": metrics,
        "run_dir": str(directory),
    }


def _validate_score(score: dict | None, context: str) -> dict:
    if score is None or any(
        not math.isfinite(score[key]) or not 0 <= score[key] <= 1 for key in ("j", "f", "jf")
    ):
        raise ValueError(f"Missing or invalid J/F scores: {context}.")
    if not math.isclose(score["jf"], (score["j"] + score["f"]) / 2, abs_tol=1e-12):
        raise ValueError(f"J&F differs from (J + F) / 2: {context}.")
    return score


def _mean_scores(scores: list[dict]) -> dict | None:
    if not scores:
        return None
    j, f = (math.fsum(score[key] for score in scores) / len(scores) for key in ("j", "f"))
    return {"j": j, "f": f, "jf": (j + f) / 2}


def _refilter_object(item: dict, threshold: float) -> dict:
    """Use reconstruction to select intervals, then average their saved DAVIS scores."""
    directory = Path(item["run_dir"])
    summary = _read(directory / "summary.json")
    intervals = {}
    previous_end = None
    for interval in summary["intervals"]:
        start, end = interval["start"], interval["end"]
        if (
            type(start) is not int
            or type(end) is not int
            or start < 0
            or end - start < 2
            or (previous_end is not None and start != previous_end)
        ):
            raise ValueError(f"Invalid or noncontiguous intervals: {directory}.")
        previous_end = end
        path = directory / f"interval_{start:06d}_{end:06d}" / "interval.json"
        details = _read(path)
        strategy = details.get("strategy", "fused")
        if strategy not in STRATEGY_METHODS or strategy != interval.get("strategy", "fused"):
            raise ValueError(f"Inconsistent propagation strategy: {path}.")
        reconstruction = details["reconstruction"]
        jf = None
        if strategy != "skipped":
            if reconstruction is None:
                raise ValueError(f"Reconstruction scores were not saved: {path}.")
            scores = {
                side: _validate_score(reconstruction[side], str(path))
                for side in ("left", "right", "mean")
            }
            for key in ("j", "f", "jf"):
                if not math.isclose(
                    scores["mean"][key],
                    (scores["left"][key] + scores["right"][key]) / 2,
                    abs_tol=1e-12,
                ):
                    raise ValueError(f"Reconstruction mean differs from its endpoints: {path}.")
            jf = scores["mean"]["jf"]
        if len(details["frames"]) != end - start + 1:
            raise ValueError(f"Interval frame count differs from its bounds: {path}.")
        intervals[start, end] = {
            "sequence": item["sequence"],
            "object_id": item["object_id"],
            "start": start,
            "end": end,
            "intermediate_frames": end - start - 1,
            "strategy": strategy,
            "reconstruction_jf": jf,
            "acceptance_threshold": threshold,
            "accepted": jf is not None and jf > threshold,
            "frame_ids": [frame["id"] for frame in details["frames"]],
        }
    if (
        sum(interval["intermediate_frames"] for interval in intervals.values())
        != item["all_frames"]
    ):
        raise ValueError(f"Interval counts differ from the saved evaluation: {directory}.")

    all_scores = {method: [] for method in METHODS}
    kept_scores = {method: [] for method in METHODS}
    seen = set()
    csv_path = directory / "frame_scores.csv"
    with csv_path.open(newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            start, end, index = (
                int(row[key]) for key in ("interval_start", "interval_end", "frame_index")
            )
            method = row["method"]
            interval = intervals.get((start, end))
            key = (start, end, index, method)
            if (
                row["sequence"] != item["sequence"]
                or int(row["object_id"]) != item["object_id"]
                or interval is None
                or not start < index < end
                or method not in STRATEGY_METHODS[interval["strategy"]]
                or key in seen
                or row["frame_id"] != interval["frame_ids"][index - start]
            ):
                raise ValueError(f"Invalid, duplicate, or mismatched score row: {csv_path}:{line}.")
            seen.add(key)
            score = _validate_score(
                {key: float(row[key]) for key in ("j", "f", "jf")}, f"{csv_path}:{line}"
            )
            all_scores[method].append(score)
            if interval["accepted"]:
                kept_scores[method].append(score)
    for method in METHODS:
        expected = sum(
            interval["intermediate_frames"]
            for interval in intervals.values()
            if method in STRATEGY_METHODS[interval["strategy"]]
        )
        if len(all_scores[method]) != expected or expected != item["method_frames"][method]:
            raise ValueError(f"Missing or inconsistent {method} frame scores: {csv_path}.")
        if expected == 0:
            continue
        recalculated = _mean_scores(all_scores[method])
        if any(
            not math.isclose(recalculated[key], item["metrics"][method][key], abs_tol=1e-12)
            for key in ("j", "f", "jf")
        ):
            raise ValueError(f"CSV scores differ from summary.json for {method}: {directory}.")
    retained = sum(
        interval["intermediate_frames"] for interval in intervals.values() if interval["accepted"]
    )
    return {
        **item,
        "retained_frames": retained,
        "scored_frames": retained,
        "method_frames": {method: len(kept_scores[method]) for method in METHODS},
        "coverage": retained / item["all_frames"],
        "metrics": {method: _mean_scores(kept_scores[method]) for method in METHODS},
        "intervals": [
            {key: value for key, value in interval.items() if key != "frame_ids"}
            for interval in intervals.values()
        ],
    }


def _average(objects: list[dict], *, weight_frames: bool) -> dict:
    result = {}
    for method in METHODS:
        scored = [item for item in objects if item["method_frames"][method] > 0]
        weights = [item["method_frames"][method] if weight_frames else 1 for item in scored]
        denominator = sum(weights)
        if not denominator:
            result[method] = None
            continue
        j, f = (
            math.fsum(
                item["metrics"][method][key] * weight for item, weight in zip(scored, weights)
            )
            / denominator
            for key in ("j", "f")
        )
        result[method] = {"j": j, "f": f, "jf": (j + f) / 2}
    return result


def evaluate_scores(
    run_dir: Path, *, retained_only: bool = False, acceptance_threshold: float | None = None
) -> dict:
    """Report both averaging conventions; anchors and uncovered tails remain excluded.

    Object mean: average each object's frame mean with equal weight per object.
    Frame mean: weight object means by their number of evaluated frames.
    Fully rejected objects stay in the report with null retained-only scores.
    A threshold replaces saved acceptance decisions using cached reconstruction
    scores and implies retained-only evaluation. No source artifacts are modified.
    """
    if acceptance_threshold is not None and (
        not math.isfinite(acceptance_threshold) or not 0 <= acceptance_threshold <= 1
    ):
        raise ValueError("acceptance_threshold must be finite and in [0, 1].")
    root = Path(run_dir).resolve()
    objects = [
        _load_object(path, identity, retained_only if acceptance_threshold is None else False)
        for path, identity in run_paths(root)
    ]
    identities = [(item["sequence"], item["object_id"]) for item in objects]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate video/object identities in the batch.")
    baseline = None
    if acceptance_threshold is not None:
        baseline = {
            "object_mean": _average(objects, weight_frames=False),
            "frame_mean": _average(objects, weight_frames=True),
        }
        objects = [_refilter_object(item, acceptance_threshold) for item in objects]
        retained_only = True
    total = sum(item["all_frames"] for item in objects)
    retained = sum(item["retained_frames"] for item in objects)
    first_run = _read(Path(objects[0]["run_dir"]) / "run.json")
    report = {
        "source": str(root),
        "dataset": first_run["config"]["dataset"],
        "frame_selection": "retained" if retained_only else "all",
        "score_scale": "0 to 1",
        "video_count": len({name for name, _ in identities}),
        "object_count": len(objects),
        "objects_with_scores": sum(item["scored_frames"] > 0 for item in objects),
        "all_object_frames": total,
        "retained_object_frames": retained,
        "scored_object_frames": sum(item["scored_frames"] for item in objects),
        "method_frames": {
            method: sum(item["method_frames"][method] for item in objects) for method in METHODS
        },
        "coverage": retained / total,
        "aggregation": {
            "object_mean": "equal weight per video/object pair with scored frames",
            "frame_mean": "equal weight per scored object/frame observation",
            "excluded_frames": "manual anchors, uncovered source frames and unexecuted passes",
            "fused": "final mask from the available direction(s)",
        },
        "scores": {
            "object_mean": _average(objects, weight_frames=False),
            "frame_mean": _average(objects, weight_frames=True),
        },
        "objects": objects,
    }
    if acceptance_threshold is not None:
        intervals = [interval for item in objects for interval in item["intervals"]]
        retained_intervals = sum(interval["accepted"] for interval in intervals)
        report.update(
            filter={
                "acceptance_threshold": acceptance_threshold,
                "comparison": ">",
                "score": "mean endpoint reconstruction J&F",
                "source": "saved interval.json reconstruction scores; overrides saved decisions",
            },
            interval_count=len(intervals),
            retained_interval_count=retained_intervals,
            interval_coverage=retained_intervals / len(intervals),
            unfiltered_scores=baseline,
        )
    return report


def save_score_report(output: Path, name: str, report: dict) -> None:
    """Keep per-object scores and post-hoc decisions alongside the JSON report."""
    output.mkdir(exist_ok=True)
    suffix = "" if name == "summary" else f"_{name}"
    rows = []
    for item in report["objects"]:
        for method in METHODS:
            score = item["metrics"][method] or {"j": None, "f": None, "jf": None}
            rows.append(
                {
                    "sequence": item["sequence"],
                    "object_id": item["object_id"],
                    "method": method,
                    **score,
                    "all_frames": item["all_frames"],
                    "retained_frames": item["retained_frames"],
                    "scored_frames": item["method_frames"][method],
                    "coverage": item["coverage"],
                    "run_dir": item["run_dir"],
                }
            )
    write_csv(output / f"object_scores{suffix}.csv", rows)
    if "filter" in report:
        decisions = [row for item in report["objects"] for row in item["intervals"]]
        write_csv(output / f"interval_decisions{suffix}.csv", decisions)
    write_json(output / f"{name}.json", report)
