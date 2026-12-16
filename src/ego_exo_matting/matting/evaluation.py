"""Score paired saved alpha predictions; no model, RGB decoding or inference needed."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ego_exo_matting.artifacts import read_json, sha256, write_csv, write_json
from ego_exo_matting.datasets import ObjectMask
from ego_exo_matting.datasets.alpha import load_alpha
from ego_exo_matting.metrics import score_mask

from .base import load_binary
from .config import MattingExperimentConfig
from .experiment import load_prepared
from .metrics import MattingMetrics
from .outputs import load_prediction, prediction_root

METRICS = ("sad", "mse", "grad", "conn")
MASK_METRICS = ("mask_iou", "boundary_f")
BINARY_ARM = "propagated_binary"


def _means(rows, metrics):
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in metrics}


def _score_sequence(config, scorer, root, sequence, masks):
    shape = tuple(sequence["shape"])
    tolerance = config.propagation_config["interpolation"]["boundary_tolerance"]
    for index in sequence["evaluation_indices"]:
        frame = sequence["frames"][index]
        reference = load_alpha(Path(frame["alpha"]), shape)
        if config.mask_study:
            dense = load_binary(Path(frame["binary_mask"]), shape)
            original = ObjectMask(dense, np.zeros_like(dense))
        for arm in config.prediction_arms:
            path = root / sequence["key"] / arm / f"{index:06d}.npz"
            row = {
                "model": root.name,
                "sequence": sequence["name"],
                "arm": arm,
                "frame_index": index,
                "frame_id": frame["id"],
            }
            if config.mask_study:
                # Read the exact, hash-verified input supplied to this model.
                mask = (
                    dense if arm == "dense_gt" else load_binary(Path(masks[arm][str(index)]), shape)
                )
                score = score_mask(mask, original, boundary_tolerance=tolerance)
                variant = frame.get("variants", {}).get(arm, {})
                row.update(
                    timestamp=frame["timestamp"],
                    prediction_source="matting",
                    mask_iou=score.j,
                    boundary_f=score.f,
                    target_iou=variant.get("target_iou"),
                    radius_px=variant.get("radius_px"),
                    target_fraction=variant.get("target_fraction"),
                    removed_pixels=variant.get("removed_pixels"),
                    removed_fraction=variant.get("removed_fraction"),
                )
            yield {**row, **scorer(load_prediction(path, shape), reference)}
            if config.mask_study and arm == "sparse_propagated":
                yield {
                    **row,
                    "arm": BINARY_ARM,
                    "prediction_source": "binary",
                    **scorer(mask.astype(np.float32), reference),
                }


def _sequence_rows(config, scorer, root, sequence, masks, identity, resume):
    if not config.mask_study:
        return _score_sequence(config, scorer, root, sequence, masks)

    # The checked job binds inputs, model settings and output hashes. Bind the
    # score cache to the reference manifest, metric settings and sequence too.
    path = config.output_dir / "evaluation" / "checkpoints" / root.name / f"{sequence['key']}.json"
    key = {**identity, "sequence": sequence["name"]}

    def digest(rows):
        return hashlib.sha256(json.dumps([key, rows], allow_nan=False).encode()).hexdigest()

    if resume and path.exists():
        saved = read_json(path)
        if saved["sha256"] != digest(saved["rows"]):
            raise ValueError(f"Changed evaluation inputs or scores: {path}")
        return saved["rows"]
    rows = list(_score_sequence(config, scorer, root, sequence, masks))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"sha256": digest(rows), "rows": rows})
    return rows


def evaluate(config: MattingExperimentConfig, *, resume=False) -> dict:
    manifest = load_prepared(config)
    scorer = MattingMetrics(config.metrics)
    arms = config.prediction_arms
    metrics = METRICS
    if config.mask_study:
        arms = (*arms, BINARY_ARM)
        metrics = (*metrics, *MASK_METRICS)
    rows = []
    per_sequence = []
    for model in config.models:
        root = prediction_root(config.output_dir, model, manifest, arms=config.prediction_arms)
        requests = {}
        identity = {}
        if config.mask_study:
            identity = {
                "job": sha256(root / "job.json"),
                "manifest": sha256(config.output_dir / "experiment.json"),
                "metrics": asdict(config.metrics),
            }
            request = read_json(config.output_dir / "requests" / f"{model['id']}.json")
            requests = {item["key"]: item["masks"] for item in request["sequences"]}
        for sequence in manifest["sequences"]:
            frame_rows = {arm: [] for arm in arms}
            for row in _sequence_rows(
                config, scorer, root, sequence, requests.get(sequence["key"]), identity, resume
            ):
                frame_rows[row["arm"]].append(row)
                rows.append(row)
            for arm in arms:
                per_sequence.append(
                    {
                        "model": model["id"],
                        "sequence": sequence["name"],
                        "arm": arm,
                        "frame_count": len(frame_rows[arm]),
                        **_means(frame_rows[arm], metrics),
                    }
                )
            print(
                f"Scored {model['id']}: {sequence['name']} "
                f"({len(sequence['evaluation_indices'])} paired frames)",
                flush=True,
            )
    aggregates = {}
    for model in config.models:
        aggregates[model["id"]] = {}
        for weighting, source in (("sequence_mean", per_sequence), ("frame_mean", rows)):
            means = {
                arm: _means(
                    [row for row in source if row["model"] == model["id"] and row["arm"] == arm],
                    metrics,
                )
                for arm in arms
            }
            aggregates[model["id"]][weighting] = {
                **means,
                "sparse_minus_dense": {
                    name: means["sparse_propagated"][name] - means["dense_gt"][name]
                    for name in METRICS
                },
            }
    report = {
        "status": "completed",
        "config": config.raw,
        "protocol": manifest["protocol"],
        "sequence_count": len(manifest["sequences"]),
        "paired_frames_per_model": sum(len(s["evaluation_indices"]) for s in manifest["sequences"]),
        "metric_parameters": asdict(config.metrics),
        "metric_region": "full image; no GT-derived trimap or boundary restriction",
        "gradient_definition": "RVM: normalized Gaussian derivative magnitude; per-image minmax",
        "connectivity_definition": "largest 4-connected intersection; phi transform",
        "aggregation": "mean per frame, then either equal sequence means or equal frame weights",
        "delta_definition": (
            "sparse_propagated minus dense_gt on identical frames; not additive error attribution"
        ),
        "aggregates": aggregates,
        "sequences": per_sequence,
    }
    output = config.output_dir / "evaluation"
    output.mkdir(exist_ok=True)
    if config.mask_study:
        report["mask_metrics"] = {
            "reference": "dense_gt",
            "definition": "DAVIS J (mask_iou) and F (boundary_f) on binary inputs",
            "boundary_tolerance": config.propagation_config["interpolation"]["boundary_tolerance"],
            "propagated_binary": "sparse_propagated input as float 0/1, without matting",
        }
        write_csv(
            output / "aggregate_scores.csv",
            [
                {"model": model, "weighting": weighting, "arm": arm, **means[arm]}
                for model, result in aggregates.items()
                for weighting, means in result.items()
                for arm in arms
            ],
        )
    for name, items in (("frame_scores.csv", rows), ("sequence_scores.csv", per_sequence)):
        write_csv(output / name, items)
    write_json(output / "summary.json", report)
    return report
