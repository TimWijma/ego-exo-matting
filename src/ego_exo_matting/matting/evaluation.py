"""Score paired saved alpha predictions; no model, RGB decoding or inference needed."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ego_exo_matting.artifacts import sha256, write_json
from ego_exo_matting.datasets.alpha import load_alpha

from .config import MattingExperimentConfig
from .experiment import load_prepared
from .metrics import MattingMetrics

METRICS = ("sad", "mse", "grad", "conn")
ARMS = ("dense_gt", "sparse_propagated")


def _means(rows):
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}


def evaluate(config: MattingExperimentConfig) -> dict:
    manifest = load_prepared(config)
    scorer = MattingMetrics(config.metrics)
    rows = []
    per_sequence = []
    for model in config.models:
        root = config.output_dir / "predictions" / model["id"]
        job = json.loads((root / "job.json").read_text())
        request_path = config.output_dir / "requests" / f"{model['id']}.json"
        if (
            job["status"] != "completed"
            or job["model"] != model
            or job["request_sha256"] != sha256(request_path)
        ):
            raise ValueError(f"Incomplete/incompatible model output: {root}")
        request = json.loads(request_path.read_text())
        for path, digest in request["input_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Model input changed since prediction: {path}")
        index_entries = {(entry["sequence"], entry["arm"]): entry for entry in job["predictions"]}
        if len(index_entries) != len(manifest["sequences"]) * 2:
            raise ValueError("Missing/duplicate prediction index entries.")
        for sequence in manifest["sequences"]:
            frame_rows = {arm: [] for arm in ARMS}
            for arm in ARMS:
                entry = index_entries[(sequence["name"], arm)]
                if (
                    entry["key"] != sequence["key"]
                    or entry["frame_indices"] != sequence["covered_indices"]
                ):
                    raise ValueError(
                        "Prediction frame identities do not match the paired protocol."
                    )
                directory = root / sequence["key"] / arm
                expected = {f"{index:06d}.npz" for index in sequence["covered_indices"]}
                if {p.name for p in directory.iterdir()} != expected:
                    raise ValueError(f"Missing/unexpected predicted alpha files: {directory}")
            # Load each reference once. GT alpha never enters either model worker.
            for index in sequence["evaluation_indices"]:
                frame = sequence["frames"][index]
                # Shape comes from the prepared source, never from a resized prediction.
                shape = tuple(sequence["shape"])
                reference = load_alpha(Path(frame["alpha"]), shape)
                for arm in ARMS:
                    path = root / sequence["key"] / arm / f"{index:06d}.npz"
                    with np.load(path, allow_pickle=False) as saved:
                        if set(saved.files) != {"alpha"}:
                            raise ValueError(f"Expected a single float alpha array: {path}")
                        scores = scorer(saved["alpha"], reference)
                    row = {
                        "model": model["id"],
                        "sequence": sequence["name"],
                        "arm": arm,
                        "frame_index": index,
                        "frame_id": frame["id"],
                        **scores,
                    }
                    frame_rows[arm].append(row)
                    rows.append(row)
            for arm in ARMS:
                per_sequence.append(
                    {
                        "model": model["id"],
                        "sequence": sequence["name"],
                        "arm": arm,
                        "frame_count": len(frame_rows[arm]),
                        **_means(frame_rows[arm]),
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
                    [row for row in source if row["model"] == model["id"] and row["arm"] == arm]
                )
                for arm in ARMS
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
    output = config.output_dir / "matting_scores"
    output.mkdir(exist_ok=True)
    for name, items in (("frame_scores.csv", rows), ("sequence_scores.csv", per_sequence)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    write_json(output / "summary.json", report)
    return report
