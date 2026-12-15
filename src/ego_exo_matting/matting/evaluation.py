"""Score paired saved alpha predictions; no model, RGB decoding or inference needed."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from ego_exo_matting.artifacts import write_csv, write_json
from ego_exo_matting.datasets.alpha import load_alpha

from .config import MattingExperimentConfig
from .experiment import load_prepared
from .metrics import MattingMetrics
from .outputs import ARMS, load_prediction, prediction_root

METRICS = ("sad", "mse", "grad", "conn")


def _means(rows):
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}


def evaluate(config: MattingExperimentConfig, *, output: Path | None = None) -> dict:
    manifest = load_prepared(config)
    scorer = MattingMetrics(config.metrics)
    rows = []
    per_sequence = []
    for model in config.models:
        root = prediction_root(config.output_dir, model, manifest)
        for sequence in manifest["sequences"]:
            frame_rows = {arm: [] for arm in ARMS}
            # Load each reference once. GT alpha never enters either model worker.
            for index in sequence["evaluation_indices"]:
                frame = sequence["frames"][index]
                # Shape comes from the prepared source, never from a resized prediction.
                shape = tuple(sequence["shape"])
                reference = load_alpha(Path(frame["alpha"]), shape)
                for arm in ARMS:
                    path = root / sequence["key"] / arm / f"{index:06d}.npz"
                    scores = scorer(load_prediction(path, shape), reference)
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
    output = output or config.output_dir / "matting_scores"
    output.mkdir(exist_ok=True)
    for name, items in (("frame_scores.csv", rows), ("sequence_scores.csv", per_sequence)):
        write_csv(output / name, items)
    write_json(output / "summary.json", report)
    return report
