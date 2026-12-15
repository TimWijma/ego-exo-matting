"""Run single-video or batch experiments through the same dataset/model interfaces."""

import json
import random
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .artifacts import environment_info, read_json, sha256, write_csv, write_json
from .checkpoints import commit_interval, frame_manifest, restore
from .config import ExperimentConfig
from .datasets import AnnotatedSequence, DAVISDataset, ManifestDataset
from .interpolation import InterpolationResult, interpolate_interval
from .metrics import MaskScore, mean_score, score_mask
from .models.base import PropagationModel
from .models.factory import AdapterConfig, build_model


@dataclass(frozen=True)
class _PreparedRun:
    config: ExperimentConfig
    sequence: AnnotatedSequence
    anchors: tuple[int, ...]
    info: dict


def prepare(config: ExperimentConfig) -> tuple[AnnotatedSequence, tuple[int, ...], dict]:
    """Validate requested labels before loading a model or creating an output directory."""
    job = _prepare_run(config)
    return job.sequence, job.anchors, job.info


def _prepare_run(
    config: ExperimentConfig, sequence: AnnotatedSequence | None = None
) -> _PreparedRun:
    if not isinstance(config.sequence, str) or type(config.object_id) is not int:
        raise ValueError("prepare requires one sequence/object; use prepare_batch for selections.")
    if sequence is None:
        sequence = config.dataset.load_sequence(config.sequence)
    anchors = config.anchor_indices(len(sequence.video.frames))
    empty_anchors = []
    void_anchors = []
    for index in anchors:
        anchor = sequence.load_mask(index, config.object_id)
        if anchor.void.any():
            if config.interpolation.anchor_void_policy == "error":
                raise ValueError(
                    f"Sequence {config.sequence!r}, object {config.object_id}, anchor {index} "
                    "contains void pixels; an explicit prompting policy is required."
                )
            void_anchors.append({"frame_index": index, "void_pixels": int(anchor.void.sum())})
        if not (anchor.foreground & ~anchor.void).any():
            if not config.interpolation.allow_empty_anchors:
                raise ValueError(
                    f"Sequence {config.sequence!r}, object {config.object_id}, anchor {index} "
                    "is empty; set interpolation.allow_empty_anchors=true to propagate it."
                )
            empty_anchors.append(index)
    if len(empty_anchors) == len(anchors) and config.object_id not in sequence.object_ids():
        raise ValueError(
            f"Sequence {config.sequence!r} has no annotations for object ID {config.object_id}."
        )
    if config.evaluate:
        missing = [
            index
            for index in range(anchors[0], anchors[-1] + 1)
            if index not in sequence.annotation_paths
        ]
        if missing:
            raise ValueError(
                f"Sequence {config.sequence!r}: dense evaluation was requested "
                f"but annotations are missing at {missing}. "
                "Set evaluate=false to generate masks from sparse annotations."
            )
    uncovered = list(range(anchors[0])) + list(range(anchors[-1] + 1, len(sequence.video.frames)))
    info = {
        "sequence": config.sequence,
        "object_id": config.object_id,
        "total_frames": len(sequence.video.frames),
        "anchors": list(anchors),
        "empty_anchor_indices": empty_anchors,
        "void_anchors": void_anchors,
        "intervals": len(anchors) - 1,
        "intermediate_frames": anchors[-1] - anchors[0] - len(anchors) + 1,
        "uncovered_frame_indices": uncovered,
        "output_dir": str(config.output_dir),
    }
    return _PreparedRun(config, sequence, anchors, info)


def _prepare_jobs(config: ExperimentConfig) -> tuple[_PreparedRun, ...]:
    jobs = []
    for item in config.sequence_configs():
        sequence = item.dataset.load_sequence(item.sequence)
        for object_id in item.selected_objects(sequence):
            output = item.output_dir / f"object_{object_id}" if config.is_batch else item.output_dir
            job_config = replace(item, object_id=object_id, output_dir=output)
            jobs.append(_prepare_run(job_config, sequence))
    return tuple(jobs)


def _batch_info(config: ExperimentConfig, jobs: tuple[_PreparedRun, ...]) -> dict:
    return {
        "output_dir": str(config.output_dir),
        "sequence_count": len(config.selected_sequences()),
        "run_count": len(jobs),
        "runs": [job.info for job in jobs],
    }


def prepare_batch(config: ExperimentConfig) -> dict:
    """Validate every selected video/object without torch/SAM 2 or writing outputs."""
    return _batch_info(config, _prepare_jobs(config))


def _evaluate_interval(
    sequence: AnnotatedSequence,
    result: InterpolationResult,
    start: int,
    end: int,
    config: ExperimentConfig,
) -> list[dict]:
    rows = []
    predictions = {
        "forward": result.forward_logits > config.interpolation.logit_threshold,
        "backward": result.backward_logits > config.interpolation.logit_threshold,
        "fused": result.masks,
    }
    for local_index in range(1, end - start):
        global_index = start + local_index
        # Withheld masks are used for scoring only after propagation/reconstruction.
        # Object enumeration may previously have read instance IDs, never mask prompts.
        reference = sequence.load_mask(global_index, config.object_id)
        for method, masks in predictions.items():
            score = score_mask(
                masks[local_index],
                reference,
                boundary_tolerance=config.interpolation.boundary_tolerance,
            )
            rows.append(
                {
                    "sequence": config.sequence,
                    "object_id": config.object_id,
                    "interval_start": start,
                    "interval_end": end,
                    "frame_index": global_index,
                    "frame_id": sequence.video.frames[global_index].id,
                    "method": method,
                    "accepted": result.accepted,
                    **score.to_dict(),
                }
            )
    return rows


def _summarize(rows: list[dict]) -> dict:
    result = {}
    for method in ("forward", "backward", "fused"):
        method_rows = [row for row in rows if row["method"] == method]
        retained = [row for row in method_rows if row["accepted"] is not False]
        result[method] = {
            "all_frames": mean_score(
                [MaskScore(row["j"], row["f"]) for row in method_rows]
            ).to_dict(),
            "retained_frames": (
                mean_score([MaskScore(row["j"], row["f"]) for row in retained]).to_dict()
                if retained
                else None
            ),
        }
    return result


def _seed_random_generators(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _create_output_directory(config: ExperimentConfig, *, overwrite: bool, resume: bool) -> None:
    output = config.output_dir
    exists = output.exists()
    # A kill may occur between mkdir and publishing the first run metadata.
    if resume and output.is_dir() and not any(output.iterdir()):
        return
    if overwrite:
        configured = config.source.parent / config.raw["output_dir"]
        if output.is_symlink() or (configured.is_symlink() and configured.resolve() == output):
            raise ValueError(f"Cannot overwrite a symbolic link: {configured}")
    if exists and not output.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {output}")
    if exists and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output}. Choose a fresh directory or use --overwrite."
        )
    if not config.model.checkpoint.is_file():
        raise FileNotFoundError(config.model.checkpoint)

    if exists:
        target = output.resolve()
        protected = [config.source, config.model.checkpoint, Path(__file__), Path.cwd()]
        if isinstance(config.dataset, DAVISDataset):
            root = config.dataset.root
            protected.append(root)
            for name in ("JPEGImages", "Annotations", "ImageSets"):
                data_dir = (root / name).resolve()
                if target.is_relative_to(data_dir):
                    raise ValueError(f"Cannot overwrite a DAVIS data directory: {target}")
                protected.append(data_dir)
        elif isinstance(config.dataset, ManifestDataset):
            protected.extend(config.dataset.input_paths())
        for path in protected:
            if path.is_relative_to(target) or path.resolve().is_relative_to(target):
                raise ValueError(f"Cannot overwrite {target} because it contains {path}")
        shutil.rmtree(output)
    output.mkdir(parents=True)


def run_experiment(
    config: ExperimentConfig, *, overwrite: bool = False, resume: bool = False
) -> Path:
    """Preserve the single-run layout, or resolve either list/'all' selector to a batch."""
    if resume and overwrite:
        raise ValueError("Cannot both resume and overwrite a run.")
    if config.is_batch:
        return _run_batch(config, overwrite=overwrite, resume=resume)
    return _run_sequence(config, overwrite=overwrite, resume=resume)


def _run_batch(config: ExperimentConfig, *, overwrite: bool, resume: bool) -> Path:
    run_started = perf_counter()
    print(
        "Validating selected videos, objects, and anchors before loading the model...", flush=True
    )
    jobs = _prepare_jobs(config)
    info = _batch_info(config, jobs)
    metadata = {
        "status": "running",
        "config_path": str(config.source),
        "config": config.raw,
        "data": info,
        "runs": [
            {
                "sequence": job.config.sequence,
                "object_id": job.config.object_id,
                "output_dir": str(job.config.output_dir),
                "status": "pending",
            }
            for job in jobs
        ],
    }
    manifest_path = config.output_dir / "batch.json"
    if resume and manifest_path.exists():
        previous = read_json(manifest_path)
        if previous["config"] != config.raw or previous["data"] != info:
            raise ValueError("Batch settings or selected objects changed.")
        for entry in previous["runs"]:
            if (
                entry["status"] == "completed"
                and not (Path(entry["output_dir"]) / "run.json").is_file()
            ):
                raise ValueError(f"Missing completed run: {entry}")
    else:
        _create_output_directory(config, overwrite=overwrite, resume=resume)
    write_json(manifest_path, metadata)
    current = None
    try:
        _seed_random_generators(config.seed)
        stage_started = perf_counter()
        model = build_model(config.model)
        metadata["model_load_seconds"] = perf_counter() - stage_started
        print(
            f"Propagation model loaded once for {len(jobs)} video/object runs "
            f"in {metadata['model_load_seconds']:.2f}s.",
            flush=True,
        )
        write_json(manifest_path, metadata)
        for index, (job, entry) in enumerate(zip(jobs, metadata["runs"]), start=1):
            current = entry
            current["status"] = "running"
            write_json(manifest_path, metadata)
            print(
                f"Run {index}/{len(jobs)}: {job.config.sequence}, object {job.config.object_id}",
                flush=True,
            )
            _run_sequence(job.config, model=model, prepared=job, resume=resume)
            current["status"] = "completed"
            write_json(manifest_path, metadata)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        metadata.update(status="failed", error=message)
        if current is not None:
            current.update(status="failed", error=message)
        metadata["total_seconds"] = perf_counter() - run_started
        write_json(manifest_path, metadata)
        raise
    metadata["status"] = "completed"
    metadata["total_seconds"] = perf_counter() - run_started
    write_json(manifest_path, metadata)
    print(f"Batch finished in {metadata['total_seconds']:.2f}s.", flush=True)
    return config.output_dir


def _run_sequence(
    config: ExperimentConfig,
    *,
    model: PropagationModel | None = None,
    prepared: _PreparedRun | None = None,
    overwrite: bool = False,
    resume: bool = False,
) -> Path:
    run_started = perf_counter()

    _seed_random_generators(config.seed)
    timings = {"imports_seconds": perf_counter() - run_started, "intervals": []}
    stage_started = perf_counter()
    job = prepared if prepared is not None else _prepare_run(config)
    sequence, anchors, info = job.sequence, job.anchors, job.info
    timings["prepare_seconds"] = perf_counter() - stage_started
    stage_started = perf_counter()
    metadata = {
        "status": "running",
        "method": "VISOR-inspired bidirectional propagation with timestamp-weighted logit fusion",
        "backend": config.model.backend if isinstance(config.model, AdapterConfig) else "sam2",
        "config_path": str(config.source),
        "config": config.raw,
        "effective_settings": {
            "sequence": config.sequence,
            "object_id": config.object_id,
            "anchors": anchors,
            "model": asdict(config.model),
            "interpolation": asdict(config.interpolation),
            "artifacts": asdict(config.artifacts),
            "evaluate": config.evaluate,
            "seed": config.seed,
            "output_dir": config.output_dir,
        },
        "checkpoint_sha256": sha256(config.model.checkpoint),
        "data": info,
        "frame_manifest": frame_manifest(sequence),
        "void_label": sequence.void_label,
    }
    environment = (
        environment_info(adapter=config.model.backend)
        if isinstance(config.model, AdapterConfig)
        else environment_info()
    )
    restored = {}
    if resume and (config.output_dir / "run.json").is_file():
        restored = restore(
            config.output_dir, json.loads(json.dumps(metadata, default=str)), environment
        )
        previous = read_json(config.output_dir / "run.json")
        if previous["status"] == "completed":
            reports = ["summary.json"] + (["frame_scores.csv"] if config.evaluate else [])
            for filename in reports:
                if sha256(config.output_dir / filename) != previous["report_sha256"][filename]:
                    raise ValueError(f"Changed report: {filename}")
            print(f"Verified completed run: {config.output_dir}", flush=True)
            return config.output_dir
        metadata["previous_devices"] = previous.get("previous_devices", [])
        if (config.output_dir / "environment.json").exists():
            metadata["previous_devices"].append(
                read_json(config.output_dir / "environment.json").get("cuda_devices")
            )
    else:
        _create_output_directory(config, overwrite=overwrite, resume=resume)
    write_json(config.output_dir / "run.json", metadata)
    rows = []
    decisions = []
    try:
        write_json(config.output_dir / "environment.json", environment)
        timings["provenance_seconds"] = perf_counter() - stage_started
        timings["model_reused"] = model is not None
        timings["model_load_seconds"] = 0.0
        if model is None and len(restored) < len(anchors) - 1:
            stage_started = perf_counter()
            model = build_model(config.model)
            timings["model_load_seconds"] = perf_counter() - stage_started
            print(f"Propagation model loaded in {timings['model_load_seconds']:.2f}s.", flush=True)
        for start, end in zip(anchors, anchors[1:]):
            if start in restored:
                cached = restored[start]
                rows.extend(cached["rows"])
                decisions.append({key: cached[key] for key in ("start", "end", "accepted")})
                timings["intervals"].append({"start": start, "end": end, "reused": True})
                print(f"Verified completed interval {start}..{end}", flush=True)
                continue
            print(
                f"Interpolating {config.sequence}, object {config.object_id}, "
                f"frames {start}..{end}",
                flush=True,
            )
            interval_times = {"start": start, "end": end}
            stage_started = perf_counter()
            video = sequence.video.clip(start, end)
            result = interpolate_interval(
                video,
                sequence.load_mask(start, config.object_id),
                sequence.load_mask(end, config.object_id),
                model,
                config.interpolation,
            )
            interval_times["propagation_seconds"] = perf_counter() - stage_started
            print(
                f"  Propagation/reconstruction: {interval_times['propagation_seconds']:.2f}s. "
                f"Saving artifacts ({config.artifacts.logit_storage} logits)...",
                flush=True,
            )
            stage_started = perf_counter()
            scores = (
                _evaluate_interval(sequence, result, start, end, config) if config.evaluate else []
            )
            interval_times["evaluation_seconds"] = perf_counter() - stage_started
            stage_started = perf_counter()
            commit_interval(config.output_dir, video, result, config, scores, interval_times)
            interval_times["artifacts_seconds"] = perf_counter() - stage_started
            rows.extend(scores)
            decisions.append({"start": start, "end": end, "accepted": result.accepted})
            timings["intervals"].append(interval_times)
            print(
                f"  Saved: {interval_times['artifacts_seconds']:.2f}s; "
                f"evaluation: {interval_times['evaluation_seconds']:.2f}s.",
                flush=True,
            )
        if rows:
            write_csv(config.output_dir / "frame_scores.csv", rows)
        count = sum(item["end"] - item["start"] - 1 for item in decisions)
        retained = sum(
            item["end"] - item["start"] - 1 for item in decisions if item["accepted"] is not False
        )
        summary = {
            "filtering_enabled": config.interpolation.acceptance_threshold is not None,
            "intermediate_frames": count,
            "retained_intermediate_frames": retained,
            "coverage": retained / count,
            "intervals": decisions,
            "metrics": _summarize(rows) if rows else None,
            "aggregation": "frame mean for this single object/sequence; anchors excluded",
        }
        write_json(config.output_dir / "summary.json", summary)
        reports = ["summary.json"] + (["frame_scores.csv"] if config.evaluate else [])
        metadata["report_sha256"] = {name: sha256(config.output_dir / name) for name in reports}
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        write_json(config.output_dir / "run.json", metadata)
        timings["total_seconds"] = perf_counter() - run_started
        write_json(config.output_dir / "timings.json", timings)
        raise
    metadata["status"] = "completed"
    write_json(config.output_dir / "run.json", metadata)
    timings["total_seconds"] = perf_counter() - run_started
    write_json(config.output_dir / "timings.json", timings)
    print(
        f"Inference, artifacts, and evaluation finished in {timings['total_seconds']:.2f}s.",
        flush=True,
    )
    return config.output_dir
